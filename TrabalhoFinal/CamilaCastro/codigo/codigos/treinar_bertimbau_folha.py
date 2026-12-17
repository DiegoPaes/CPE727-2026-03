import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

import hashlib


# Modelo BERTimbau em português
MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
OUTPUT_DIR = Path("outputs/bertimbau_folha_completo")


# Comece com este teste pequeno. Só depois considere o treino completo.
PILOT_MODE = False
EPOCHS = 1

MAX_LENGTH = 128
BATCH_SIZE = 2
LEARNING_RATE = 2e-5
SEED = 42

#
DEVICE = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name(0))




def normalizar_rotulo(valor):
    valor = str(valor).strip().lower()
    valor = unicodedata.normalize("NFKD", valor)
    return "".join(
        caractere
        for caractere in valor
        if not unicodedata.combining(caractere)
    )


def normalizar_texto(texto):
    texto = str(texto).lower()
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(
        caractere
        for caractere in texto
        if not unicodedata.combining(caractere)
    )
    texto = re.sub(r"\W+", " ", texto, flags=re.UNICODE)
    return " ".join(texto.split())


def encontrar_rotulo(rotulos, nome):
    alvo = normalizar_rotulo(nome)
    for rotulo in rotulos:
        if normalizar_rotulo(rotulo) == alvo:
            return rotulo
    raise ValueError(f"Não encontrei a categoria '{nome}' na base.")


def limitar_por_categoria(df, limite, seed):
    """Cria uma amostra equilibrada só para o teste piloto."""
    if limite is None:
        return df.reset_index(drop=True)

    amostras = []
    for _, grupo in df.groupby("label_id", sort=True):
        amostras.append(
            grupo.sample(
                n=min(limite, len(grupo)),
                random_state=seed,
            )
        )

    return (
        pd.concat(amostras)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )


class NoticiasDataset(Dataset):
    def __init__(self, textos, labels, tokenizer):
        self.textos = textos
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.textos)

    def __getitem__(self, indice):
        tokens = self.tokenizer(
            self.textos[indice],
            truncation=True,
            max_length=MAX_LENGTH,
        )
        tokens["labels"] = int(self.labels[indice])
        return tokens


def criar_collector(tokenizer):
    def collate_fn(exemplos):
        labels = torch.tensor(
            [exemplo["labels"] for exemplo in exemplos],
            dtype=torch.long,
        )
        entradas = [
            {chave: valor for chave, valor in exemplo.items()
             if chave != "labels"}
            for exemplo in exemplos
        ]
        lote = tokenizer.pad(entradas, return_tensors="pt")
        lote["labels"] = labels
        return lote

    return collate_fn


def avaliar(modelo, carregador):
    modelo.eval()
    reais = []
    previstos = []

    with torch.inference_mode():
        for lote in carregador:
            labels = lote.pop("labels").to(DEVICE)
            entradas = {chave: valor.to(DEVICE)
                        for chave, valor in lote.items()}

            logits = modelo(**entradas).logits
            previsoes = torch.argmax(logits, dim=1)

            reais.extend(labels.cpu().numpy().tolist())
            previstos.extend(previsoes.cpu().numpy().tolist())

    return np.array(reais), np.array(previstos)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("Dispositivo de treinamento:", DEVICE)
    print("Carregando a base...")
    dados = load_dataset(
        "emdemor/news-of-the-brazilian-newspaper"
    )["train"].to_pandas()

    rotulos_existentes = sorted(
        rotulo for rotulo in dados["category"].dropna().unique()
    )

    # Replica a regra do baseline: política, se existir; senão, poder.
    rotulo_politica = next(
        (
            rotulo for rotulo in rotulos_existentes
            if normalizar_rotulo(rotulo) == "politica"
        ),
        None,
    )

    if rotulo_politica is None:
        rotulo_politica = encontrar_rotulo(rotulos_existentes, "poder")
        print(
            "A base não possui a categoria exata 'política'; "
            "será usada a categoria original:",
            rotulo_politica,
        )

    categorias = [
        rotulo_politica,
        encontrar_rotulo(rotulos_existentes, "mercado"),
        encontrar_rotulo(rotulos_existentes, "esporte"),
        encontrar_rotulo(rotulos_existentes, "mundo"),
    ]
    label2id = {rotulo: indice for indice, rotulo in enumerate(categorias)}
    id2label = {indice: rotulo for rotulo, indice in label2id.items()}

    recorte = dados[dados["category"].isin(categorias)].copy()

    titulos = recorte["title"].fillna("").astype(str).str.strip()
    corpos = recorte["text"].fillna("").astype(str).str.strip()
    recorte["texto_modelo"] = (titulos + ". " + corpos).str.strip()

    vazios = recorte["texto_modelo"].isin(["", "."])
    recorte = recorte.loc[~vazios].copy().reset_index(drop=True)

    # Replica a chave de duplicidade usada no baseline.
    recorte["chave_artigo"] = [
        normalizar_texto(titulo) + " || " + normalizar_texto(corpo)
        for titulo, corpo in zip(
            recorte["title"].fillna(""),
            recorte["text"].fillna(""),
        )
    ]

    categorias_por_artigo = (
        recorte.groupby("chave_artigo")["category"].nunique()
    )
    conflitos = categorias_por_artigo[categorias_por_artigo > 1]

    if len(conflitos) > 0:
        raise ValueError(
            "Há artigos duplicados com categorias conflitantes. "
            "Revise os rótulos antes de treinar."
        )

    recorte = recorte.drop_duplicates(
        subset="chave_artigo",
        keep="first",
    ).reset_index(drop=True)

    recorte["label_id"] = recorte["category"].map(label2id)

    # Recria a mesma divisão estratificada do baseline.
    indices = np.arange(len(recorte))
    rotulos = recorte["category"].to_numpy()

    indices_treino_validacao, indices_teste = train_test_split(
        indices,
        test_size=0.15,
        random_state=SEED,
        stratify=rotulos,
    )

    rotulos_treino_validacao = rotulos[indices_treino_validacao]

    indices_treino, indices_validacao = train_test_split(
        indices_treino_validacao,
        test_size=(0.15 / 0.85),
        random_state=SEED,
        stratify=rotulos_treino_validacao,
    )

    treino = recorte.iloc[indices_treino][
        ["texto_modelo", "label_id"]
    ].reset_index(drop=True)

    validacao = recorte.iloc[indices_validacao][
        ["texto_modelo", "label_id"]
    ].reset_index(drop=True)

    print("Treino total:", len(treino))
    print("Validação:", len(validacao))
    print("Teste final reservado:", len(indices_teste))

    if PILOT_MODE:
        treino = limitar_por_categoria(
            treino, MAX_TRAIN_PER_CLASS, SEED
        )
        validacao = limitar_por_categoria(
            validacao, MAX_VALID_PER_CLASS, SEED
        )
        print("MODO PILOTO: amostra reduzida por categoria.")
        print("Exemplos usados no treino:", len(treino))
        print("Exemplos usados na validação:", len(validacao))

    print("Carregando tokenizer e modelo...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    modelo = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(categorias),
        id2label=id2label,
        label2id=label2id,
    )
    modelo.to(DEVICE)

    collate_fn = criar_collector(tokenizer)

    treino_dataset = NoticiasDataset(
        treino["texto_modelo"].tolist(),
        treino["label_id"].to_numpy(),
        tokenizer,
    )
    validacao_dataset = NoticiasDataset(
        validacao["texto_modelo"].tolist(),
        validacao["label_id"].to_numpy(),
        tokenizer,
    )

    carregador_treino = DataLoader(
        treino_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )
    carregador_validacao = DataLoader(
        validacao_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    otimizador = torch.optim.AdamW(
        modelo.parameters(),
        lr=LEARNING_RATE,
    )

    melhor_f1 = -1.0
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for epoca in range(EPOCHS):
        modelo.train()
        perdas = []

        for numero_lote, lote in enumerate(carregador_treino, start=1):
            lote = {
                chave: valor.to(DEVICE)
                for chave, valor in lote.items()
            }

            otimizador.zero_grad()
            saida = modelo(**lote)
            perda = saida.loss
            perda.backward()
            otimizador.step()
            perdas.append(float(perda.item()))

            if numero_lote % 20 == 0:
                print(
                    f"Época {epoca + 1}/{EPOCHS}, "
                    f"lote {numero_lote}/{len(carregador_treino)}, "
                    f"perda {perda.item():.4f}"
                )

        reais, previstos = avaliar(modelo, carregador_validacao)
        f1_macro = f1_score(
            reais,
            previstos,
            average="macro",
            zero_division=0,
        )
        acuracia = accuracy_score(reais, previstos)

        print(f"\nÉpoca {epoca + 1}")
        print(f"Perda média de treino: {np.mean(perdas):.4f}")
        print(f"Acurácia de validação: {acuracia:.4f}")
        print(f"F1 macro de validação: {f1_macro:.4f}")

        if f1_macro > melhor_f1:
            melhor_f1 = f1_macro
            modelo.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)

            nomes = [str(categoria) for categoria in categorias]
            print("\nRelatório da melhor validação até agora:")
            print(
                classification_report(
                    reais,
                    previstos,
                    labels=list(range(len(categorias))),
                    target_names=nomes,
                    digits=4,
                    zero_division=0,
                )
            )
            print("Melhor modelo salvo em:", OUTPUT_DIR.resolve())

    print("\nTreinamento concluído.")
    print("O teste final continua reservado e não foi avaliado.")


if __name__ == "__main__":
    main()
