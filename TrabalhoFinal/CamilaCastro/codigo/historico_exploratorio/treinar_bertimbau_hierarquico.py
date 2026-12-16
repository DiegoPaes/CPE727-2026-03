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
    AutoModel,
    AutoTokenizer,
)

import hashlib


# Modelo BERTimbau em português
MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
OUTPUT_DIR = Path("outputs/bertimbau_hierarquico")


# Comece com este teste pequeno. Só depois considere o treino completo.
PILOT_MODE = False
EPOCHS = 1

TAMANHO_BLOCO = 510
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



from torch import nn

# Quantos blocos o encoder processa por vez.
# Não limita a quantidade de blocos da notícia.
MICROBATCH_BLOCOS = 4


class NoticiasHierarquicas(Dataset):
    def __init__(self, textos, labels, tokenizer):
        self.textos = textos
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.textos)

    def __getitem__(self, indice):
        tokens = self.tokenizer.encode(
            str(self.textos[indice]),
            add_special_tokens=False,
            truncation=False
        )

        partes = [
            tokens[i:i + TAMANHO_BLOCO]
            for i in range(0, len(tokens), TAMANHO_BLOCO)
        ] or [[]]

        return partes, int(self.labels[indice])


def criar_collector(tokenizer):
    def collate_fn(exemplos):
        segmentos = []
        donos = []
        labels = []

        for indice, (partes, rotulo) in enumerate(exemplos):
            labels.append(rotulo)

            for parte in partes:
                segmentos.append({
                    "input_ids":
                        tokenizer.build_inputs_with_special_tokens(parte)
                })
                donos.append(indice)

        lote = tokenizer.pad(
            segmentos,
            padding=True,
            return_tensors="pt"
        )

        lote["donos"] = torch.tensor(donos, dtype=torch.long)
        lote["labels"] = torch.tensor(labels, dtype=torch.long)
        return lote

    return collate_fn


class BERTimbauHierarquico(nn.Module):
    def __init__(self, nome_modelo, numero_classes):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(nome_modelo)
        self.encoder.gradient_checkpointing_enable()

        dimensao = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.classificador = nn.Linear(dimensao, numero_classes)

    def forward(self, input_ids, attention_mask, donos, n_docs):
        representacoes = []

        # Processar todos os blocos, em pequenos grupos.
        # Os gradientes são preservados.
        for inicio in range(
            0, len(input_ids), MICROBATCH_BLOCOS
        ):
            fim = inicio + MICROBATCH_BLOCOS

            saida = self.encoder(
                input_ids=input_ids[inicio:fim],
                attention_mask=attention_mask[inicio:fim]
            )

            cls = saida.last_hidden_state[:, 0, :]
            representacoes.append(cls)

        todas = torch.cat(representacoes, dim=0)

        # Média dos vetores CLS pertencentes à mesma notícia.
        soma = torch.zeros(
            (n_docs, todas.shape[-1]),
            device=todas.device,
            dtype=todas.dtype
        ).index_add(0, donos, todas)

        contagem = torch.bincount(
            donos, minlength=n_docs
        ).clamp_min(1).unsqueeze(1)

        media = soma / contagem
        return self.classificador(self.dropout(media))


def avaliar(modelo, carregador):
    modelo.eval()
    reais, previstos = [], []

    with torch.inference_mode():
        for lote in carregador:
            lote = {
                chave: valor.to(DEVICE)
                for chave, valor in lote.items()
            }

            labels = lote["labels"]

            logits = modelo(
                lote["input_ids"],
                lote["attention_mask"],
                lote["donos"],
                len(labels)
            )

            reais.extend(labels.cpu().tolist())
            previstos.extend(logits.argmax(1).cpu().tolist())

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


    print("Carregando BERTimbau hierárquico...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    modelo = BERTimbauHierarquico(
        MODEL_NAME, len(categorias)
    ).to(DEVICE)

    collate_fn = criar_collector(tokenizer)

    treino_dataset = NoticiasHierarquicas(
        treino["texto_modelo"].tolist(),
        treino["label_id"].to_numpy(),
        tokenizer
    )

    validacao_dataset = NoticiasHierarquicas(
        validacao["texto_modelo"].tolist(),
        validacao["label_id"].to_numpy(),
        tokenizer
    )

    carregador_treino = DataLoader(
        treino_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )

    carregador_validacao = DataLoader(
        validacao_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    otimizador = torch.optim.AdamW(
        modelo.parameters(), lr=LEARNING_RATE
    )

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"Pasta de saída já contém arquivos: {OUTPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for epoca in range(EPOCHS):
        modelo.train()
        perdas = []

        for numero, lote in enumerate(carregador_treino, 1):
            lote = {
                chave: valor.to(DEVICE)
                for chave, valor in lote.items()
            }

            labels = lote["labels"]
            otimizador.zero_grad()

            logits = modelo(
                lote["input_ids"],
                lote["attention_mask"],
                lote["donos"],
                len(labels)
            )

            perda = nn.functional.cross_entropy(logits, labels)
            perda.backward()
            otimizador.step()

            perdas.append(perda.item())

            if numero % 100 == 0:
                print(
                    f"Época {epoca+1}/{EPOCHS} | "
                    f"Lote {numero}/{len(carregador_treino)} | "
                    f"Loss {perda.item():.4f}",
                    flush=True
                )

        reais, previstos = avaliar(
            modelo, carregador_validacao
        )

        print("\nBERTIMBAU HIERÁRQUICO — VALIDAÇÃO")
        print("Accuracy:", round(
            accuracy_score(reais, previstos), 4
        ))
        print("F1 macro:", round(
            f1_score(reais, previstos, average="macro"), 4
        ))

        checkpoint = {
            "model_state_dict": modelo.state_dict(),
            "modelo_base": MODEL_NAME,
            "categorias": categorias,
            "tamanho_bloco": TAMANHO_BLOCO,
            "microbatch_blocos": MICROBATCH_BLOCOS,
            "epocas": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "agregacao": "media CLS"
        }

        torch.save(
            checkpoint,
            OUTPUT_DIR / "bertimbau_hierarquico.pt"
        )
        tokenizer.save_pretrained(OUTPUT_DIR)

        print("Checkpoint salvo:", OUTPUT_DIR.resolve())
        print("Teste final permanece reservado.")


if __name__ == "__main__":
    main()
