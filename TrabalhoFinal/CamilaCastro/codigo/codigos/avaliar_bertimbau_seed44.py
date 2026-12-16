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
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import hashlib


MODEL_DIR = Path("outputs/repeticoes/bertimbau_seed44")
MAX_LENGTH = 128
BATCH_SIZE = 8
SEED = 42
DEVICE = torch.device("cpu")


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


class NoticiasTeste(Dataset):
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
        return tokens, int(self.labels[indice])


def criar_collector(tokenizer):
    def collate_fn(exemplos):
        entradas = [exemplo[0] for exemplo in exemplos]
        labels = torch.tensor(
            [exemplo[1] for exemplo in exemplos],
            dtype=torch.long,
        )
        lote = tokenizer.pad(entradas, return_tensors="pt")
        return lote, labels

    return collate_fn


def main():
    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Não encontrei o modelo salvo em: {MODEL_DIR.resolve()}"
        )

    print("Dispositivo de avaliação:", DEVICE)
    print("Carregando a base e reconstruindo a divisão do teste...")

    dados = load_dataset(
        "emdemor/news-of-the-brazilian-newspaper"
    )["train"].to_pandas()

    rotulos_existentes = sorted(
        rotulo for rotulo in dados["category"].dropna().unique()
    )

    rotulo_politica = next(
        (
            rotulo for rotulo in rotulos_existentes
            if normalizar_rotulo(rotulo) == "politica"
        ),
        None,
    )

    if rotulo_politica is None:
        rotulo_politica = encontrar_rotulo(rotulos_existentes, "poder")

    categorias = [
        rotulo_politica,
        encontrar_rotulo(rotulos_existentes, "mercado"),
        encontrar_rotulo(rotulos_existentes, "esporte"),
        encontrar_rotulo(rotulos_existentes, "mundo"),
    ]

    label2id = {
        rotulo: indice
        for indice, rotulo in enumerate(categorias)
    }

    recorte = dados[dados["category"].isin(categorias)].copy()

    titulos = recorte["title"].fillna("").astype(str).str.strip()
    corpos = recorte["text"].fillna("").astype(str).str.strip()
    recorte["texto_modelo"] = (titulos + ". " + corpos).str.strip()

    vazios = recorte["texto_modelo"].isin(["", "."])
    recorte = recorte.loc[~vazios].copy().reset_index(drop=True)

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
            "A avaliação foi interrompida."
        )

    recorte = recorte.drop_duplicates(
        subset="chave_artigo",
        keep="first",
    ).reset_index(drop=True)

    recorte["label_id"] = recorte["category"].map(label2id)

    indices = np.arange(len(recorte))
    rotulos = recorte["category"].to_numpy()

    indices_treino_validacao, indices_teste = train_test_split(
        indices,
        test_size=0.15,
        random_state=SEED,
        stratify=rotulos,
    )

    rotulos_treino_validacao = rotulos[indices_treino_validacao]

    # Reproduz também a divisão treino/validação do treinamento.
    train_test_split(
        indices_treino_validacao,
        test_size=(0.15 / 0.85),
        random_state=SEED,
        stratify=rotulos_treino_validacao,
    )

    teste = recorte.iloc[indices_teste].reset_index(drop=True)

    print("Categorias:", categorias)
    print("Notícias no teste reservado:", len(teste))
    print("Carregando tokenizer e modelo salvos localmente...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
    )
    modelo = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
    )
    modelo.to(DEVICE)
    modelo.eval()

    dataset_teste = NoticiasTeste(
        teste["texto_modelo"].tolist(),
        teste["label_id"].to_numpy(),
        tokenizer,
    )

    carregador = DataLoader(
        dataset_teste,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=criar_collector(tokenizer),
    )

    reais = []
    previstos = []

    with torch.inference_mode():
        for numero_lote, (lote, labels) in enumerate(carregador, start=1):
            lote = {
                chave: valor.to(DEVICE)
                for chave, valor in lote.items()
            }

            logits = modelo(**lote).logits
            previsoes = torch.argmax(logits, dim=1)

            reais.extend(labels.numpy().tolist())
            previstos.extend(previsoes.cpu().numpy().tolist())

            if numero_lote % 100 == 0:
                print(
                    f"Lotes avaliados: {numero_lote}/"
                    f"{len(carregador)}"
                )

    nomes = [str(categoria) for categoria in categorias]

    print("\nRESULTADO FINAL NO TESTE RESERVADO")
    print("Acurácia:", round(accuracy_score(reais, previstos), 4))
    print(
        "F1 macro:",
        round(f1_score(reais, previstos, average="macro"), 4),
    )

    print("\nResultados por categoria:")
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

    print("Matriz de confusão; linhas = real, colunas = prevista:")
    print(
        confusion_matrix(
            reais,
            previstos,
            labels=list(range(len(categorias))),
        )
    )

    print("\nAvaliação concluída. Nenhum novo treinamento foi feito.")


if __name__ == "__main__":
    main()
