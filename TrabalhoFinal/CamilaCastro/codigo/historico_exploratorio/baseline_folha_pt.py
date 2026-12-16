import re
import time
import unicodedata
import pandas as pd

import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)
from sklearn.model_selection import train_test_split


def normalizar_rotulo(valor):
    valor = str(valor).strip().lower()
    valor = unicodedata.normalize("NFKD", valor)
    valor = "".join(
        caractere for caractere in valor
        if not unicodedata.combining(caractere)
    )
    return valor

import hashlib

for nome, ids in [
    ("treino", indices_treino),
    ("validacao", indices_validacao),
    ("teste", indices_teste),
]:
    assinatura = hashlib.sha256(
        np.sort(ids).tobytes()
    ).hexdigest()[:16]

    print(nome, len(ids), assinatura)

# Carrega a base que já foi baixada e deve estar no cache local.
dados = load_dataset(
    "emdemor/news-of-the-brazilian-newspaper"
)["train"].to_pandas()

rotulos_existentes = sorted(
    rotulo for rotulo in dados["category"].dropna().unique()
)

print("Número de registros carregados:", len(dados))
print("Rótulos que contêm 'pol':", [
    rotulo for rotulo in rotulos_existentes
    if "pol" in normalizar_rotulo(rotulo)
])
print("Existe o rótulo exato 'política'?",
      "sim" if "politica" in [
          normalizar_rotulo(rotulo) for rotulo in rotulos_existentes
      ] else "não")


# Usa a categoria exata 'politica', se existir.
# Caso contrário, usa o rótulo real 'poder' e informa isso.
rotulo_politica = next(
    (
        rotulo for rotulo in rotulos_existentes
        if normalizar_rotulo(rotulo) == "politica"
    ),
    None
)

if rotulo_politica is None:
    rotulo_politica = next(
        (
            rotulo for rotulo in rotulos_existentes
            if normalizar_rotulo(rotulo) == "poder"
        ),
        None
    )
    if rotulo_politica is None:
        raise ValueError(
            "Não encontrei nem o rótulo 'politica' nem o rótulo 'poder'."
        )
    print(
        "Observação: a base não mostrou a categoria exata 'política'; "
        "este experimento usará o rótulo original 'poder'."
    )


def encontrar_rotulo(nome):
    alvo = normalizar_rotulo(nome)
    for rotulo in rotulos_existentes:
        if normalizar_rotulo(rotulo) == alvo:
            return rotulo
    raise ValueError(f"Não encontrei a categoria '{nome}' na base.")


categorias = [
    rotulo_politica,
    encontrar_rotulo("mercado"),
    encontrar_rotulo("esporte"),
    encontrar_rotulo("mundo")
]

print("\nCategorias usadas, com os nomes da base:")
for categoria in categorias:
    print(" -", categoria)


# Mantém apenas as quatro categorias selecionadas.
recorte = dados[dados["category"].isin(categorias)].copy()

# Junta título e texto para a classificação.
titulos = recorte["title"].fillna("").astype(str).str.strip()
textos = recorte["text"].fillna("").astype(str).str.strip()
recorte["texto_modelo"] = (titulos + ". " + textos).str.strip()

# Remove registros sem título e sem corpo de texto.
vazios = recorte["texto_modelo"].eq("") | recorte["texto_modelo"].eq(".")
print("\nRegistros selecionados antes de remover textos vazios:",
      len(recorte))
print("Registros sem título e sem texto removidos:", int(vazios.sum()))

recorte = recorte.loc[~vazios].copy()
recorte = recorte.reset_index(drop=True)

print("\nExemplos válidos por categoria:")
print(recorte["category"].value_counts().reindex(categorias))

if recorte["category"].nunique() != 4:
    raise ValueError("O recorte não contém as quatro categorias esperadas.")

import re
import unicodedata

def normalizar(texto):
    texto = str(texto).lower()
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(
        caractere for caractere in texto
        if not unicodedata.combining(caractere)
    )
    texto = re.sub(r"\W+", " ", texto, flags=re.UNICODE)
    return " ".join(texto.split())

# Considera duplicados os registros com título e corpo iguais
# após normalizar maiúsculas, acentos, pontuação e espaços.
recorte["chave_artigo"] = [
    normalizar(titulo) + " || " + normalizar(texto)
    for titulo, texto in zip(recorte["title"], recorte["text"])
]

# Não apaga silenciosamente artigos iguais que tenham categorias diferentes.
categorias_por_artigo = recorte.groupby("chave_artigo")["category"].nunique()
conflitos = categorias_por_artigo[categorias_por_artigo > 1]

if len(conflitos) > 0:
    print("Artigos duplicados com categorias conflitantes:", len(conflitos))
    raise ValueError(
        "Revise esses rótulos antes de continuar; nenhuma divisão foi criada."
    )

quantidade_antes = len(recorte)
recorte = recorte.drop_duplicates(
    subset="chave_artigo",
    keep="first"
).reset_index(drop=True)

print("Artigos repetidos removidos:", quantidade_antes - len(recorte))
print("Registros após remover duplicatas:", len(recorte))


# Divide em 70% treino, 15% validação e 15% teste.
# A divisão é estratificada: preserva aproximadamente a proporção das classes.
indices = np.arange(len(recorte))
rotulos = recorte["category"].to_numpy()

indices_treino_validacao, indices_teste = train_test_split(
    indices,
    test_size=0.15,
    random_state=42,
    stratify=rotulos
)

rotulos_treino_validacao = rotulos[indices_treino_validacao]

indices_treino, indices_validacao = train_test_split(
    indices_treino_validacao,
    test_size=(0.15 / 0.85),
    random_state=42,
    stratify=rotulos_treino_validacao
)

print("\nTamanhos das divisões:")
print("Treino:", len(indices_treino))
print("Validação:", len(indices_validacao))
print("Teste final reservado:", len(indices_teste))

def amostrar_por_categoria(df, limite=1000):
    grupos = [
        grupo.sample(n=min(limite, len(grupo)), random_state=42)
        for _, grupo in df.groupby("category", sort=True)
    ]
    return (
        pd.concat(grupos)
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )


#treino_piloto = amostrar_por_categoria(
#    recorte.iloc[indices_treino]
#)
#validacao_piloto = amostrar_por_categoria(
#    recorte.iloc[indices_validacao]
#)
treino_piloto = recorte.iloc[indices_treino].copy()
validacao_piloto = recorte.iloc[indices_validacao].copy()
#Isso fará a regressão logística utilizar os mesmos 55.864 exemplos de treinamento e 11.971 de validação dos outros modelos.

textos_treino = treino_piloto["texto_modelo"].tolist()
textos_validacao = validacao_piloto["texto_modelo"].tolist()

y_treino = treino_piloto["category"].to_numpy()
y_validacao = validacao_piloto["category"].to_numpy()

print("Exemplos no treino piloto:", len(treino_piloto))
print("Exemplos na validação piloto:", len(validacao_piloto))



# Baseline simples: TF-IDF + regressão logística.
vetorizador = TfidfVectorizer(
    max_features=30000,
    ngram_range=(1, 2),
    min_df=2,
    strip_accents="unicode"
)

inicio = time.perf_counter()
x_treino = vetorizador.fit_transform(textos_treino)
tempo_tfidf = time.perf_counter() - inicio

x_validacao = vetorizador.transform(textos_validacao)

modelo = LogisticRegression(
    max_iter=500,
    C=4.0,
    solver="lbfgs"
)

inicio = time.perf_counter()
modelo.fit(x_treino, y_treino)
tempo_treino = time.perf_counter() - inicio

previsoes = modelo.predict(x_validacao)

print("\nBaseline: TF-IDF + Regressão Logística")
print(f"Tempo de preparação do TF-IDF: {tempo_tfidf:.2f} segundos")
print(f"Tempo de treino do classificador: {tempo_treino:.2f} segundos")
print("Acurácia:", round(accuracy_score(y_validacao, previsoes), 4))
print("F1 macro:", round(
    f1_score(y_validacao, previsoes, average="macro"), 4
))

print("\nResultados por categoria:")
print(classification_report(
    y_validacao,
    previsoes,
    labels=categorias,
    target_names=[str(categoria) for categoria in categorias],
    digits=4,
    zero_division=0
))

print("Matriz de confusão; linhas = categoria real, colunas = prevista:")
print(confusion_matrix(y_validacao, previsoes, labels=categorias))
