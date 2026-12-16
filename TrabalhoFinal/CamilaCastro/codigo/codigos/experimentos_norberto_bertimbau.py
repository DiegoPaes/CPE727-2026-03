#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experimentos exploratorios - classificacao de noticias da Folha (4 classes).

Execucao no JupyterLab CDI, com o kernel NorBERTo (PyTorch CUDA):
    %run experimentos_norberto_bertimbau.py --modelo todos

Ou executar somente um dos experimentos:
    %run experimentos_norberto_bertimbau.py --modelo norberto-longo
    %run experimentos_norberto_bertimbau.py --modelo norberto-128
    %run experimentos_norberto_bertimbau.py --modelo bertimbau-hierarquico

Treinamento: 1 epoca, batch de 2 noticias, lr=2e-5, seed=42.
Dados: recorte original com 79.806 noticias sem duplicatas.
Treino / validacao / teste: 55.864 / 11.971 / 11.971.
O conjunto de TESTE NAO E AVALIADO nem utilizado para escolha de modelo.

Checkpoints intermediarios: a cada 1000 lotes, com retomada automatica.
Os arquivos ficam em outputs/experimentos_contexto_longo/.
Todas as entradas sao dados PUBLICOS do Hugging Face; nao use dados internos.
"""

import argparse
import fcntl
import gc
import hashlib
import json
import os
import random
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)


SEED = 42
CATEGORIAS = ["poder", "mercado", "esporte", "mundo"]
BATCH_SIZE = 2
EPOCHS = 1
LR = 2e-5
CHECKPOINT_CADA_LOTES = 1000
MOSTRAR_CADA_LOTES = 200
MICROBATCH_BLOCOS = 4
BASE_DIR = Path("outputs/experimentos_contexto_longo")
DATASET_NAME = "emdemor/news-of-the-brazilian-newspaper"
NORBERTO = "Itau-Unibanco/NorBERTo-base"
BERTIMBAU = "neuralmind/bert-base-portuguese-cased"

EXPERIMENTOS = {
    "norberto-longo": {
        "model_name": NORBERTO, "max_length": 8192,
        "output": "norberto_base_8192", "hierarquico": False,
    },
    "norberto-128": {
        "model_name": NORBERTO, "max_length": 128,
        "output": "norberto_base_128", "hierarquico": False,
    },
    "bertimbau-hierarquico": {
        "model_name": BERTIMBAU, "max_length": None,
        "output": "bertimbau_hierarquico_completo", "hierarquico": True,
    },
}


def log(*valores):
    print(*valores, flush=True)


def salvar_json_atomico(caminho, objeto):
    temp = caminho.with_name(caminho.name + ".tmp")
    with open(temp, "w", encoding="utf-8") as arq:
        json.dump(objeto, arq, ensure_ascii=False, indent=2)
    os.replace(temp, caminho)


def salvar_checkpoint_atomico(caminho, objeto):
    temp = caminho.with_name(caminho.name + ".tmp")
    torch.save(objeto, temp)
    os.replace(temp, caminho)


def normalizar_rotulo(valor):
    valor = unicodedata.normalize("NFKD", str(valor).strip().lower())
    return "".join(c for c in valor if not unicodedata.combining(c))


def normalizar_texto(texto):
    texto = unicodedata.normalize("NFKD", str(texto).lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return " ".join(re.sub(r"\W+", " ", texto, flags=re.UNICODE).split())


def carregar_dados():
    log("Carregando base publica e reconstruindo o recorte original...")
    dados = load_dataset(DATASET_NAME)["train"].to_pandas()
    existentes = sorted(x for x in dados["category"].dropna().unique())

    # O dataset efetivamente usado nos experimentos anteriores possui "poder".
    categorias = []
    for nome in CATEGORIAS:
        encontrados = [x for x in existentes if normalizar_rotulo(x) == nome]
        if len(encontrados) != 1:
            raise RuntimeError(f"Categoria esperada nao encontrada: {nome}")
        categorias.append(encontrados[0])

    recorte = dados[dados["category"].isin(categorias)].copy()
    titulos = recorte["title"].fillna("").astype(str).str.strip()
    corpos = recorte["text"].fillna("").astype(str).str.strip()
    recorte["texto_modelo"] = (titulos + ". " + corpos).str.strip()
    recorte = recorte.loc[~recorte["texto_modelo"].isin(["", "."])].reset_index(drop=True)

    recorte["chave_artigo"] = [
        normalizar_texto(t) + " || " + normalizar_texto(c)
        for t, c in zip(recorte["title"].fillna(""), recorte["text"].fillna(""))
    ]

    conflitos = recorte.groupby("chave_artigo")["category"].nunique()
    if (conflitos > 1).any():
        raise RuntimeError("Artigos duplicados com categorias conflitantes.")

    recorte = recorte.drop_duplicates(subset="chave_artigo", keep="first").reset_index(drop=True)
    recorte["label_id"] = recorte["category"].map({c: i for i, c in enumerate(categorias)})
    if len(recorte) != 79806:
        raise RuntimeError(f"Recorte inesperado: {len(recorte)} noticias (esperado 79.806).")

    indices = np.arange(len(recorte))
    rotulos = recorte["category"].to_numpy()
    idx_tv, idx_teste = train_test_split(
        indices, test_size=0.15, random_state=SEED, stratify=rotulos
    )
    idx_treino, idx_val = train_test_split(
        idx_tv, test_size=0.15 / 0.85, random_state=SEED, stratify=rotulos[idx_tv]
    )
    if (len(idx_treino), len(idx_val), len(idx_teste)) != (55864, 11971, 11971):
        raise RuntimeError("Contagens das particoes divergentes dos experimentos originais.")
    if set(idx_treino) & set(idx_val) or set(idx_treino) & set(idx_teste) or set(idx_val) & set(idx_teste):
        raise RuntimeError("Vazamento entre as particoes!")

    # Identificador de integridade: a mesma amostra deve ser usada em cada retomada.
    sha = hashlib.sha256()
    for chave, categoria in zip(recorte["chave_artigo"], recorte["category"]):
        sha.update(str(chave).encode("utf-8"))
        sha.update(b"\x00")
        sha.update(str(categoria).encode("utf-8"))
        sha.update(b"\n")
    fingerprint = sha.hexdigest()

    log(f"Recorte: {len(recorte):,} | Treino: {len(idx_treino):,} | "
        f"Validacao: {len(idx_val):,} | Teste RESERVADO: {len(idx_teste):,}")
    return recorte, idx_treino, idx_val, idx_teste, fingerprint


class NoticiasLongas(Dataset):
    def __init__(self, dataframe, tokenizer, max_length):
        self.textos = dataframe["texto_modelo"].tolist()
        self.labels = dataframe["label_id"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.textos)

    def __getitem__(self, indice):
        entrada = self.tokenizer(
            self.textos[indice], truncation=True, max_length=self.max_length
        )
        entrada["labels"] = self.labels[indice]
        return entrada


class NoticiasHierarquicas(Dataset):
    def __init__(self, dataframe, tokenizer):
        self.textos = dataframe["texto_modelo"].tolist()
        self.labels = dataframe["label_id"].astype(int).tolist()
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.textos)

    def __getitem__(self, indice):
        # Todos os tokens, SEM truncamento.
        tokens = self.tokenizer(
            self.textos[indice], truncation=False, add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        partes = [tokens[i:i + 510] for i in range(0, len(tokens), 510)] or [[]]
        return partes, self.labels[indice]


def criar_collator_hierarquico(tokenizer):
    def colar(exemplos):
        segmentos = []
        donos = []
        labels = []
        for i, (partes, rotulo) in enumerate(exemplos):
            labels.append(rotulo)
            for parte in partes:
                segmentos.append({
                    "input_ids": tokenizer.build_inputs_with_special_tokens(parte)
                })
                donos.append(i)
        lote = tokenizer.pad(segmentos, padding=True, return_tensors="pt")
        lote["donos"] = torch.tensor(donos, dtype=torch.long)
        lote["labels"] = torch.tensor(labels, dtype=torch.long)
        return lote
    return colar


class BERTimbauHierarquico(nn.Module):
    """Encoder BERTimbau treinavel compartilhado + media dos vetores CLS."""
    def __init__(self, nome, n_classes=4):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(nome)
        self.encoder.gradient_checkpointing_enable()
        self.dropout = nn.Dropout(0.1)
        self.classificador = nn.Linear(self.encoder.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask, donos, n_docs):
        cls_blocos = []
        for inicio in range(0, input_ids.shape[0], MICROBATCH_BLOCOS):
            fim = inicio + MICROBATCH_BLOCOS
            saida = self.encoder(
                input_ids=input_ids[inicio:fim],
                attention_mask=attention_mask[inicio:fim],
            )
            cls_blocos.append(saida.last_hidden_state[:, 0, :])
        cls = torch.cat(cls_blocos, dim=0)
        soma = torch.zeros(
            (n_docs, cls.shape[-1]), device=cls.device, dtype=cls.dtype
        ).index_add(0, donos, cls)
        quantidade = torch.bincount(donos, minlength=n_docs).clamp_min(1).unsqueeze(1)
        return self.classificador(self.dropout(soma / quantidade))


def calcular_logitos(modelo, lote, hierarquico):
    if hierarquico:
        return modelo(
            lote["input_ids"], lote["attention_mask"],
            lote["donos"], len(lote["labels"]),
        )
    entradas = {k: v for k, v in lote.items() if k != "labels"}
    return modelo(**entradas).logits


def semente_inicial():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def estado_rng():
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def restaurar_rng(s):
    torch.set_rng_state(s["torch"])
    torch.cuda.set_rng_state_all(s["cuda"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])


def executar(nome, recorte, idx_treino, idx_val, fingerprint):
    cfg = EXPERIMENTOS[nome]
    saida = BASE_DIR / cfg["output"]
    saida.mkdir(parents=True, exist_ok=True)
    resultado_path = saida / "metricas_validacao.json"
    progresso_path = saida / "progresso.pt"
    config_path = saida / "config_experimento.json"

    parametros = {
        "id": nome,
        "dataset": DATASET_NAME,
        "fingerprint": fingerprint,
        "seed": SEED,
        "categorias": CATEGORIAS,
        "modelo_base": cfg["model_name"],
        "arquitetura": "BERTimbau + media CLS dos blocos" if cfg["hierarquico"] else "ModernBERT sequence classification",
        "hierarquico": cfg["hierarquico"],
        "blocos_bertimbau": 510 if cfg["hierarquico"] else None,
        "microbatch_blocos": MICROBATCH_BLOCOS if cfg["hierarquico"] else None,
        "max_length": cfg["max_length"],
        "truncation": not cfg["hierarquico"],
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "mixed_precision": "bf16 autocast",
        "train_size": len(idx_treino),
        "validation_size": len(idx_val),
        "test_evaluated": False,
    }

    if config_path.exists():
        anterior = json.loads(config_path.read_text(encoding="utf-8"))
        if anterior != parametros:
            raise RuntimeError(f"Configuracao alterada em {saida}; recuso sobrescrever checkpoints.")
    else:
        salvar_json_atomico(config_path, parametros)

    if resultado_path.exists():
        log(f"[CONCLUIDO] {nome}: resultado ja existe em {resultado_path}; pulando.")
        return

    log("\n" + "=" * 70)
    log(f"EXPERIMENTO: {nome}")
    log("=" * 70)
    semente_inicial()

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if cfg["hierarquico"]:
        if tokenizer.num_special_tokens_to_add(pair=False) != 2:
            raise RuntimeError("Tokenizer BERTimbau inesperado: tokens especiais != 2.")
        modelo = BERTimbauHierarquico(cfg["model_name"], len(CATEGORIAS))
        colar = criar_collator_hierarquico(tokenizer)
    else:
        if tokenizer.model_max_length < cfg["max_length"]:
            raise RuntimeError("Max length solicitado excede o contexto suportado.")
        modelo = AutoModelForSequenceClassification.from_pretrained(
            cfg["model_name"], num_labels=len(CATEGORIAS),
            id2label={i: c for i, c in enumerate(CATEGORIAS)},
            label2id={c: i for i, c in enumerate(CATEGORIAS)},
        )
        colar = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    modelo.to("cuda")
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=LR)
    treino = recorte.iloc[idx_treino].reset_index(drop=True)
    validacao = recorte.iloc[idx_val].reset_index(drop=True)
    ds_treino = (
        NoticiasHierarquicas(treino, tokenizer) if cfg["hierarquico"]
        else NoticiasLongas(treino, tokenizer, cfg["max_length"])
    )
    ds_validacao = (
        NoticiasHierarquicas(validacao, tokenizer) if cfg["hierarquico"]
        else NoticiasLongas(validacao, tokenizer, cfg["max_length"])
    )

    ordem = np.random.default_rng(SEED).permutation(len(ds_treino)).tolist()
    posicao = 0
    n_lotes = 0
    soma_perdas = 0.0
    tempo_treino_anterior = 0.0

    if progresso_path.exists():
        log("Retomando de checkpoint local:", progresso_path)
        # Apenas carregue checkpoints criados por este proprio script.
        checkpoint = torch.load(progresso_path, map_location="cpu", weights_only=False)
        if checkpoint["config"] != parametros:
            raise RuntimeError("Checkpoint incompatível com a configuracao atual.")
        modelo.load_state_dict(checkpoint["modelo"])
        otimizador.load_state_dict(checkpoint["otimizador"])
        posicao = int(checkpoint["proximo_indice"])
        n_lotes = int(checkpoint["lotes_concluidos"])
        soma_perdas = float(checkpoint["soma_perdas"])
        tempo_treino_anterior = float(checkpoint["tempo_treino_segundos"])
        rng_salvo = checkpoint["rng"]
        del checkpoint
        gc.collect()
        if not 0 <= posicao <= len(ds_treino):
            raise RuntimeError("Posicao invalida no checkpoint.")
        log(f"Retomada apos {n_lotes} lotes; {posicao}/{len(ds_treino)} noticias.")
    else:
        rng_salvo = None

    faltantes = ordem[posicao:]
    carregador = DataLoader(
        Subset(ds_treino, faltantes), batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, collate_fn=colar,
        generator=torch.Generator().manual_seed(SEED),
    )
    # Restaura o gerador depois de construir o carregador para manter a
    # sequencia de dropout mesmo numa retomada de treino.
    if rng_salvo is not None:
        restaurar_rng(rng_salvo)

    inicio = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    modelo.train()
    total_lotes = (len(ds_treino) + BATCH_SIZE - 1) // BATCH_SIZE

    def salvar_progresso():
        duracao = tempo_treino_anterior + (time.perf_counter() - inicio)
        salvar_checkpoint_atomico(progresso_path, {
            "config": parametros,
            "modelo": modelo.state_dict(),
            "otimizador": otimizador.state_dict(),
            "proximo_indice": posicao,
            "lotes_concluidos": n_lotes,
            "soma_perdas": soma_perdas,
            "tempo_treino_segundos": duracao,
            "rng": estado_rng(),
        })
        log(f"  >> checkpoint no lote {n_lotes:,}/{total_lotes:,}")

    try:
        for lote in carregador:
            lote = {k: v.to("cuda", non_blocking=True) for k, v in lote.items()}
            otimizador.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = calcular_logitos(modelo, lote, cfg["hierarquico"])
                perda = F.cross_entropy(logits.float(), lote["labels"])
            perda.backward()
            otimizador.step()
            n_lotes += 1
            posicao += int(lote["labels"].shape[0])
            soma_perdas += float(perda.item())

            if n_lotes % MOSTRAR_CADA_LOTES == 0:
                log(f"  Lote {n_lotes:,}/{total_lotes:,} | "
                    f"loss {perda.item():.4f} | media {soma_perdas / n_lotes:.4f}")
            if n_lotes % CHECKPOINT_CADA_LOTES == 0:
                salvar_progresso()

        if posicao != len(ds_treino):
            raise RuntimeError("Treino terminou sem percorrer todas as noticias.")
        # Salvar estado antes da validacao, que pode ser retomada sem retreino.
        salvar_progresso()
    except (Exception, KeyboardInterrupt):
        # Se o erro for recuperavel, conserva progresso em arquivo. Evitar
        # salvar novamente em caso de OOM (poderia falhar de novo).
        log("Treinamento interrompido. Ultimo checkpoint disponivel:", progresso_path)
        raise

    torch.cuda.synchronize()
    tempo_treino = tempo_treino_anterior + (time.perf_counter() - inicio)
    log(f"Treino concluido em {tempo_treino/60:.1f} min. Validacao completa...")

    modelo.eval()
    carregador_val = DataLoader(
        ds_validacao, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, collate_fn=colar,
    )
    reais, previstos = [], []
    inicio_val = time.perf_counter()
    with torch.inference_mode():
        for i, lote in enumerate(carregador_val, start=1):
            lote = {k: v.to("cuda", non_blocking=True) for k, v in lote.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = calcular_logitos(modelo, lote, cfg["hierarquico"])
            reais.extend(lote["labels"].cpu().tolist())
            previstos.extend(logits.argmax(dim=1).cpu().tolist())
            if i % 1000 == 0:
                log(f"  Validacao: {min(i * BATCH_SIZE, len(ds_validacao)):,}/{len(ds_validacao):,}")
    torch.cuda.synchronize()
    tempo_val = time.perf_counter() - inicio_val

    acc = float(accuracy_score(reais, previstos))
    f1 = float(f1_score(reais, previstos, average="macro", zero_division=0))
    relatorio = classification_report(
        reais, previstos, labels=list(range(4)),
        target_names=CATEGORIAS, output_dict=True, zero_division=0,
    )
    matriz = confusion_matrix(reais, previstos, labels=list(range(4))).tolist()

    metricas = {
        "experimento": nome,
        "data_utc": datetime.now(timezone.utc).isoformat(),
        "accuracy_validacao": acc,
        "f1_macro_validacao": f1,
        "relatorio_classificacao_validacao": relatorio,
        "matriz_confusao_validacao": matriz,
        "ordem_categorias": CATEGORIAS,
        "num_treino": len(ds_treino),
        "num_validacao": len(ds_validacao),
        "num_teste_reservado": 11971,
        "teste_avaliado": False,
        "loss_media_treino": soma_perdas / max(n_lotes, 1),
        "tempo_treino_segundos": tempo_treino,
        "tempo_validacao_segundos": tempo_val,
        "pico_memoria_gpu_gb": torch.cuda.max_memory_allocated() / (1024 ** 3),
        "versao_torch": torch.__version__,
        "versao_transformers": __import__("transformers").__version__,
        "configuracao": parametros,
    }
    # Disponivel a partir da analise previa da mesma base; nao usa rotulos de teste.
    coverage_file = Path("outputs/analise_artigo/norberto_cobertura_tokens.csv")
    if coverage_file.exists() and not cfg["hierarquico"]:
        lengths = pd.read_csv(coverage_file)["tokens_norberto"]
        if len(lengths) == len(recorte):
            excedentes = (lengths > cfg["max_length"])
            metricas["noticias_truncadas_total"] = int(excedentes.sum())
            metricas["noticias_truncadas_treino"] = int(excedentes.iloc[idx_treino].sum())
            metricas["noticias_truncadas_validacao"] = int(excedentes.iloc[idx_val].sum())
            metricas["observacao_truncamento"] = (
                "O tokenizer usa truncation=True. Contagem baseada na analise publica previa. "
                "Nenhuma metrica de desempenho do conjunto de teste foi calculada."
            )

    # Salvar artefatos ANTES do marcador de conclusao.
    if cfg["hierarquico"]:
        torch.save({"state_dict": modelo.state_dict(), "config": parametros},
                   saida / "bertimbau_hierarquico_final.pt")
    else:
        modelo.save_pretrained(saida / "modelo_final")
    tokenizer.save_pretrained(saida / "tokenizer")

    pred_file = saida / "previsoes_validacao.csv"
    pd.DataFrame({
        "indice_no_recorte": idx_val,
        "rotulo_real": [CATEGORIAS[v] for v in reais],
        "rotulo_previsto": [CATEGORIAS[v] for v in previstos],
    }).to_csv(pred_file, index=False)

    salvar_json_atomico(resultado_path, metricas)
    # Agora temos modelo final e metricas: pode excluir o checkpoint pesado.
    if progresso_path.exists():
        progresso_path.unlink()
    log(f"CONCLUIDO: {nome} | ACC val={acc:.4f} | F1 macro val={f1:.4f}")
    log(f"Tempo treino={tempo_treino/60:.1f} min; validacao={tempo_val/60:.1f} min")
    log("Artefatos em:", saida.resolve())

    del modelo, otimizador, tokenizer, ds_treino, ds_validacao
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="NorBERTo e BERTimbau hierarquico")
    parser.add_argument(
        "--modelo", default="todos",
        choices=["todos", *EXPERIMENTOS.keys()],
        help="Experimentar todos em sequencia, ou escolher um",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponivel. Use o kernel NorBERTo com GPU NVIDIA.")
    log("GPU:", torch.cuda.get_device_name(0))
    log("Torch:", torch.__version__, "| CUDA:", torch.version.cuda)
    log("FP32 matmul precision: high; treino em autocast BF16.")
    torch.set_float32_matmul_precision("high")
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    # Bloqueio para evitar duas execucoes simultaneas sobre os mesmos checkpoints.
    with open(BASE_DIR / "execucao.lock", "a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Outra execucao ja usa esses checkpoints; nao inicie duas ao mesmo tempo.")

        recorte, idx_treino, idx_val, idx_teste, fingerprint = carregar_dados()
        idx_file = BASE_DIR / "indices_divisao_42.npz"
        if not idx_file.exists():
            np.savez_compressed(
                idx_file, treino=idx_treino, validacao=idx_val, teste_reservado=idx_teste
            )
        else:
            with np.load(idx_file) as antigo:
                for chave, valores in [("treino", idx_treino), ("validacao", idx_val),
                                       ("teste_reservado", idx_teste)]:
                    if not np.array_equal(antigo[chave], valores):
                        raise RuntimeError(f"Indices de {chave} divergiram dos salvos!")

        ordem = list(EXPERIMENTOS) if args.modelo == "todos" else [args.modelo]
        log("Experimentos programados:", ", ".join(ordem))
        for nome in ordem:
            executar(nome, recorte, idx_treino, idx_val, fingerprint)

        resumo = []
        for nome, exp in EXPERIMENTOS.items():
            arquivo = BASE_DIR / exp["output"] / "metricas_validacao.json"
            if arquivo.exists():
                d = json.loads(arquivo.read_text(encoding="utf-8"))
                resumo.append({
                    "experimento": nome,
                    "acc_validacao": d["accuracy_validacao"],
                    "f1_macro_validacao": d["f1_macro_validacao"],
                    "treino_min": round(d["tempo_treino_segundos"] / 60, 2),
                    "validacao_min": round(d["tempo_validacao_segundos"] / 60, 2),
                    "pico_gpu_gb": round(d["pico_memoria_gpu_gb"], 2),
                })
        if resumo:
            df = pd.DataFrame(resumo)
            df.to_csv(BASE_DIR / "resumo_comparativo_validacao.csv", index=False)
            log("\nRESUMO COMPARATIVO — APENAS VALIDACAO")
            log(df.to_string(index=False))
            log("Tabela salva em:", (BASE_DIR / "resumo_comparativo_validacao.csv").resolve())
        log("NENHUMA avaliacao de teste realizada.")


if __name__ == "__main__":
    main()
