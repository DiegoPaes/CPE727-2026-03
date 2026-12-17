#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Avaliação FINAL, uma vez, dos três modelos já treinados.

No JupyterLab CDI, com kernel NorBERTo e GPU H100:
    %cd /projetos/fjx3
    %run avaliar_teste_contexto_longo.py

Não treina, não ajusta hiperparâmetros e não sobrescreve checkpoints.
Antes de usar, confirme que os três treinamentos e validações terminaram.
Usa somente o corpus público do projeto de classificação de notícias.
"""

import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

import experimentos_norberto_bertimbau as exp

DIR = exp.BASE_DIR
ORDEM = ["norberto-longo", "norberto-128", "bertimbau-hierarquico"]
NOME = {n: exp.EXPERIMENTOS[n]["output"] for n in ORDEM}
SEED = 42


def salvar_json_novo(path, value):
    if path.exists():
        raise FileExistsError(f"Arquivo já existe e não será sobrescrito: {path}")
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        json.dump(value, out, indent=2, ensure_ascii=False)
    tmp.replace(path)


def conferir_checkpoint(nome, fingerprint):
    pasta = DIR / NOME[nome]
    parametros = json.loads((pasta / "config_experimento.json").read_text(encoding="utf-8"))
    validacao = json.loads((pasta / "metricas_validacao.json").read_text(encoding="utf-8"))
    if parametros["fingerprint"] != fingerprint:
        raise RuntimeError(f"Corpus diferente do usado no treinamento: {nome}")
    if validacao["configuracao"] != parametros:
        raise RuntimeError(f"Configurações inconsistentes: {nome}")
    if (parametros["train_size"], parametros["validation_size"]) != (55864, 11971):
        raise RuntimeError(f"Tamanhos das divisões divergentes: {nome}")
    return pasta, parametros, validacao


def criar_modelo_e_loader(nome, pasta, dados_teste):
    cfg = exp.EXPERIMENTOS[nome]
    tokenizer = AutoTokenizer.from_pretrained(str(pasta / "tokenizer"), local_files_only=True)
    if cfg["hierarquico"]:
        modelo = exp.BERTimbauHierarquico(cfg["model_name"], n_classes=len(exp.CATEGORIAS))
        payload = torch.load(
            pasta / "bertimbau_hierarquico_final.pt",
            map_location="cpu", weights_only=True,
        )
        if payload["config"]["id"] != nome:
            raise RuntimeError("Checkpoint hierárquico não corresponde ao experimento.")
        modelo.load_state_dict(payload["state_dict"], strict=True)
        conjunto = exp.NoticiasHierarquicas(dados_teste, tokenizer)
        collate = exp.criar_collator_hierarquico(tokenizer)
    else:
        modelo = AutoModelForSequenceClassification.from_pretrained(
            str(pasta / "modelo_final"), local_files_only=True,
        )
        conjunto = exp.NoticiasLongas(dados_teste, tokenizer, cfg["max_length"])
        collate = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    carregador = DataLoader(
        conjunto, batch_size=exp.BATCH_SIZE, shuffle=False,
        num_workers=0, collate_fn=collate,
    )
    return modelo.to("cuda").eval(), carregador


def avaliar_teste(nome, pasta, parametros, dados_teste, idx_teste, fingerprint):
    caminho_metricas = pasta / "metricas_teste_final.json"
    caminho_previsoes = pasta / "previsoes_teste_final.csv"
    if caminho_metricas.exists() and caminho_previsoes.exists():
        registro = json.loads(caminho_metricas.read_text(encoding="utf-8"))
        if registro.get("fingerprint") != fingerprint:
            raise RuntimeError(f"Resultado de teste anterior com corpus diferente: {nome}")
        print(f"[PULANDO] Teste já avaliado para {nome}; não será refeito.", flush=True)
        return registro
    if caminho_metricas.exists() != caminho_previsoes.exists():
        raise RuntimeError(
            f"Resultado parcial encontrado em {pasta}. Conferir manualmente; não sobrescrevendo."
        )

    print(f"\n=== TESTE FINAL: {nome} ===", flush=True)
    modelo, carregador = criar_modelo_e_loader(nome, pasta, dados_teste)
    reais, previstos = [], []
    inicio = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for n, lote in enumerate(carregador, 1):
            lote = {k: v.to("cuda") for k, v in lote.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = exp.calcular_logitos(modelo, lote, parametros["hierarquico"])
            reais.extend(lote["labels"].cpu().tolist())
            previstos.extend(logits.argmax(dim=1).cpu().tolist())
            if n % 1000 == 0:
                print(f"  Avaliadas {min(n * exp.BATCH_SIZE, len(dados_teste)):,}/{len(dados_teste):,}", flush=True)
    torch.cuda.synchronize()
    duracao = time.perf_counter() - inicio
    if len(reais) != len(dados_teste) or len(idx_teste) != len(dados_teste):
        raise RuntimeError("Quantidade incorreta de previsões; resultado NÃO salvo.")
    if reais != dados_teste["label_id"].astype(int).tolist():
        raise RuntimeError("Alinhamento dos rótulos divergiu; resultado NÃO salvo.")

    acuracia = accuracy_score(reais, previstos)
    f1 = f1_score(reais, previstos, labels=list(range(4)), average="macro", zero_division=0)
    relatorio = classification_report(
        reais, previstos, labels=list(range(4)), target_names=exp.CATEGORIAS,
        output_dict=True, zero_division=0,
    )
    matriz = confusion_matrix(reais, previstos, labels=list(range(4))).tolist()
    df = pd.DataFrame({
        "indice_no_recorte": idx_teste,
        "rotulo_real": [exp.CATEGORIAS[x] for x in reais],
        "rotulo_previsto": [exp.CATEGORIAS[x] for x in previstos],
    })
    # O CSV é escrito primeiro: se ocorrer falha, a presença de apenas um arquivo
    # fará a próxima execução parar para inspeção, em vez de sobrescrever dados.
    df.to_csv(caminho_previsoes, index=False)
    resultado = {
        "experimento": nome,
        "fingerprint": fingerprint,
        "data_utc": datetime.now(timezone.utc).isoformat(),
        "avaliacao": "teste final, uma vez; sem reajustes posteriores",
        "numero_noticias": len(dados_teste),
        "acc_teste": float(acuracia),
        "f1_macro_teste": float(f1),
        "relatorio_classificacao_teste": relatorio,
        "matriz_confusao_teste": matriz,
        "ordem_categorias": exp.CATEGORIAS,
        "tempo_teste_segundos": float(duracao),
        "pico_gpu_gb": float(torch.cuda.max_memory_allocated() / 1024**3),
    }
    salvar_json_novo(caminho_metricas, resultado)
    print(f"CONCLUÍDO: ACC={acuracia:.4%} | F1macro={f1:.4%} | {duracao / 60:.1f} min", flush=True)
    del modelo, carregador
    gc.collect()
    torch.cuda.empty_cache()
    return resultado


def analise_pareada(fase="validacao", repeticoes=1000):
    """IC bootstrap pareado da diferença de F1 macro (comparação descritiva)."""
    padrao = "previsoes_validacao.csv" if fase == "validacao" else "previsoes_teste_final.csv"
    df = None
    for nome in ORDEM:
        p = DIR / NOME[nome] / padrao
        if not p.exists():
            raise FileNotFoundError(f"Previsões indisponíveis: {p}")
        aux = pd.read_csv(p)
        if aux["indice_no_recorte"].duplicated().any():
            raise RuntimeError("Índices duplicados nas previsões.")
        aux = aux.set_index("indice_no_recorte")
        aux = aux.rename(columns={"rotulo_previsto": nome})
        aux = aux.rename(columns={"rotulo_real": f"real_{nome}"})
        df = aux if df is None else df.join(aux, how="inner", validate="one_to_one")
    if len(df) != 11971:
        raise RuntimeError("Previsões desalinhadas entre modelos.")
    real = df[f"real_{ORDEM[0]}"].to_numpy()
    for nome in ORDEM[1:]:
        if not np.array_equal(real, df[f"real_{nome}"].to_numpy()):
            raise RuntimeError("Rótulos reais diferentes entre os modelos.")

    rng = np.random.default_rng(SEED)
    id_amostra = rng.integers(0, len(df), size=(repeticoes, len(df)))
    pares = [("norberto-longo", "norberto-128"),
             ("norberto-longo", "bertimbau-hierarquico")]
    linhas = []
    for a, b in pares:
        pa, pb = df[a].to_numpy(), df[b].to_numpy()
        delta = f1_score(real, pa, average="macro") - f1_score(real, pb, average="macro")
        diferencas = []
        for ids in id_amostra:
            diferencas.append(
                f1_score(real[ids], pa[ids], average="macro", zero_division=0)
                - f1_score(real[ids], pb[ids], average="macro", zero_division=0)
            )
        low, high = np.percentile(diferencas, [2.5, 97.5])
        linhas.append({
            "particao": fase, "modelo_a": a, "modelo_b": b,
            "delta_f1_macro_pontos_percentuais": round(float(delta * 100), 4),
            "ic_bootstrap_95_inferior_pp": round(float(low * 100), 4),
            "ic_bootstrap_95_superior_pp": round(float(high * 100), 4),
            "bootstrap_amostras": repeticoes,
        })
    return pd.DataFrame(linhas)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU CUDA não detectada. Abra notebook com kernel NorBERTo.")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Avaliação final de protocolos já fixados; NÃO inicia treinamento.")
    exp.semente_inicial()
    recorte, idx_treino, idx_validacao, idx_teste, fingerprint = exp.carregar_dados()
    if len(idx_teste) != 11971:
        raise RuntimeError("Partição de teste não tem o tamanho esperado.")
    with np.load(DIR / "indices_divisao_42.npz") as indices_salvos:
        for chave, arr in [
            ("treino", idx_treino), ("validacao", idx_validacao),
            ("teste_reservado", idx_teste)
        ]:
            if not np.array_equal(indices_salvos[chave], arr):
                raise RuntimeError(f"Divisão diferente da utilizada nos treinamentos: {chave}")
    dados_teste = recorte.iloc[idx_teste].reset_index(drop=True)
    registros = []
    for nome in ORDEM:
        pasta, parametros, validacao = conferir_checkpoint(nome, fingerprint)
        registro = avaliar_teste(nome, pasta, parametros, dados_teste, idx_teste, fingerprint)
        registros.append({
            "experimento": nome,
            "acc_validacao": validacao["accuracy_validacao"],
            "f1_macro_validacao": validacao["f1_macro_validacao"],
            "acc_teste": registro["acc_teste"],
            "f1_macro_teste": registro["f1_macro_teste"],
            "treino_min": round(validacao["tempo_treino_segundos"] / 60, 2),
            "teste_min": round(registro["tempo_teste_segundos"] / 60, 2),
        })
    resumo = pd.DataFrame(registros)
    resumo_path = DIR / "resumo_comparativo_teste_final.csv"
    if resumo_path.exists():
        antigo = pd.read_csv(resumo_path)
        if not np.allclose(antigo["f1_macro_teste"], resumo["f1_macro_teste"]):
            raise RuntimeError("Resumo de teste já existe e é diferente; não sobrescrever.")
    else:
        resumo.to_csv(resumo_path, index=False)
    print("\nRESUMO DO TESTE FINAL")
    print(resumo.to_string(index=False))
    print("\nComparação pareada (bootstrap) — validação:")
    pares_val = analise_pareada("validacao")
    print(pares_val.to_string(index=False))
    pares_val.to_csv(DIR / "comparacao_pareada_validacao.csv", index=False)
    print("\nComparação pareada (bootstrap) — teste final:")
    pares_teste = analise_pareada("teste")
    print(pares_teste.to_string(index=False))
    pares_teste.to_csv(DIR / "comparacao_pareada_teste.csv", index=False)
    print("\nArquivos salvos em:", DIR.resolve())
    print("Avaliação concluída. NÃO ajustar hiperparâmetros após consultar o teste.")


if __name__ == "__main__":
    main()
