"""Download dos dados brutos: cotações da B3 (COTAHIST), preços do Yahoo
Finance, proventos/desdobramentos e CDI do Banco Central.

Todo fetcher guarda o que baixou em disco (cache): rodar de novo só lê os
arquivos já existentes, sem acessar a internet.
"""

import os
import io
import time
import zipfile
import requests
import pandas as pd
import yfinance as yf
from typing import List

from ..config import ARQUIVO_COTAHIST_PROCESSADO, FIM_AMOSTRA, INICIO_DOWNLOAD, PASTA_RAW, PASTA_YAHOO_CACHE

class CVMDataFetcher:
    """Classe responsável pelo download resiliente das cotações diárias da CVM."""
    
    BASE_URL = "https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/COTA/DADOS/"

    def __init__(self, raw_data_dir: str = PASTA_RAW):
        self.raw_data_dir = raw_data_dir
        os.makedirs(self.raw_data_dir, exist_ok=True)

    def fetch_quotes(self, years: List[int]) -> pd.DataFrame:
        df_list = []
        
        for year in years:
            file_name = f"cota_cia_aberta_{year}.csv"
            file_path = os.path.join(self.raw_data_dir, file_name)
            
            # Cache local: faz o download apenas se o CSV ainda não existir
            if not os.path.exists(file_path):
                url = f"{self.BASE_URL}cota_cia_aberta_{year}.zip"
                print(f"Baixando dados da CVM para o ano {year}...")
                
                try:
                    response = requests.get(url, timeout=60)
                    if response.status_code == 200:
                        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                            # Extrai todos os arquivos dentro do ZIP para a pasta de dados brutos
                            z.extractall(path=self.raw_data_dir)
                    else:
                        print(f"Aviso: Arquivo para o ano {year} não encontrado na CVM (Status Code: {response.status_code}).")
                        continue
                except Exception as e:
                    print(f"Erro ao baixar ano {year}: {e}")
                    continue

            # Realiza a leitura se o arquivo foi baixado/extraído com sucesso
            if os.path.exists(file_path):
                try:
                    df = pd.read_csv(
                        file_path, 
                        sep=";", 
                        encoding="ISO-8859-1", 
                        low_memory=False
                    )
                    df_list.append(df)
                except Exception as e:
                    print(f"Erro ao ler o arquivo {file_name}: {e}")
            else:
                print(f"Arquivo {file_name} não encontrado após descompactação.")
                
        if not df_list:
            raise FileNotFoundError("Nenhum arquivo de cotação foi carregado com sucesso.")

        return pd.concat(df_list, ignore_index=True)


class B3DataFetcher:
    """Coleta os arquivos oficiais COTAHIST direto dos servidores da B3."""

    BASE_URL = "https://bvmf.bmfbovespa.com.br/InstDados/SerHist/COTAHIST_A{year}.ZIP"

    def __init__(self, raw_data_dir: str = PASTA_RAW):
        self.raw_data_dir = raw_data_dir
        os.makedirs(self.raw_data_dir, exist_ok=True)

    def fetch_annual_quotes(self, years: List[int]) -> pd.DataFrame:
        df_list = []

        # Posições e larguras fixas do layout oficial COTAHIST da B3 (registro tipo '01')
        col_specs = [
            (2, 10),     # DATA
            (10, 12),    # CODBDI
            (12, 24),    # CODNEG
            (24, 27),    # TPMERC
            (27, 39),    # NOMRES
            (39, 49),    # ESPECI
            (56, 69),    # PREABE
            (69, 82),    # PREMAX
            (82, 95),    # PREMIN
            (95, 108),   # PREMED
            (108, 121),  # PREULT
            (170, 188),  # VOLTOT
        ]
        col_names = ["DATA", "CODBDI", "CODNEG", "TPMERC", "NOMRES", "ESPECI", "PREABE", "PREMAX", "PREMIN", "PREMED", "PREULT", "VOLTOT"]

        for year in years:
            file_name = f"COTAHIST_A{year}.TXT"
            file_path = os.path.join(self.raw_data_dir, file_name)

            # Cache Local: só baixa do servidor da B3 se não existir em disco
            if not os.path.exists(file_path):
                url = self.BASE_URL.format(year=year)
                print(f"Baixando COTAHIST {year} direto da B3...")
                try:
                    headers = {'User-Agent': 'Mozilla/5.0'}
                    response = requests.get(url, headers=headers, timeout=60)

                    if response.status_code == 200:
                        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                            z.extractall(path=self.raw_data_dir)
                    else:
                        print(f"Aviso: Não foi possível baixar o ano {year} (Status: {response.status_code})")
                        continue
                except Exception as e:
                    print(f"Erro ao baixar ano {year}: {e}")
                    continue

            # Leitura do arquivo em formato de largura fixa (FWF)
            if os.path.exists(file_path):
                print(f"Processando arquivo COTAHIST {year}...")
                df = pd.read_fwf(
                    file_path,
                    colspecs=col_specs,
                    names=col_names,
                    skiprows=1,
                    skipfooter=1,
                    encoding="latin1",
                    # Força string nas colunas de código: sem isso, o pandas infere tipo
                    # numérico e derruba os zeros à esquerda (ex: TPMERC "010" -> 10),
                    # quebrando a comparação exata com os códigos oficiais do layout.
                    dtype={"CODBDI": str, "CODNEG": str, "TPMERC": str, "NOMRES": str, "ESPECI": str},
                )

                # Filtra apenas o Mercado à Vista, lote padrão (TPMERC == '010')
                df['TPMERC'] = df['TPMERC'].str.strip()
                df = df[df['TPMERC'] == '010'].copy()

                df['CODNEG'] = df['CODNEG'].str.strip()
                df['ESPECI'] = df['ESPECI'].str.strip()

                # Ajuste de casas decimais (os preços da B3 vêm sem vírgula, divididos por 100)
                for col in ["PREABE", "PREMAX", "PREMIN", "PREMED", "PREULT"]:
                    df[col] = df[col] / 100.0

                df['DATA'] = pd.to_datetime(df['DATA'].astype(str), format='%Y%m%d')

                df = df.rename(columns={
                    "DATA": "date",
                    "CODNEG": "ticker",
                    "ESPECI": "especie",
                    "PREABE": "open",
                    "PREMAX": "high",
                    "PREMIN": "low",
                    "PREULT": "close",
                    "VOLTOT": "volume",
                })
                df_list.append(df[["date", "ticker", "especie", "open", "high", "low", "close", "volume"]])

        if not df_list:
            raise FileNotFoundError("Nenhum arquivo COTAHIST foi carregado.")

        return pd.concat(df_list, ignore_index=True)




class CorporateEventsFetcher:

    """
    Coleta o histórico real de dividendos, JCP e desdobramentos via Yahoo Finance,
    com cache local em disco (um parquet por ticker, só baixa de novo se não existir).

    Observação: o Yahoo Finance não distingue dividendo comum de JCP — ambos vêm
    juntos em `Ticker.dividends`, então os dois são rotulados como "DIVIDEND".
    Isso não afeta o ajuste retroativo de preço, que trata os dois eventos da mesma forma.
    """

    def __init__(self, cache_dir: str = PASTA_RAW / "events"):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def _fetch_single(self, ticker: str) -> pd.DataFrame:
        cache_path = os.path.join(self.cache_dir, f"{ticker}.parquet")

        if os.path.exists(cache_path):
            return pd.read_parquet(cache_path)

        yf_ticker = yf.Ticker(f"{ticker}.SA")

        events = []
        for ex_date, value in yf_ticker.dividends.items():
            events.append({"ticker": ticker, "ex_date": ex_date, "event_type": "DIVIDEND", "value": float(value), "split_ratio": 1.0})
        for ex_date, ratio in yf_ticker.splits.items():
            events.append({"ticker": ticker, "ex_date": ex_date, "event_type": "SPLIT", "value": 0.0, "split_ratio": float(ratio)})

        df_events = pd.DataFrame(events, columns=["ticker", "ex_date", "event_type", "value", "split_ratio"])
        if not df_events.empty:
            df_events["ex_date"] = pd.to_datetime(df_events["ex_date"]).dt.tz_localize(None)
            df_events = df_events.sort_values("ex_date").reset_index(drop=True)

        df_events.to_parquet(cache_path, index=False)
        return df_events

    def fetch_dividends_and_splits(self, tickers: List[str], pause_s: float = 0.3) -> pd.DataFrame:
        """
        Busca (ou lê do cache) dividendos/JCP e desdobramentos para uma lista de tickers.
        Tickers que falham no Yahoo Finance (deslistados, códigos sem correspondência lá etc.)
        são pulados com um aviso — não interrompem a coleta dos demais.
        """
        df_list = []
        falhas = []

        for ticker in tickers:
            cache_path = os.path.join(self.cache_dir, f"{ticker}.parquet")
            was_cached = os.path.exists(cache_path)
            try:
                df_events = self._fetch_single(ticker)
                df_list.append(df_events)
            except Exception as e:
                falhas.append(ticker)
                print(f"Aviso: falha ao buscar eventos de {ticker}: {e}")
                continue

            # Só espera quando de fato bateu na rede, pra não atrasar leituras do cache
            if not was_cached:
                time.sleep(pause_s)

        if falhas:
            print(f"\n{len(falhas)} ticker(s) sem dados de proventos/splits no Yahoo Finance: {falhas}")

        if not df_list:
            return pd.DataFrame(columns=["ticker", "ex_date", "event_type", "value", "split_ratio"])

        return pd.concat(df_list, ignore_index=True)


class YahooDataFetcher:
    """
    Coleta preços diários direto do Yahoo Finance, já ajustados por proventos/splits
    (auto_adjust=True), com cache local em disco: um parquet por ticker em
    `raw_data_dir`, só baixa de novo se o arquivo ainda não existir.
    """

    def __init__(self, raw_data_dir: str = PASTA_YAHOO_CACHE):
        self.raw_data_dir = raw_data_dir
        os.makedirs(self.raw_data_dir, exist_ok=True)

    @staticmethod
    def list_bovespa_tickers(
        prices_daily_path: str = ARQUIVO_COTAHIST_PROCESSADO,
        since: str = INICIO_DOWNLOAD,
        only_stocks: bool = True,
    ) -> List[str]:
        """
        Lista os tickers negociados na B3 (mercado à vista, lote padrão) a partir de `since`,
        usando o COTAHIST já processado (ver B3DataFetcher) como fonte da lista de ativos.

        Se `only_stocks=True` (padrão), filtra pela coluna `especie` (campo ESPECI do
        COTAHIST) para manter só ações ordinárias e preferenciais (prefixo "ON"/"PN"),
        excluindo BDRs (DRN/DRE), units (UNT), ETFs/fundos (CI) etc.
        """
        columns = ["date", "ticker", "especie"] if only_stocks else ["date", "ticker"]
        df = pd.read_parquet(prices_daily_path, columns=columns)
        df = df[df["date"] >= pd.Timestamp(since)]
        if only_stocks:
            df = df[df["especie"].str.startswith(("ON", "PN"))]
        return sorted(df["ticker"].unique().tolist())

    def _fetch_single(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        cache_path = os.path.join(self.raw_data_dir, f"{ticker}.parquet")

        if os.path.exists(cache_path):
            return pd.read_parquet(cache_path)

        # no yfinance o `end` é exclusivo -- soma 1 dia pra incluir o próprio `end`
        end_exclusivo = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        hist = yf.Ticker(f"{ticker}.SA").history(start=start, end=end_exclusivo, auto_adjust=True)

        if hist.empty:
            # Não grava cache em caso de falha: um resultado vazio aqui quase sempre é
            # erro transitório do Yahoo (throttling/sessão), não ausência real de dado
            # (ação negociada tem histórico). Sem cache, a próxima chamada tenta de novo
            # em vez de ficar presa num "vazio" permanente.
            return pd.DataFrame(columns=["date", "ticker", "open", "high", "low", "close", "volume"])

        df = hist[["Open", "High", "Low", "Close", "Volume"]].reset_index()
        df.columns = ["date", "open", "high", "low", "close", "volume"]
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df.insert(1, "ticker", ticker)

        df.to_parquet(cache_path, index=False)
        return df

    def fetch_all(self, tickers: List[str], start: str = INICIO_DOWNLOAD, end: str = FIM_AMOSTRA,
                  pause_s: float = 0.3) -> pd.DataFrame:
        """
        Busca (ou lê do cache) o histórico diário de preços de `start` a `end` para uma lista
        de tickers. Tickers sem dados no Yahoo Finance (deslistados, código sem
        correspondência lá etc.) são pulados com um aviso — não interrompem os demais.
        """
        df_list = []
        falhas = []

        for ticker in tickers:
            cache_path = os.path.join(self.raw_data_dir, f"{ticker}.parquet")
            was_cached = os.path.exists(cache_path)
            try:
                df = self._fetch_single(ticker, start=start, end=end)
                if df.empty:
                    falhas.append(ticker)
                else:
                    df_list.append(df)
            except Exception as e:
                falhas.append(ticker)
                print(f"Aviso: falha ao buscar {ticker}: {e}")
                continue

            # Só espera quando de fato bateu na rede, pra não atrasar leituras do cache
            if not was_cached:
                time.sleep(pause_s)

        if falhas:
            print(f"\n{len(falhas)} ticker(s) sem dados no Yahoo Finance: {falhas}")

        if not df_list:
            raise FileNotFoundError("Nenhum dado do Yahoo Finance foi carregado.")

        return pd.concat(df_list, ignore_index=True)


class CDIDataFetcher:
    """
    Coleta a série diária do CDI direto da API do Banco Central (SGS, série 12 —
    "Taxa de juros - CDI", % ao dia). Usado como proxy de ativo livre de risco
    pra calcular retorno em excesso dos ativos.
    """

    BASE_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.12/dados"

    def __init__(self, cache_dir: str = PASTA_RAW):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def fetch_daily_cdi(self, start: str = INICIO_DOWNLOAD, end: str = FIM_AMOSTRA) -> pd.DataFrame:
        """
        Retorna um DataFrame com colunas `date` e `cdi_daily` (taxa do CDI do dia,
        em fração — ex: 0.00052496 = 0,052496% ao dia).
        """
        end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)

        cache_path = os.path.join(self.cache_dir, f"cdi_{start_ts.date()}_{end_ts.date()}.parquet")
        if os.path.exists(cache_path):
            return pd.read_parquet(cache_path)

        df = _baixar_sgs(self.BASE_URL, start_ts, end_ts)
        df["cdi_daily"] = df["valor"] / 100.0
        df = df[["date", "cdi_daily"]]

        df.to_parquet(cache_path, index=False)
        return df


def _baixar_sgs(url: str, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
        """Série diária do SGS/Banco Central: colunas date e valor, ordenadas."""
        # A API do BCB limita consultas de série diária a uma janela de até 10 anos,
        # então quebramos o período pedido em blocos de 5 em 5 anos.
        df_list = []
        chunk_start = start_ts
        while chunk_start <= end_ts:
            chunk_end = min(chunk_start + pd.DateOffset(years=5) - pd.Timedelta(days=1), end_ts)
            params = {
                "formato": "json",
                "dataInicial": chunk_start.strftime("%d/%m/%Y"),
                "dataFinal": chunk_end.strftime("%d/%m/%Y"),
            }
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            df_list.append(pd.DataFrame(response.json()))
            chunk_start = chunk_end + pd.Timedelta(days=1)

        df = pd.concat(df_list, ignore_index=True)
        df["date"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
        df["valor"] = pd.to_numeric(df["valor"])
        return df[["date", "valor"]].drop_duplicates("date").sort_values("date").reset_index(drop=True)


class DolarDataFetcher:
    """Dólar comercial PTAX de venda, diário (SGS/Banco Central, série 1), em R$."""

    BASE_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.1/dados"

    def __init__(self, cache_dir: str = PASTA_RAW):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def fetch_daily_dolar(self, start: str = INICIO_DOWNLOAD, end: str = FIM_AMOSTRA) -> pd.DataFrame:
        """Retorna as colunas `date` e `dolar` (R$ por US$)."""
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        cache_path = os.path.join(self.cache_dir, f"dolar_{start_ts.date()}_{end_ts.date()}.parquet")
        if os.path.exists(cache_path):
            return pd.read_parquet(cache_path)

        df = _baixar_sgs(self.BASE_URL, start_ts, end_ts).rename(columns={"valor": "dolar"})
        df.to_parquet(cache_path, index=False)
        return df
