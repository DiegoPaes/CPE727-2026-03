from pathlib import Path
import os

# Caminhos relativos a codigo/, com sobrescrita opcional por variavel de ambiente.
ROOT = Path(__file__).resolve().parent
PASTA = ROOT / os.environ.get('GENESYS_ROOT', 'dados/IEEE_UPLOAD')
PASTA_PROCESSADOS = ROOT / os.environ.get('GENESYS_PROCESSADOS', 'dados/processados')
SAIDA = ROOT / '06_Resultados' / 'analise_completa'
SAIDA.mkdir(parents=True, exist_ok=True)
FS = 30.72e6  # inferida experimentalmente, nao confirmada documentalmente
FC = 3600e6   # inferida experimentalmente
PASTAS = ['5M','10M','15M','20M']
SEMENTE = 42
