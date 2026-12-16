"""Gera ``mdi-icons.tex`` com os caminhos SVG dos ícones listados em ``icons.txt``.

Material Design Icons (https://pictogrammers.com/library/mdi/), licença
Apache 2.0. Os dados vêm do pacote npm ``@mdi/js`` (versão fixada abaixo),
baixado uma vez e guardado em ``tools/.cache/``.

Uso (na pasta do seminário):

    python3 tools/mdi_icons.py            # lê icons.txt, escreve mdi-icons.tex

``icons.txt`` tem um nome por linha, no formato do site (kebab-case), por
exemplo ``white-balance-sunny``; linhas vazias e ``#`` são ignoradas.
"""

from __future__ import annotations

import re
import sys
import urllib.request
from pathlib import Path

MDI_VERSION = "7.4.47"
URL = f"https://cdn.jsdelivr.net/npm/@mdi/js@{MDI_VERSION}/mdi.js"

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "tools" / ".cache" / f"mdi-js-{MDI_VERSION}.js"
LIST = ROOT / "icons.txt"
OUT = ROOT / "mdi-icons.tex"


def load_paths() -> dict[str, str]:
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as r:
            CACHE.write_bytes(r.read())
    return dict(re.findall(r'export var (mdi\w+) = "([^"]*)"', CACHE.read_text()))


def js_name(kebab: str) -> str:
    """``white-balance-sunny`` -> ``mdiWhiteBalanceSunny``."""
    return "mdi" + "".join(part[:1].upper() + part[1:] for part in kebab.split("-"))


def main() -> int:
    names = [
        line.split("#", 1)[0].strip()
        for line in LIST.read_text().splitlines()
    ]
    names = sorted({n for n in names if n})
    paths = load_paths()
    missing = [n for n in names if js_name(n) not in paths]
    if missing:
        print("ícones não encontrados no MDI " + MDI_VERSION + ": " + ", ".join(missing), file=sys.stderr)
        return 1
    lines = [
        f"% Gerado por tools/mdi_icons.py a partir de icons.txt — não editar à mão.",
        f"% Material Design Icons {MDI_VERSION} (Pictogrammers), licença Apache 2.0.",
    ]
    lines += [f"\\mdidefine{{{n}}}{{{paths[js_name(n)]}}}" for n in names]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{len(names)} ícones -> {OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
