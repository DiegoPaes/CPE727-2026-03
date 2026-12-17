#!/usr/bin/env python3
"""Entrypoint raiz para execução do pipeline de séries temporais (delega para ai.run)."""

from ai.run import main

if __name__ == "__main__":
    raise SystemExit(main())
