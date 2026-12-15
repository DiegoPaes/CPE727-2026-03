"""Convert an MMC validation metrics CSV file into a Markdown table."""

import argparse
import csv
from pathlib import Path


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_CSV = (
    PROJECT_DIRECTORY / "results" / "validation_metrics_20261213_234531.csv"
)
EXPECTED_COLUMNS = {
    "model",
    "amplitude_pu",
    "settling_time_ms",
    "ripple_mean_percent",
    "ripple_max_deviation_percent",
    "circulating_filtered_max_deviation_pu",
}


def convert_csv_to_markdown(input_csv, output_markdown=None):
    """Convert validation metrics rows into a formatted Markdown table.

    Args:
        input_csv: CSV file containing validation metrics.
        output_markdown: Destination Markdown path. Defaults to the CSV path
            with a ``.md`` extension.

    Returns:
        Path to the generated Markdown file.

    Raises:
        ValueError: If the CSV is empty or lacks required metric columns.
    """
    input_csv = Path(input_csv)
    if output_markdown is None:
        output_markdown = input_csv.with_suffix(".md")
    else:
        output_markdown = Path(output_markdown)

    with input_csv.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"O CSV não contém cabeçalhos: {input_csv}")
        missing_columns = EXPECTED_COLUMNS.difference(reader.fieldnames)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Colunas ausentes no CSV: {missing}")
        rows = list(reader)

    if not rows:
        raise ValueError(f"O CSV não contém linhas de métricas: {input_csv}")

    amplitude_order = {1.1: 0, 0.5: 1}
    rows.sort(
        key=lambda row: amplitude_order.get(float(row["amplitude_pu"]), 2)
    )

    table_lines = [
        f"# Métricas de validação: `{input_csv.name}`",
        "",
        "| Modelo | Referência (p.u.) | Acomodação (ms) | Ripple médio ± maior desvio (%) | Desvio máximo da corrente circulante filtrada (p.u.) | THD-F médio das fases (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        model = row["model"].replace("|", "\\|")
        ripple = (
            f"{float(row['ripple_mean_percent']):.4f} ± "
            f"{float(row['ripple_max_deviation_percent']):.4f}"
        )
        circulating_current_deviation = float(
            row["circulating_filtered_max_deviation_pu"]
        )
        thd_value = row.get("load_current_thd_mean_percent", "")
        thd_display = (
            f"{float(thd_value):.4f}" if thd_value not in (None, "") else "N/D"
        )
        table_lines.append(
            f"| {model} | {float(row['amplitude_pu']):.1f} | "
            f"{float(row['settling_time_ms']):.3f} | {ripple} | "
            f"{circulating_current_deviation:.6f} | {thd_display} |"
        )

    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    output_markdown.write_text("\n".join(table_lines) + "\n", encoding="utf-8")
    return output_markdown


def main():
    """Parse command-line paths and generate the Markdown table."""
    parser = argparse.ArgumentParser(
        description="Converte um CSV de métricas MMC para uma tabela Markdown."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=DEFAULT_INPUT_CSV,
        type=Path,
        help="CSV de entrada (padrão: arquivo de validação mais recente configurado).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Caminho do Markdown de saída (padrão: mesmo nome do CSV com extensão .md).",
    )
    args = parser.parse_args()
    markdown_path = convert_csv_to_markdown(args.csv_path, args.output)
    print(f"Tabela Markdown salva em {markdown_path}")


if __name__ == "__main__":
    main()