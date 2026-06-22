"""
Ingest documents into the knowledge base.

Usage:
    python scripts/ingest.py --dir data/raw
    python scripts/ingest.py --dir data/raw --collection my_kb
"""
from __future__ import annotations

import typer

from src.core.llamaindex_setup import setup_llamaindex
from src.core.logging import setup_logging
from src.ingestion.llamaindex_pipeline import ingest_directory

app = typer.Typer()


@app.command()
def main(
    directory: str = typer.Option("data/raw", "--dir", "-d", help="Directory to ingest."),
    collection: str | None = typer.Option(None, "--collection", "-c"),
) -> None:
    setup_logging()
    setup_llamaindex()
    ingest_directory(directory, collection=collection)
    typer.echo(f"✅ Ingested '{directory}' into the knowledge base.")


if __name__ == "__main__":
    app()
