"""Update the LanceDB filings index with the chunks of data/raw/filings_text/ that it does not have yet."""

import argparse
import json
import logging

from sentence_transformers import SentenceTransformer

from stock_intelligence.config import EMBED_MODEL, FILINGS_INDEX_DIR, FILINGS_TEXT_RAW_DIR, setup_logging
from stock_intelligence.data.filings import filing_documents
from stock_intelligence.rag.index import update_index
from stock_intelligence.rag.retrieve_news import FILINGS_TABLE

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Update the filings index incrementally")
    parser.add_argument("--full", action="store_true", help="Rebuild the whole index from scratch")
    args = parser.parse_args()

    setup_logging("build_filings_index")
    records = [json.loads(p.read_text()) for p in sorted(FILINGS_TEXT_RAW_DIR.glob("*/*.json"))]
    docs = filing_documents(records)
    print(f"{len(records)} filings → {len(docs)} chunks")
    added, total = update_index(docs, FILINGS_INDEX_DIR, SentenceTransformer(EMBED_MODEL), EMBED_MODEL,
                                full=args.full, table_name=FILINGS_TABLE)
    logger.info("Filings index: +%s chunks, %s in total → %s", added, total, FILINGS_INDEX_DIR)
    print(f"Filings index: +{added} new chunks, {total} in total")


if __name__ == "__main__":
    main()
