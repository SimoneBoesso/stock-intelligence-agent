"""Update the LanceDB news index with the articles of news.parquet that it does not have yet.

By default only new articles are embedded (seconds on a normal day). ``--full``
re-embeds the whole archive: about an hour on a CPU for 200k+ articles.
"""

import argparse
import logging

import pandas as pd
from sentence_transformers import SentenceTransformer

from stock_intelligence.config import EMBED_MODEL, NEWS_FILE, NEWS_INDEX_DIR, setup_logging
from stock_intelligence.rag.index import TABLE_NAME, news_documents, update_index

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Update the news index incrementally")
    parser.add_argument("--full", action="store_true", help="Rebuild the whole index from scratch")
    args = parser.parse_args()

    setup_logging("build_news_index")
    docs = news_documents(pd.read_parquet(NEWS_FILE))
    logger.info("Loaded %s news documents from %s", len(docs), NEWS_FILE)
    added, total = update_index(docs, NEWS_INDEX_DIR, SentenceTransformer(EMBED_MODEL), EMBED_MODEL, full=args.full)
    logger.info("LanceDB table '%s': +%s rows, %s in total → %s", TABLE_NAME, added, total, NEWS_INDEX_DIR)
    print(f"News index: +{added} new articles, {total} in total")


if __name__ == "__main__":
    main()
