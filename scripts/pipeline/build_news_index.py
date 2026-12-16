import logging

import pandas as pd
from sentence_transformers import SentenceTransformer

from stock_intelligence.config import EMBED_MODEL, NEWS_FILE, NEWS_INDEX_DIR, setup_logging
from stock_intelligence.rag.index import TABLE_NAME, build_index, news_documents


logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging("build_news_index")
    docs = news_documents(pd.read_parquet(NEWS_FILE))
    logger.info("Loaded %s news documents from %s", len(docs), NEWS_FILE)
    n = build_index(docs, NEWS_INDEX_DIR, SentenceTransformer(EMBED_MODEL))
    logger.info("Wrote LanceDB table '%s' with %s rows → %s", TABLE_NAME, n, NEWS_INDEX_DIR)


if __name__ == "__main__":
    main()
