import logging
from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer

from stock_intelligence.rag.index import MODEL_NAME, TABLE_NAME, build_index, news_documents

BASE_DIR = Path(__file__).resolve().parent.parent
NEWS_FILE = BASE_DIR / "data" / "processed" / "news.parquet"
INDEX_DIR = BASE_DIR / "data" / "indexes" / "news_lancedb"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "build_news_index.log"

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    docs = news_documents(pd.read_parquet(NEWS_FILE))
    logger.info("Loaded %s news documents from %s", len(docs), NEWS_FILE)
    n = build_index(docs, INDEX_DIR, SentenceTransformer(MODEL_NAME))
    logger.info("Wrote LanceDB table '%s' with %s rows → %s", TABLE_NAME, n, INDEX_DIR)


if __name__ == "__main__":
    main()
