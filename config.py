"""IMDb Movie Review Sentiment Analyzer — configuration."""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / 'IMDB Dataset.csv'
CACHE = ROOT / 'cache'
TITLE = 'IMDb Movie Review Sentiment Analyzer'
VERSION = '3.0.0'
SEED = 42
MAX_TEXT = 12000
MAX_ROWS = 200
MAX_UPLOAD = 10 * 1024**2
THRESHOLD = .65
MODEL_ID = 'distilbert/distilbert-base-uncased-finetuned-sst-2-english'
MODEL_REVISION = os.getenv('MODEL_REVISION', 'main')
ENABLE_TRANSFORMER = os.getenv('ENABLE_TRANSFORMERS', 'false').lower() == 'true'
ENABLE_METADATA = os.getenv('ENABLE_METADATA', 'false').lower() == 'true'
METADATA_URL = 'https://quantavil.github.io/imdb-dataset/titles.json.gz'
CACHE_TTL = 7 * 86400
