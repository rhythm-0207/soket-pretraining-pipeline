# ============================================================
#  Pre-Training Data Pipeline — Configuration
#  Designed for 100TB+ scale, tested on local sample
# ============================================================

# Common Crawl settings
COMMON_CRAWL_DUMP = "CC-MAIN-2024-10"
NUM_WET_FILES     = 2                    # Change to 90000 for full 100TB scale
BASE_CC_URL       = "https://data.commoncrawl.org"
WET_PATHS_URL     = f"https://data.commoncrawl.org/crawl-data/{COMMON_CRAWL_DUMP}/wet.paths.gz"

# Output
OUTPUT_DIR        = "outputs"
SHARD_SIZE        = 5                    # Docs per Parquet shard (small for demo; use 10000 in production)

# Language filter
TARGET_LANGUAGES  = ["en"]              # Add "hi","ta","te" etc for multilingual
LANG_CONFIDENCE   = 0.8

# Quality filters
# NOTE: Demo uses 40 words min because mock docs are shorter.
# Production uses 100+ words min for proper web documents.
MIN_WORDS         = 40                  # Production: 100
MAX_WORDS         = 100_000
MIN_LINES         = 1                   # Production: 3
MIN_AVG_LINE_LEN  = 3                   # Production: 10
MAX_SYMBOL_RATIO  = 0.1
MAX_DIGIT_RATIO   = 0.2
MAX_BULLET_RATIO  = 0.9
STOP_WORDS_MIN    = 2

# Deduplication
MINHASH_PERMS     = 128
MINHASH_THRESHOLD = 0.85
NGRAM_SIZE        = 5

# Logging
LOG_EVERY         = 1000
