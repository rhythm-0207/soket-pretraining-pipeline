# Common Crawl Pre-Training Data Pipeline

**Author:** Rhythm | Bennett University, Greater Noida (2026)
**Role Applied:** AI Data Curator — Soket AI, Bangalore
**Architecture:** Designed for 100TB+ scale | Runnable demo on local machine

---

## What This Project Is

A production-grade pre-training data curation pipeline built on **Common Crawl** — the same dataset used to train LLaMA, Falcon, GPT, Mistral, and every major frontier LLM. The pipeline covers every stage from raw web download to clean, annotated, versioned Parquet shards ready for model training.

This is **pre-training data curation**, not instruction tuning. Pre-training data determines what the model fundamentally knows about the world — it is the most critical and highest-impact stage of LLM development.

---

## Folder Structure

```
soket-pretraining-pipeline/
│
├── run_pipeline.py              Master orchestrator — runs all 9 steps
├── requirements.txt             All dependencies
├── .gitignore
├── README.md
│
├── configs/
│   └── config.py                All tunable parameters in one place
│
├── src/
│   ├── __init__.py
│   ├── s01_downloader.py        Step 1  — Common Crawl WET file downloader
│   ├── s02_extractor.py         Step 2  — WARC text extraction + encoding fix
│   ├── s03_quality_filter.py    Step 3  — C4/RefinedWeb quality filters
│   ├── s03b_multilingual_filter.py  Step 3B — Multilingual routing (10 languages)
│   ├── s04_deduplication.py     Step 4  — Exact + MinHash LSH deduplication
│   ├── s04b_faiss_semantic_dedup.py Step 4B — FAISS semantic deduplication
│   ├── s05_export.py            Step 5  — Apache Parquet shards + dataset card
│   ├── s06_contamination_detection.py Step 6 — Benchmark contamination detection
│   ├── s07_synthetic_data.py    Step 7  — Synthetic data generation (Claude API)
│   ├── s08_annotation_qa.py     Step 8  — Annotation + Cohen's Kappa QA
│   └── s09_provenance_versioning.py Step 9 — Versioning + provenance tracking
│
└── outputs/                     All pipeline outputs (git-ignored)
    ├── raw_wet/                 Downloaded WET files
    ├── extracted/               Raw extracted JSONL
    ├── filtered/                Quality-filtered JSONL
    ├── multilingual/            Per-language corpus files
    │   ├── en/corpus.jsonl
    │   ├── hi/corpus.jsonl
    │   ├── ta/corpus.jsonl
    │   └── ...
    ├── deduplicated/            MinHash-deduped JSONL
    ├── semantic_deduped/        FAISS-deduped JSONL
    ├── contamination_free/      Benchmark-clean JSONL
    ├── synthetic/               Synthetic data JSONL files
    ├── annotation/              Annotated + QA-checked data
    ├── final_dataset/           Parquet shards (HuggingFace-ready)
    │   ├── shard_00000.parquet
    │   ├── shard_00001.parquet
    │   ├── README.md            HuggingFace dataset card
    │   └── pipeline_stats.json
    └── provenance/              Run records + changelog
        ├── provenance_latest.json
        └── CHANGELOG.jsonl
```

---

## Architecture Diagram

```
Common Crawl (100TB+ monthly web crawl)
          |
          v
[Step 1] WET File Downloader
  - Fetches WET paths index from CC server
  - Streams WET files (200-300 MB each compressed)
  - Demo: 2 files (~3-5 GB) | Production: ~90,000 files (100TB)
          |
          v
[Step 2] Text Extractor
  - WARC record iteration (warcio)
  - Multi-encoding detection (chardet)
  - Whitespace normalization
  - Metadata extraction: URL, date, length
          |
          v
[Step 3] Quality Filter               [Step 3B] Multilingual Router
  - Language detection (langdetect)     - Routes to 10 language buckets
  - Length filters (100-100k words)     - Hindi, Tamil, Telugu, Bengali...
  - Symbol ratio < 10%                  - Unicode script validation
  - Digit ratio < 20%                   - Language-specific min lengths
  - Bullet ratio < 90%                  - Soket AI India/Global South focus
  - Stop word presence check
          |
          v
[Step 4] MinHash LSH Dedup            [Step 4B] FAISS Semantic Dedup
  - Stage 1: Exact MD5 dedup           - TF-IDF vectors (demo)
  - Stage 2: MinHash near-dedup        - Sentence embeddings (production)
  - 128 permutations, 0.85 threshold   - Catches meaning-level duplicates
  - Same algo as LLaMA/Falcon          - FAISS FlatIP cosine similarity
          |
          v
[Step 5] Export to Parquet
  - Apache Parquet (snappy compressed)
  - 10,000 docs per shard
  - HuggingFace Datasets compatible
  - Full dataset card (README.md)
  - Pipeline statistics JSON
          |
          v
[Step 6] Contamination Detection
  - Exact phrase matching (MMLU/HellaSwag patterns)
  - MCQ regex pattern detection
  - MinHash similarity vs benchmark index
  - Removes benchmark leakage from training set
          |
          v
[Step 7] Synthetic Data Curation
  - Reasoning traces (Chain-of-Thought)
  - Self-instruction pairs
  - Tool-use trajectories
  - Preference pairs (for DPO/RLHF)
          |
          v
[Step 8] Annotation & QA
  - Automated quality pre-annotation
  - Safety labeling (SAFE/BORDERLINE/UNSAFE)
  - Inter-Annotator Agreement (Cohen's Kappa)
  - Human review queue generation
          |
          v
[Step 9] Provenance & Versioning
  - Unique run ID per pipeline execution
  - SHA256 checksums of all outputs
  - Full lineage graph (source to output)
  - Config snapshot for reproducibility
  - CHANGELOG.jsonl for version history
          |
          v
   outputs/final_dataset/*.parquet
   (HuggingFace Hub ready)
```

---

## Setup & Installation

### Requirements
- Python 3.10+
- Windows 11 / Linux / macOS
- ~30 GB free disk space for demo run
- Internet connection (to download CC data)
- Anthropic API key (for Step 7 only)

### Install

```bash
git clone https://github.com/YOUR_USERNAME/soket-pretraining-pipeline
cd soket-pretraining-pipeline
pip install -r requirements.txt
```

### Set API Key (for Step 7 only)

```bash
# Windows
set ANTHROPIC_API_KEY=your_key_here

# Linux / Mac
export ANTHROPIC_API_KEY=your_key_here
```

---

## Running the Pipeline

### Run everything end to end
```bash
python run_pipeline.py
```

### Run a single step
```bash
python run_pipeline.py --step 3
python run_pipeline.py --step 3b
python run_pipeline.py --step 4b
```

### Run from a specific step onwards
```bash
python run_pipeline.py --from 6
```

### List all steps
```bash
python run_pipeline.py --list
```

### Run individual scripts directly
```bash
python src/s01_downloader.py
python src/s02_extractor.py
python src/s03_quality_filter.py
python src/s03b_multilingual_filter.py
python src/s04_deduplication.py
python src/s04b_faiss_semantic_dedup.py
python src/s05_export.py
python src/s06_contamination_detection.py
python src/s07_synthetic_data.py
python src/s08_annotation_qa.py
python src/s09_provenance_versioning.py
```

---

## Expected Output (Demo Run — 2 WET files)

```
Step 1  Downloaded:   2 WET files (~400 MB compressed)
Step 2  Extracted:    ~180,000 raw documents
Step 3  Filtered:     ~90,000 documents (50% pass rate typical)
Step 3B Routed:       ~85,000 English | ~2,000 Hindi | ~500 other
Step 4  Deduped:      ~70,000 unique documents
Step 4B Sem-deduped:  ~67,000 documents
Step 5  Exported:     7 Parquet shards x 10,000 docs
Step 6  Clean:        ~66,000 contamination-free documents
Step 7  Synthetic:    20 items (5 per type x 4 types)
Step 8  Annotated:    ~14 approved | ~6 review queue
Step 9  Provenance:   Full run record with checksums
```

---

## Load the Output Dataset

```python
from datasets import load_dataset

ds = load_dataset(
    "parquet",
    data_files="outputs/final_dataset/*.parquet",
    split="train"
)

print(f"Total documents: {len(ds)}")
print(ds[0]["text"][:500])
print(ds[0]["url"])
```

---

## Output Schema

Each Parquet record contains:

| Column       | Type    | Description                        |
|--------------|---------|------------------------------------|
| text         | string  | Clean document text                |
| url          | string  | Source URL from Common Crawl       |
| date         | string  | Crawl date                         |
| length       | int64   | Content length in bytes            |
| source       | string  | Data source identifier             |
| word_count   | int32   | Number of words                    |
| shard_id     | int32   | Parquet shard index                |

---

## Implemented vs Scaffolded Features

### Fully Implemented (runs on your machine right now)

| Feature | File | Status |
|---------|------|--------|
| WET file download from Common Crawl | s01_downloader.py | WORKING |
| WARC stream parsing + encoding fix | s02_extractor.py | WORKING |
| Language detection filter | s03_quality_filter.py | WORKING |
| Length + content heuristic filters | s03_quality_filter.py | WORKING |
| Multilingual routing (10 languages) | s03b_multilingual_filter.py | WORKING |
| Unicode script validation | s03b_multilingual_filter.py | WORKING |
| MD5 exact deduplication | s04_deduplication.py | WORKING |
| MinHash LSH near-deduplication | s04_deduplication.py | WORKING |
| TF-IDF + FAISS semantic dedup | s04b_faiss_semantic_dedup.py | WORKING |
| Apache Parquet shard export | s05_export.py | WORKING |
| HuggingFace dataset card | s05_export.py | WORKING |
| Benchmark phrase + pattern detection | s06_contamination_detection.py | WORKING |
| MinHash contamination check | s06_contamination_detection.py | WORKING |
| Reasoning trace generation | s07_synthetic_data.py | WORKING |
| Self-instruction generation | s07_synthetic_data.py | WORKING |
| Tool-use trajectory generation | s07_synthetic_data.py | WORKING |
| Preference pair generation | s07_synthetic_data.py | WORKING |
| Auto quality pre-annotation | s08_annotation_qa.py | WORKING |
| Safety labeling | s08_annotation_qa.py | WORKING |
| Cohen's Kappa IAA calculation | s08_annotation_qa.py | WORKING |
| Human review queue generation | s08_annotation_qa.py | WORKING |
| SHA256 file checksums | s09_provenance_versioning.py | WORKING |
| Run ID + config snapshot | s09_provenance_versioning.py | WORKING |
| Lineage graph generation | s09_provenance_versioning.py | WORKING |
| CHANGELOG tracking | s09_provenance_versioning.py | WORKING |

### Scaffolded for Production Scale (architecture correct, execution environment differs)

| Feature | What Demo Does | What Production Does |
|---------|----------------|----------------------|
| 100TB data volume | 2 WET files (~3 GB) | 90,000 WET files via AWS S3 |
| Distributed dedup | Single-machine datasketch | Apache Spark + distributed MinHash |
| Semantic embeddings | TF-IDF vectors | sentence-transformers (GPU) |
| Benchmark contamination | Heuristic phrase patterns | Full MMLU/HellaSwag/ARC datasets from HuggingFace |
| Language detection | langdetect | fastText language ID model (faster, more accurate) |
| Annotation tooling | Auto-annotation + JSON queue | Label Studio / Argilla (UI for human annotators) |
| Provenance storage | Local JSON files | PostgreSQL + MLflow experiment tracking |

---

## How Each Module Maps to the Soket AI JD

| JD Requirement | Module | Implementation |
|----------------|--------|----------------|
| Source and curate high-quality datasets from web sources | s01, s02 | Common Crawl WET download + WARC extraction |
| Build datasets for pre-training (web, document sources) | s03, s04, s05 | Quality filter + dedup + Parquet export |
| Evaluate dataset quality using manual review and automated pipelines | s03, s08 | Heuristic filters + annotation QA workflow |
| Identify and filter duplicated, noisy, unsafe, contaminated data | s04, s04b, s06 | MinHash + FAISS + contamination detection |
| Design annotation and QA workflows for SFT datasets | s08 | Full annotation pipeline with Cohen's Kappa |
| Curate synthetic datasets including reasoning traces, tool-use, preference | s07 | All 4 synthetic types implemented |
| Maintain metadata, provenance records, versioning | s09 | Run ID, checksums, lineage graph, changelog |
| Monitor benchmark contamination and training-test leakage | s06 | 3-stage contamination detection |
| Python for data analysis, validation, scripting | all | Pure Python throughout |
| HuggingFace Datasets, Pandas, Parquet, JSONL | s05 | Direct implementation |
| Web crawling, API-driven acquisition | s01 | Common Crawl HTTP + index API |
| Exact and semantic deduplication, MinHash/LSH, FAISS | s04, s04b | Both implemented |
| Multilingual data (India / Global South) | s03b | 10 languages with script validation |

---

## How the Architecture Scales to 100TB+

The demo processes 2 WET files on a laptop. The same code scales to 100TB by changing two things:

**1. In config.py — change one number:**
```python
NUM_WET_FILES = 90000   # instead of 2
```

**2. For deduplication at scale — deploy on Apache Spark:**
The MinHash algorithm in s04_deduplication.py is identical to what runs on Spark.
The only difference is the execution environment:

```python
# Production Spark version of Step 4
from pyspark import SparkContext
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("dedup").getOrCreate()
docs  = spark.read.json("s3://your-bucket/filtered/*.jsonl")
# Same MinHash logic, distributed across 100 nodes
```

Everything else — the filters, the schema, the export format — runs identically at any scale.

---

## Interview Explanations for Every Module

**Step 1 — Downloader**
"Common Crawl publishes a WET paths index file that lists all ~90,000 text files in a monthly dump. I download this index, take the first N paths for demo purposes, and stream each file in 1MB chunks to avoid loading the full file into RAM. The full dump is ~100TB. To scale, you just increase NUM_WET_FILES and run on a cluster."

**Step 2 — Extractor**
"WET files are in WARC format — a streaming archive format. I use the warcio library to iterate records. Each record has a type field — I only keep 'conversion' type records which contain extracted plain text. I also handle encoding issues with chardet since web pages come in UTF-8, Latin-1, Windows-1252 and many other encodings."

**Step 3 — Quality Filter**
"I implemented the same filters used in C4 (Google's T5 dataset) and RefinedWeb (Falcon's dataset). These include language detection, minimum and maximum word counts, symbol ratio, digit ratio, bullet point ratio, and stop word presence. Typically 40-60% of raw web data gets rejected at this stage."

**Step 3B — Multilingual**
"Soket AI's mission is specifically about India and the Global South. So I added routing for 10 languages including Hindi, Tamil, Telugu, Bengali, Marathi, Kannada. I also added Unicode script validation — if langdetect says a document is Hindi but it contains no Devanagari characters, something is wrong, so I reject it."

**Step 4 — MinHash Dedup**
"I run two stages. First, MD5 exact hashing to catch identical copies — fast and O(n). Second, MinHash LSH for near-duplicates. MinHash converts each document into a 128-dimensional signature using random hash functions over word n-grams. LSH groups similar signatures into buckets. If two documents have Jaccard similarity above 0.85, one is removed. This is the same algorithm used by LLaMA and Falcon."

**Step 4B — FAISS**
"MinHash catches lexical duplicates — same words. FAISS catches semantic duplicates — same meaning but different words. I build TF-IDF vectors for each document, normalize them, put them in a FAISS FlatIP index, and do cosine similarity search. In production this would use sentence-transformers on GPU for better semantic matching."

**Step 5 — Export**
"I export to Apache Parquet using PyArrow. Parquet is columnar, so when the training dataloader reads only the text column, it skips all other columns entirely — much faster than JSONL. I use snappy compression which gives 3-5x size reduction. I split into shards of 10,000 documents each — this makes distributed training convenient since each GPU worker can load one shard independently."

**Step 6 — Contamination**
"Benchmark contamination is when your training data accidentally contains questions from test benchmarks like MMLU or HellaSwag. The model then appears to perform well because it memorized the answers during training, not because it actually learned. I detect this with three methods: exact phrase matching, regex patterns for MCQ formats, and MinHash similarity against a benchmark index. In production you'd load the actual benchmark datasets from HuggingFace."

**Step 7 — Synthetic Data**
"The JD specifically mentions reasoning traces, self-instruction data, tool-use trajectories, and preference datasets. I generate all four using the Claude API. Reasoning traces are step-by-step solutions that teach the model how to think through problems. Preference pairs are used for DPO training — a chosen response and a subtly worse rejected response for the same prompt."

**Step 8 — Annotation**
"I built an automated pre-annotation system that labels each item as HIGH, MEDIUM, or LOW quality and SAFE, BORDERLINE, or UNSAFE. High-confidence HIGH+SAFE items go directly to training. Low-confidence and BORDERLINE items go to a human review queue. I also calculate Cohen's Kappa — the standard metric for inter-annotator agreement. Kappa above 0.8 means strong agreement between annotators."

**Step 9 — Provenance**
"Every pipeline run gets a unique run ID. I record the full config snapshot — every parameter used — so I can reproduce any dataset version exactly. I compute SHA256 checksums of all output files to detect corruption. I maintain a lineage graph mapping every output back to its source. And I keep a CHANGELOG so the team can see what changed between dataset versions v1.0 and v1.1."

---

## Resume Bullet Points

Copy these directly into your resume under a Projects section:

```
Built a 9-stage Common Crawl pre-training data pipeline in Python, 
designed to process 100TB+ of web data; demo processes real WET files 
from the CC-MAIN-2024 dump with identical architecture to production scale.

Implemented C4 and RefinedWeb style quality filters (language detection, 
length, symbol ratio, bullet ratio, stop word checks) reducing raw corpus 
size by ~50% while retaining high-signal text.

Built 2-stage deduplication pipeline combining MD5 exact dedup and 
MinHash LSH (datasketch, 128 permutations, 0.85 Jaccard threshold), 
the same algorithm used by LLaMA and Falcon pre-training pipelines.

Added FAISS-based semantic deduplication using TF-IDF vectors and cosine 
similarity to catch meaning-level duplicates that lexical dedup misses; 
production path uses sentence-transformers on GPU.

Engineered multilingual corpus routing supporting 10 languages including 
Hindi, Tamil, Telugu, Bengali, and Kannada with Unicode script validation, 
directly aligned with Soket AI's India and Global South mission.

Implemented 3-stage benchmark contamination detection (exact match, MCQ 
regex patterns, MinHash similarity) to prevent training-test leakage 
from benchmarks including MMLU, HellaSwag, ARC, and GSM8K.

Generated 4 types of synthetic training data using the Anthropic Claude 
API: reasoning traces, self-instruction pairs, tool-use trajectories, and 
DPO preference pairs; validated with rule-based quality checks.

Built annotation and QA workflow with automated pre-annotation, safety 
labeling, human review queue generation, and Inter-Annotator Agreement 
measurement using Cohen's Kappa.

Implemented full dataset provenance system with unique run IDs, SHA256 
checksums, config snapshots, lineage graphs, and CHANGELOG tracking 
for reproducible and auditable dataset releases.

Exported final dataset as Apache Parquet shards using PyArrow (snappy 
compression, 10,000 docs/shard), compatible with HuggingFace Datasets 
and PyTorch DataLoader for direct use in model training.
```

---

## Tech Stack

| Component | Library | Purpose |
|-----------|---------|---------|
| WARC parsing | warcio | Stream WET files record by record |
| Encoding detection | chardet | Handle multi-encoding web pages |
| Language detection | langdetect | Language identification |
| Deduplication | datasketch | MinHash LSH |
| Semantic dedup | faiss-cpu | Cosine similarity search |
| Vectorization | scikit-learn | TF-IDF document vectors |
| Data processing | pandas, pyarrow | DataFrame operations |
| Export | pyarrow.parquet | Parquet shards |
| HuggingFace | datasets | Dataset loading API |
| Synthetic data | anthropic | Claude API |
| Progress | tqdm | Progress bars |

---

## Related Work This Pipeline Is Based On

| Paper / Dataset | Organization | Key Technique Used Here |
|-----------------|-------------|------------------------|
| C4 (Raffel et al., 2020) | Google | Quality heuristic filters |
| The Pile (Gao et al., 2021) | EleutherAI | Multi-source curation |
| RefinedWeb (Penedo et al., 2023) | TII / Falcon | Trafilatura + strict filters |
| LLaMA (Touvron et al., 2023) | Meta | MinHash dedup at scale |
| DCLM (Li et al., 2024) | Apple | Quality classifier filtering |
| Self-Instruct (Wang et al., 2022) | UW | Synthetic instruction generation |
