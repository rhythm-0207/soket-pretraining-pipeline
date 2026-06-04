"""
STEP 4B — FAISS Semantic Deduplication
========================================
JD explicitly mentions: "Familiarity with MinHash/LSH, FAISS, and Elasticsearch"

MinHash (Step 4) catches LEXICAL duplicates — same words, different order.
FAISS catches SEMANTIC duplicates — same MEANING, different words.

Example of semantic duplicate MinHash MISSES:
- "The cat sat on the mat"
- "A feline rested upon the rug"
→ Different words, same meaning → FAISS catches this, MinHash doesn't

How FAISS dedup works:
1. Encode each document into a dense vector (embedding)
2. Build FAISS index of all vectors
3. For each document, find nearest neighbors
4. If cosine similarity > threshold → semantic duplicate → remove

In production (100TB scale):
- Use GPU-accelerated FAISS (faiss-gpu)
- Distributed across multiple nodes
- Use approximate nearest neighbor (IVF index) for speed
- TF-IDF or sentence-transformers for embeddings

This demo uses TF-IDF vectors + FAISS flat index (exact search).
Production would use sentence-transformers for better semantic matching.
"""

import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sys

sys.path.append(str(Path(__file__).parent.parent))
from configs.config import OUTPUT_DIR

FILTERED_DIR = Path(OUTPUT_DIR) / "filtered"
SEMANTIC_DIR = Path(OUTPUT_DIR) / "semantic_deduped"
SEMANTIC_DIR.mkdir(parents=True, exist_ok=True)

# Semantic similarity threshold
# 0.95 = very conservative (only near-identical meaning)
# 0.85 = moderate (catches more duplicates)
SEMANTIC_THRESHOLD = 0.92

# Max docs to process in one batch (memory constraint)
# Production: process in chunks distributed across nodes
BATCH_SIZE = 10_000


def build_tfidf_vectors(texts: list[str]):
    """
    Build TF-IDF vectors for semantic similarity.

    Production alternative (better quality):
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)

    We use TF-IDF here to avoid heavy model download in demo.
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(
            max_features=50_000,   # Top 50k terms
            sublinear_tf=True,     # Log normalization
            strip_accents="unicode",
            analyzer="word",
            ngram_range=(1, 2),    # Unigrams + bigrams
        )
        # Use first 500 chars per doc for speed
        snippets = [t[:500] for t in texts]
        vectors  = vectorizer.fit_transform(snippets)
        return vectors.toarray().astype(np.float32)
    except ImportError:
        print("  [Warning] sklearn not installed. Using random vectors (demo mode).")
        return np.random.rand(len(texts), 1000).astype(np.float32)


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2 normalize vectors for cosine similarity via dot product."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)  # Avoid division by zero
    return vectors / norms


def faiss_semantic_dedup(texts: list[str], doc_ids: list[int]) -> set[int]:
    """
    Use FAISS to find and remove semantic duplicates.
    Returns set of indices to KEEP (non-duplicates).

    Algorithm:
    1. Build embeddings
    2. Normalize for cosine similarity
    3. Build FAISS flat index
    4. For each doc, search top-k neighbors
    5. Mark lower-indexed duplicate as the canonical version
    """
    try:
        import faiss
    except ImportError:
        print("  [Warning] faiss-cpu not installed.")
        print("  Install: pip install faiss-cpu")
        print("  Returning all documents (skipping FAISS dedup)")
        return set(range(len(texts)))

    print(f"  Building TF-IDF vectors for {len(texts):,} documents...")
    vectors    = build_tfidf_vectors(texts)
    vectors    = normalize_vectors(vectors)
    dim        = vectors.shape[1]

    print(f"  Building FAISS index (dim={dim})...")
    # FlatIP = exact inner product search (= cosine similarity after L2 norm)
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    print(f"  Searching for semantic duplicates (threshold={SEMANTIC_THRESHOLD})...")
    # Search top-5 neighbors for each document
    k          = min(5, len(texts))
    scores, neighbors = index.search(vectors, k)

    # Find duplicates
    to_remove = set()
    for i in range(len(texts)):
        if i in to_remove:
            continue
        for j_idx, score in zip(neighbors[i], scores[i]):
            if j_idx == i:
                continue  # Skip self
            if score >= SEMANTIC_THRESHOLD and j_idx not in to_remove:
                # j is semantically duplicate of i → remove j (keep lower index)
                to_remove.add(j_idx)

    to_keep = set(range(len(texts))) - to_remove
    print(f"  FAISS: {len(texts):,} → {len(to_keep):,} docs "
          f"(removed {len(to_remove):,} semantic duplicates)")
    return to_keep


def semantic_dedup_file(input_path: Path, output_path: Path) -> dict:
    """Run FAISS semantic dedup on one file."""
    docs  = []
    texts = []

    print(f"\n  Reading: {input_path.name}")
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            try:
                doc = json.loads(line)
                text = doc.get("text", "")
                if text:
                    docs.append(doc)
                    texts.append(text)
            except json.JSONDecodeError:
                continue

    if not docs:
        return {"total": 0, "kept": 0}

    # Process in batches for memory efficiency
    all_kept_indices = set()
    for batch_start in range(0, len(docs), BATCH_SIZE):
        batch_end    = min(batch_start + BATCH_SIZE, len(docs))
        batch_texts  = texts[batch_start:batch_end]
        batch_ids    = list(range(batch_start, batch_end))
        kept_local   = faiss_semantic_dedup(batch_texts, batch_ids)
        # Convert local indices back to global indices
        for local_idx in kept_local:
            all_kept_indices.add(batch_start + local_idx)

    # Write kept documents
    with open(output_path, "w", encoding="utf-8") as out_f:
        for idx in sorted(all_kept_indices):
            out_f.write(json.dumps(docs[idx], ensure_ascii=False) + "\n")

    return {"total": len(docs), "kept": len(all_kept_indices)}


def semantic_dedup_all():
    """Main entry point."""
    print("\n" + "=" * 60)
    print("  STEP 4B: FAISS Semantic Deduplication")
    print("=" * 60)
    print("  Method: TF-IDF vectors + FAISS FlatIP index")
    print("  Production: sentence-transformers + faiss-gpu")
    print(f"  Threshold: {SEMANTIC_THRESHOLD} cosine similarity")

    filtered_files = sorted(FILTERED_DIR.glob("*_filtered.jsonl"))
    if not filtered_files:
        print("[ERROR] No filtered files. Run 03_quality_filter.py first!")
        return

    total_in  = 0
    total_out = 0

    for input_path in tqdm(filtered_files, desc="Semantic dedup"):
        out_name    = input_path.name.replace("_filtered", "_semdeduped")
        output_path = SEMANTIC_DIR / out_name

        stats     = semantic_dedup_file(input_path, output_path)
        total_in  += stats["total"]
        total_out += stats["kept"]

    print("\n" + "─" * 50)
    print("  SEMANTIC DEDUP SUMMARY")
    print("─" * 50)
    print(f"  Input documents  : {total_in:,}")
    print(f"  Output documents : {total_out:,}")
    if total_in > 0:
        print(f"  Reduction        : {(1 - total_out/total_in)*100:.1f}%")
    print(f"\n  Saved to: {SEMANTIC_DIR}")
    print("\n  [Note] For production, install faiss-gpu and use")
    print("  sentence-transformers for better semantic matching")


if __name__ == "__main__":
    semantic_dedup_all()
