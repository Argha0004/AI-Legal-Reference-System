# vector_store.py
import os
import re
import json
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec

# -------------------------
# Legal keyword patterns for importance scoring
# -------------------------
LEGAL_KEYWORDS = [
    r"\bIPC\b", r"\bCrPC\b", r"\bAct\b",
    r"\bSection\s\d+\b", r"\bFundamental Rights\b",
    r"\bJudgement\b", r"\bAppeal\b"
]

# Weight for boosting importance score
ALPHA = 0.2


# -------------------------
# Load environment variables
# -------------------------
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = os.getenv("PINECONE_ENVIRONMENT", "us-east-1-aws")
INDEX_NAME = os.getenv("PINECONE_INDEX", "legal-index-1")

if not PINECONE_API_KEY:
    raise ValueError("❌ PINECONE_API_KEY not found in environment variables")

# -------------------------
# Initialize Pinecone client
# -------------------------
pc = Pinecone(api_key=PINECONE_API_KEY)

if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(INDEX_NAME)

# -------------------------
# Load embedding model
# -------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embedding(text: str):
    return model.encode(text).tolist()

# -------------------------
# Helper to sanitize vector IDs
# -------------------------
def sanitize_id(text: str) -> str:
    text = text.encode("ascii", errors="ignore").decode()
    text = re.sub(r"\W+", "_", text)
    return text

# -------------------------
# Paths
# -------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV_PATH = os.path.join(BASE_DIR, "data", "chunks.csv")
MANIFEST_PATH = os.path.join(BASE_DIR, "data", "uploaded_ids.json")

# -------------------------
# Load manifest
# -------------------------
def load_manifest():
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()

def save_manifest(ids):
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(list(ids), f, ensure_ascii=True, indent=2)

# -------------------------
# Upload function with manifest
# -------------------------
def upload_chunks(csv_path=CSV_PATH, batch_size=50, namespace="legal_docs"):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"❌ chunks.csv not found at {csv_path}")
    
    df = pd.read_csv(csv_path)
    print(f"📂 Loaded {len(df)} chunks")

    uploaded_ids = load_manifest()
    print(f"ℹ️ Already uploaded vector IDs: {len(uploaded_ids)}")

    new_chunks = []
    for _, row in df.iterrows():
        vector_id = sanitize_id(f"{row.doc_id}_{row.chunk_id}")
        if vector_id not in uploaded_ids:
            emb = get_embedding(row.chunk_text)
            new_chunks.append({
                "id": vector_id,
                "values": emb,
                "metadata": {
                    "doc_id": row.doc_id,
                    "chunk_id": row.chunk_id,
                    "chunk_text": row.chunk_text
                }
            })
            uploaded_ids.add(vector_id)

    print(f"ℹ️ {len(new_chunks)} new chunks to upload")

    # Upload in batches
    for i in range(0, len(new_chunks), batch_size):
        batch = new_chunks[i:i+batch_size]
        index.upsert(vectors=batch, namespace=namespace)
        print(f"✅ Uploaded batch {i} → {i + len(batch)}")

    # Save updated manifest
    save_manifest(uploaded_ids)
    print(f"💾 Updated manifest saved with {len(uploaded_ids)} vector IDs")

# -------------------------
# Query function with highlighted snippets
# -------------------------
def query_chunks(query_text: str, top_k=5, namespace="legal_docs", snippet_chars=200):
    emb = get_embedding(query_text)
    results = index.query(vector=emb, top_k=top_k*3, namespace=namespace, include_metadata=True)  # fetch extra

    query_terms = set(re.findall(r"\w+", query_text.lower()))
    highlighted_results = []

    for m in results.get("matches", []):
        text = m["metadata"]["chunk_text"]
        text_lower = text.lower()

        # Highlight query terms
        for term in query_terms:
            text = re.sub(f"(?i)({re.escape(term)})", r"**\1**", text)

        # Extract snippet
        snippet_start = min([text_lower.find(term) for term in query_terms if term in text_lower] + [0])
        snippet = text[max(0, snippet_start-50):snippet_start+snippet_chars]

        # Importance scoring
        keyword_count = sum(len(re.findall(pat, text)) for pat in LEGAL_KEYWORDS)
        importance_score = m["score"] * (1 + ALPHA * keyword_count)

        highlighted_results.append({
            "id": m["id"],
            "score": m["score"],
            "importance_score": importance_score,
            "doc_id": m["metadata"]["doc_id"],
            "chunk_id": m["metadata"]["chunk_id"],
            "text": text,
            "snippet": snippet
        })

    # Sort by importance_score descending
    highlighted_results.sort(key=lambda x: x["importance_score"], reverse=True)

    return highlighted_results[:top_k]



# -------------------------
# Main execution
# -------------------------
if __name__ == "__main__":
    print("🚀 Uploading chunks to Pinecone (incremental with manifest)...")
    upload_chunks()

    query = "fundamental rights of prisoners"
    print(f"\n🔎 Querying: {query}")
    results = query_chunks(query)
    for r in results:
        print(f"Score: {r['score']:.4f} | Doc ID: {r['doc_id']} | Chunk ID: {r['chunk_id']}\n{r['text']}\n{'-'*50}")
