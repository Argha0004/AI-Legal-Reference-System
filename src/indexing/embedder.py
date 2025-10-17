# embedder.py
from sentence_transformers import SentenceTransformer

# Load local embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embedding(text: str):
    """
    Generate a 384-dimensional embedding locally (no OpenAI required)
    """
    return model.encode(text).tolist()

# Example usage
if __name__ == "__main__":
    sample_text = "fundamental rights of prisoners"
    emb = get_embedding(sample_text)
    print(f"Embedding length: {len(emb)}")
