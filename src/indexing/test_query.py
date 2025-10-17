# test_query.py
from vector_store import query_chunks  # Ensure this is correct relative import


if __name__ == "__main__":
    query = "What sections of IPC apply to theft?"
    top_k = 5  # number of top results to fetch

    # Run the query
    results = query_chunks(query, top_k=top_k)

    print(f"\n🔎 Top {top_k} results for query: '{query}'\n")
    
    # Safely iterate through results
    for r in results:
        # Handle dict results
        if isinstance(r, dict):
            score = r.get("score", 0)
            doc_id = r.get("doc_id", "")
            chunk_text = r.get("chunk_text", "")
        else:
            # If tuple/list with 3 elements: (score, doc_id, chunk_text)
            score, doc_id, chunk_text = r

        print(f"Score: {score:.4f} | Doc ID: {doc_id}")
        print(chunk_text[:500])  # preview first 500 chars
        print("-" * 80)
