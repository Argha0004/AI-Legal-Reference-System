import os
from dotenv import load_dotenv
from openai import OpenAI
from src.indexing.vector_store import query_chunks

# Load environment variables
load_dotenv()

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def generate_answer(query, top_k=5):
    print(f"🔍 Received query: {query}")

    # Step 1: Retrieve chunks
    results = query_chunks(query, top_k=top_k)
    print(f"✅ Retrieved {len(results)} chunks")

    # Combine context from retrieved snippets
    context = "\n\n".join([r["snippet"] for r in results])

    # Step 2: Create the prompt
    prompt = f"""
You are a legal assistant. Use the following texts to answer the query.

Query: {query}

Context:
{context}

Answer clearly, in simple language.
"""

    try:    
        response = client.chat.completions.create(
        model="gpt-3.5-turbo",  # ✅ safer model, available to all API keys
        messages=[
            {"role": "system", "content": "You are a legal assistant."},
            {"role": "user", "content": prompt}
        ]
    )
        print("✅ OpenAI API call successful")

        # Extract answer
        answer = response.choices[0].message.content
        return answer, results

    except Exception as e:
        print("❌ OpenAI API error:", e)
        return f"Error: {e}", []
