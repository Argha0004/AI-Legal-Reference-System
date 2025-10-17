# app.py
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import chainlit as cl
from src.indexing.rag_pipeline import generate_answer



@cl.on_message
async def main(message: cl.Message):
    query = message.content
    await cl.Message(content="🔎 Searching legal references...").send()

    answer, retrieved = generate_answer(query)

    # Build source string
    sources = "\n".join([
        f"- **{r['doc_id']} / Chunk {r['chunk_id']}**: {r['snippet']}"
        for r in retrieved
    ])

    await cl.Message(
        content=f"**Answer:**\n{answer}\n\n**Sources:**\n{sources}"
    ).send()
