# chunk_generator.py
import os
import glob
import pandas as pd
from PyPDF2 import PdfReader

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
CHUNK_SIZE = 500  # characters

def load_pdf_text(file_path):
    text = ""
    reader = PdfReader(file_path)
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def chunk_text(text, chunk_size=CHUNK_SIZE):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def generate_chunks_csv(output_path=os.path.join(DATA_DIR, "chunks.csv")):
    files = glob.glob(os.path.join(DATA_DIR, "*.pdf")) + glob.glob(os.path.join(DATA_DIR, "*.txt"))
    all_chunks = []
    for doc_id, file_path in enumerate(files, start=1):
        if file_path.lower().endswith(".pdf"):
            text = load_pdf_text(file_path)
        else:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        chunks = chunk_text(text)
        for chunk_id, chunk in enumerate(chunks, start=1):
            all_chunks.append({
                "doc_id": f"doc{doc_id}",
                "chunk_id": chunk_id,
                "chunk_text": chunk
            })
    df = pd.DataFrame(all_chunks)
    df.to_csv(output_path, index=False)
    print(f"✅ Generated chunks.csv with {len(df)} chunks")
