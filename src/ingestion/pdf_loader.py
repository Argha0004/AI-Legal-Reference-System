import os
import fitz  # PyMuPDF
import glob
import csv
from langchain_text_splitters import RecursiveCharacterTextSplitter

def extract_and_chunk(
    input_dir=r"C:\AI Legal Reference System\AI-Legal-Assistant\data\raw",
    processed_dir=r"C:\AI Legal Reference System\AI-Legal-Assistant\data\processed",
    chunks_dir=r"C:\AI Legal Reference System\AI-Legal-Assistant\data\chunks",
    metadata_file=r"C:\AI Legal Reference System\AI-Legal-Assistant\metadata.csv",
    chunks_file=r"C:\AI Legal Reference System\AI-Legal-Assistant\chunks.csv"
):
    pdf_files = glob.glob(os.path.join(input_dir, "**", "*.pdf"), recursive=True)

    print(f"🔍 Found {len(pdf_files)} PDF(s)")

    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(chunks_dir, exist_ok=True)

    # Setup metadata.csv
    with open(metadata_file, mode="w", newline="", encoding="utf-8") as meta_csv, \
         open(chunks_file, mode="w", newline="", encoding="utf-8") as chunk_csv:

        meta_fields = ["doc_id", "title", "pages", "doc_type", "source_file", "chunk_count"]
        chunk_fields = ["doc_id", "chunk_id", "chunk_text"]

        meta_writer = csv.DictWriter(meta_csv, fieldnames=meta_fields)
        chunk_writer = csv.DictWriter(chunk_csv, fieldnames=chunk_fields)

        meta_writer.writeheader()
        chunk_writer.writeheader()

        for pdf_path in pdf_files:
            filename = os.path.basename(pdf_path)
            print(f"📄 Processing {filename} ...")

            # --- Extract text ---
            doc = fitz.open(pdf_path)
            text = "".join([page.get_text() for page in doc])

            # Save extracted text
            txt_file = os.path.join(processed_dir, filename.replace(".pdf", ".txt"))
            with open(txt_file, "w", encoding="utf-8") as f:
                f.write(text)


            # --- Chunking ---
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,
                chunk_overlap=100,
                separators=["\n\n", "\n", ".", " ", ""]
            )
            chunks = splitter.split_text(text)

            # Save each chunk as JSON (optional backup)
            import json
            chunk_file = os.path.join(chunks_dir, filename.replace(".pdf", ".json"))
            with open(chunk_file, "w", encoding="utf-8") as f:
                json.dump(chunks, f, indent=2)

            # --- Metadata row ---
            doc_type = "statute" if "statutes" in pdf_path.lower() else "judgment"
            meta_writer.writerow({
                "doc_id": filename.replace(".pdf", ""),
                "title": filename.replace(".pdf", ""),
                "pages": len(doc),
                "doc_type": doc_type,
                "source_file": pdf_path,
                "chunk_count": len(chunks)
            })

            # --- Chunk rows ---
            for i, chunk in enumerate(chunks):
                chunk_writer.writerow({
                    "doc_id": filename.replace(".pdf", ""),
                    "chunk_id": f"{filename.replace('.pdf','')}_chunk_{i+1}",
                    "chunk_text": chunk
                })

    print(f"✅ Done. Metadata saved to {metadata_file}, chunks saved to {chunks_file}")

if __name__ == "__main__":
    extract_and_chunk()
