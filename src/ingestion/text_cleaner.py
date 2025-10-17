# text_cleaner.py
# src/ingestion/text_cleaner.py
import os
import re

def clean_text(text: str) -> str:
    # Remove headers/footers like "Page X of Y"
    text = re.sub(r"Page \d+ of \d+", "", text)
    # Fix broken hyphenation across lines
    text = re.sub(r"-\n", "", text)
    # Replace newlines inside paragraphs with space
    text = re.sub(r"\n+", "\n", text)
    return text.strip()

def clean_all(input_dir="data/processed", output_dir="data/processed/cleaned"):
    os.makedirs(output_dir, exist_ok=True)
    for filename in os.listdir(input_dir):
        if filename.endswith(".txt"):
            with open(os.path.join(input_dir, filename), "r", encoding="utf-8") as f:
                raw_text = f.read()
            cleaned = clean_text(raw_text)
            with open(os.path.join(output_dir, filename), "w", encoding="utf-8") as f:
                f.write(cleaned)
            print(f"✨ Cleaned {filename}")

if __name__ == "__main__":
    clean_all()
