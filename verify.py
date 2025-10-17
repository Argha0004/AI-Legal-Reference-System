# verify.py
import os
from dotenv import load_dotenv
import openai

load_dotenv()
key = os.getenv("OPENAI_API_KEY")
print("Loaded key present:", bool(key))
print("Key length:", len(key) if key else "None")

openai.api_key = key
try:
    resp = openai.Model.list()
    print("✅ API key works. Example models:", [m.id for m in resp.data][:10])
except Exception as e:
    print("❌ API call failed:", type(e).__name__, str(e))
