import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# ---- Load the specs CSV ----
df = pd.read_csv("a30_gpu_specs.csv")

# Combine key-value pairs into a single text string
combined_texts = [f"{col}: {df[col][0]}" for col in df.columns]
corpus = ["NVIDIA A30 GPU Specification Summary"] + combined_texts

# ---- Generate embeddings ----
model = SentenceTransformer("all-MiniLM-L6-v2")  # small & fast
embeddings = model.encode(corpus, convert_to_numpy=True)

# ---- Create FAISS index (vector DB) ----
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save FAISS index and metadata
faiss.write_index(index, "a30_vector.index")
pd.DataFrame({"text": corpus}).to_csv("a30_vector_texts.csv", index=False)

print("✅ Vector database created (a30_vector.index + a30_vector_texts.csv)")
print(f"Stored {len(corpus)} entries, each {dimension}-dimensional embedding.")
