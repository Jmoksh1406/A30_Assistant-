import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# 1. Load your CSV
csv_file = "a30_vector_texts.csv" 
try:
    df = pd.read_csv(csv_file)
    # Ensure we have a 'text' column
    if 'text' not in df.columns:
        # Fallback: use the first column if 'text' is missing
        df['text'] = df.iloc[:, 0].astype(str)
    texts = df['text'].tolist()
    print(f"Loaded {len(texts)} rows from {csv_file}")
except FileNotFoundError:
    print(f"ERROR: Could not find {csv_file}. Please create a CSV with your data first.")
    exit()

# 2. Load Embedding Model (Must match A30_AI.py)
print("Loading Model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# 3. Create Embeddings
print("Encoding text...")
embeddings = model.encode(texts)
embeddings_np = np.array(embeddings, dtype=np.float32)

# 4. Create FAISS Index
print("Building FAISS index...")
dimension = embeddings_np.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings_np)

# 5. Save to disk
faiss.write_index(index, "a30_vector.index")
print("Success! Created 'a30_vector.index'.")