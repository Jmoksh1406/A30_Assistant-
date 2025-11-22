import pandas as pd
import chromadb
import ollama
import sys

# 1. Setup ChromaDB
print("Initializing ChromaDB...")
client = chromadb.PersistentClient(path="./chroma_db")
# Delete old collection to start fresh if needed, or just get it
try:
    client.delete_collection(name="a30_data")
except:
    pass
collection = client.get_or_create_collection(name="a30_data")

# 2. Load Data
print("Loading CSV...")
try:
    df = pd.read_csv('a30_vector_texts.csv')
except FileNotFoundError:
    print("Error: 'a30_vector_texts.csv' not found. Please make sure the file is in this folder.")
    sys.exit()

# --- FIX FOR KEYERROR ---
# Check if 'text' column exists, if not, use the first column available
if 'text' in df.columns:
    col_name = 'text'
else:
    col_name = df.columns[0]  # default to the first column
    print(f"Note: Column 'text' not found. Using column '{col_name}' instead.")

# Ensure data is string format
documents = df[col_name].astype(str).tolist()
ids = [str(i) for i in range(len(documents))]

# 3. Vectorize and Store
print(f"Vectorizing {len(documents)} rows from column '{col_name}'...")

for i, doc in enumerate(documents):
    try:
        response = ollama.embeddings(model="nomic-embed-text", prompt=doc)
        embedding = response["embedding"]
        
        collection.add(
            ids=[ids[i]],
            embeddings=[embedding],
            documents=[doc]
        )
        if i % 5 == 0:
            print(f"Processed {i}/{len(documents)}...")
            
    except Exception as e:
        print(f"Error processing row {i}: {e}")

print("Success! Data saved to ChromaDB.")