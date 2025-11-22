import os
import re
import pandas as pd
import numpy as np
import faiss
from flask import Flask, request, jsonify
from flask_cors import CORS
from sentence_transformers import SentenceTransformer

# Try importing Llama, handle missing dependency gracefully for the log
try:
    from llama_cpp import Llama
except ImportError:
    print("Error: llama_cpp not installed. Please install llama-cpp-python.")
    exit(1)

app = Flask(__name__)
CORS(app)

# ---- Configuration ----
MODEL_PATH = "mistral-7b-instruct-v0.1.Q4_K_M.gguf" # Ensure this file is in the Docker context
INDEX_PATH = "a30_vector.index"
CSV_PATH = "a30_vector_texts.csv"

# ---- Global Variables for Models ----
# We load these globally so they persist across requests
print("--- SYSTEM STARTUP ---")

# 1. Load Vector DB
if os.path.exists(INDEX_PATH) and os.path.exists(CSV_PATH):
    print(f"Loading FAISS index from {INDEX_PATH}...")
    index = faiss.read_index(INDEX_PATH)
    
    print(f"Loading text data from {CSV_PATH}...")
    df_texts = pd.read_csv(CSV_PATH)
    texts = df_texts["text"].tolist()
else:
    print("CRITICAL WARNING: Vector index or CSV not found. RAG will fail.")
    index = None
    texts = []

# 2. Load Embedding Model
print("Loading SentenceTransformer (all-MiniLM-L6-v2)...")
model_embed = SentenceTransformer("all-MiniLM-L6-v2")

# 3. Load LLM
# Check if model exists
if not os.path.exists(MODEL_PATH):
    print(f"WARNING: Model file '{MODEL_PATH}' not found. Please place it in the root directory.")
    llm = None
else:
    print(f"Loading LLM from {MODEL_PATH}...")
    # n_ctx=2048 is usually enough for RAG snippets; increase if needed
    llm = Llama(model_path=MODEL_PATH, n_ctx=2048, n_threads=4, verbose=False)

print("--- SYSTEM READY ---")


def get_general_response(query):
    """
    Detects generalized questions and returns a pre-written summary.
    Returns None if the question is specific.
    """
    q = query.lower().strip()
    
    # Keywords that indicate a general inquiry
    general_triggers = [
        "what do you know", "who are you", "what is this", 
        "what can you do", "summarize your knowledge", "help", 
        "capabilities", "overview"
    ]
    
    if any(trigger in q for trigger in general_triggers):
        return (
            "I am an AI Assistant specialized in High-Performance Computing specifications. "
            "I have detailed knowledge about:\n"
            "• **NVIDIA A30 GPUs**: Tensor Core performance, Memory bandwidth (HBM2), and MIG capabilities.\n"
            "• **AMD Radeon Pro W7900**: RDNA 3 Architecture, 48GB GDDR6 memory, and TFLOPS ratings.\n"
            "• **Comparison Logic**: I can help you decide between GPUs for Rendering vs. AI Training.\n\n"
            "Go ahead and ask me specific technical questions like 'What is the memory bandwidth of the A30?'"
        )
    return None


@app.route('/ask', methods=['POST'])
def ask():
    data = request.get_json()
    query = data.get('question', '')
    
    if not query:
        return jsonify({"answer": "Please ask a question."}), 400

    # 1. Check for Generalized Question FIRST
    general_answer = get_general_response(query)
    if general_answer:
        print(f"General Query Detected: {query}")
        return jsonify({"answer": general_answer})

    # 2. If not general, proceed with RAG (Vector Search)
    if not index or not llm:
        return jsonify({"answer": "System not fully initialized (Missing Model or Index)."}), 500

    print(f"Processing specific query: {query}")
    
    # Embed query
    query_vector = model_embed.encode([query])
    query_vector_np = np.array(query_vector, dtype=np.float32)
    
    # Search FAISS
    k = 3
    distances, indices = index.search(query_vector_np, k)
    
    # Retrieve context
    retrieved_snippets = [texts[i] for i in indices[0] if i < len(texts)]
    context_block = "\n- ".join(retrieved_snippets)

    # Construct Prompt
    prompt = f"""[INST] You are a technical hardware expert. Use the context below to answer the user's question.
    
    Context:
    - {context_block}

    Question: {query}

    Answer concisely based only on the context provided. [/INST]
    """

    # Generate Response
    output = llm(
        prompt, 
        max_tokens=300, 
        temperature=0.3, # Lower temperature for factual accuracy
        stop=["[INST]", "Question:"]
    )
    
    answer_text = output["choices"][0]["text"].strip()
    
    return jsonify({"answer": answer_text})

if __name__ == '__main__':
    # Match the port expected by index.html (8000)
    app.run(host='0.0.0.0', port=8000)