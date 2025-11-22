GPU AI Assistant Docker Setup

This setup containerizes your Flask RAG application using llama-cpp-python, FAISS, and SentenceTransformers.

Prerequisites

Docker Desktop installed and running.

Model File: You must have the .gguf model file in this directory.

Expected filename: mistral-7b-instruct-v0.1.Q4_K_M.gguf

If your file is named differently, rename it or update A30_AI.py.

Files Checklist

Ensure this folder contains:

A30_AI.py (The updated server code)

Dockerfile

docker-compose.yml

requirements.txt

a30_vector.index (Your existing vector DB)

a30_vector_texts.csv (Your existing data)

mistral-7b-instruct-v0.1.Q4_K_M.gguf (Your model)

How to Run

Option 1: Using Docker Compose (Recommended)

Open a terminal in this folder.

Run:

docker-compose up --build


Wait for the model to load (watch the terminal logs).

Open index.html in your browser (or go to http://localhost:8000/ask via Postman).

Option 2: Standard Docker Build

Build the image:

docker build -t gpu-assistant .


Run the container:

docker run -p 8000:8000 -v $(pwd):/app gpu-assistant


Features Added

Generalized Question Handling: If you ask "What do you know?" or "Who are you?", the API now returns a pre-written summary without querying the vector database (preventing confusion).

Port Alignment: Server now runs on port 8000 to match your index.html fetch request.