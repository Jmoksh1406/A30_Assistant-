

# A30 GPU AI Assistant

A Retrieval-Augmented Generation (RAG) application designed to answer technical questions about the **NVIDIA A30 GPU** (and related hardware).

This project uses **Flask** for the API, **FAISS** for vector storage, **SentenceTransformers** for embeddings, and **Llama.cpp** to run a local LLM (Mistral 7B) for generating natural language responses.

## 🚀 Features

  * **RAG Architecture:** Searches a local vector database for relevant specs before answering.
  * **Local LLM:** Runs entirely offline using `llama-cpp-python` (CPU optimized).
  * **Vector Database:** Uses FAISS for efficient similarity search.
  * **Interactive UI:** Includes a simple `index.html` frontend for chatting.
  * **Containerized:** Fully dockerized with `docker-compose`.

## 🛠️ Tech Stack

  * **Language:** Python 3.9+
  * **Web Framework:** Flask
  * **LLM Runtime:** Llama.cpp (GGUF format)
  * **Vector DB:** FAISS (Facebook AI Similarity Search)
  * **Embeddings:** `all-MiniLM-L6-v2`
  * **Frontend:** HTML/JavaScript

-----

## 📋 Prerequisites

Before running the application, ensure you have the following files in the root directory.

### 1\. Download the Model

**Crucial Step:** The application requires a GGUF model file to function. It is not included in the source code due to size.

1.  Download **`mistral-7b-instruct-v0.1.Q4_K_M.gguf`** from Hugging Face.
      * Link: [TheBloke/Mistral-7B-Instruct-v0.1-GGUF](https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.1-GGUF)
2.  Place the file in the root directory of this project.
3.  Rename it to `mistral-7b-instruct-v0.1.Q4_K_M.gguf` if it isn't named that already (or update `MODEL_PATH` in `A30_AI.py`).

### 2\. Prepare the Data

If `a30_vector.index` and `a30_vector_texts.csv` are not present, generate them using the included scripts:

```bash
# 1. Generate the raw data CSV
python make_csv.py

# 2. Vectorize the data and create the FAISS index
python build_index.py
```

-----

## 🐳 Running with Docker (Recommended)

The easiest way to run the application is using Docker Compose.

1.  **Build and Run:**

    ```bash
    docker-compose up --build
    ```

2.  **Access the App:**
    Open your browser and navigate to:
    `http://localhost:8000`

    *The API is available at `http://localhost:8000/ask`*

-----

## 🐍 Running Locally (Python)

If you prefer to run it without Docker:

1.  **Install Dependencies:**
    *Note: On Windows, you may need Visual Studio C++ Build Tools installed for `llama-cpp-python`.*

    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Server:**

    ```bash
    python A30_AI.py
    ```

3.  **Access:**
    Open `index.html` in your browser.

-----

## 📂 Project Structure

| File | Description |
| :--- | :--- |
| `A30_AI.py` | **Main Application Entry Point.** Initializes Flask, loads the LLM, and handles `/ask` requests. |
| `Dockerfile` | Configuration for building the Docker image. |
| `docker-compose.yml` | Orchestrates the build and port mapping (Port 8000). |
| `make_csv.py` | script to create dummy data/specs for the A30 GPU. |
| `build_index.py` | Reads the CSV, creates embeddings, and saves the FAISS index. |
| `index.html` | Simple chat interface to interact with the API. |
| `requirements.txt` | Python dependencies. |

## 🧩 Troubleshooting

**Error: `llama_cpp not installed`**
Ensure you have installed the C++ compilers required for your OS, then try:
`pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir`

**Error: `libGL.so.1: cannot open shared object file` (Docker)**
The Dockerfile includes `opencv-python-headless` to fix this. If you see this locally, install `opencv-python-headless` instead of `opencv-python`.

**Response is "System not fully initialized"**
This means either the `.gguf` model file or the `.index` vector file is missing. Check the **Prerequisites** section.


--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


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
