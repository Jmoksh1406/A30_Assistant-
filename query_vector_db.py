import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np

# ---- Load FAISS index and texts ----
index = faiss.read_index("a30_vector.index")
texts = pd.read_csv("a30_vector_texts.csv")["text"].tolist()
model = SentenceTransformer("all-MiniLM-L6-v2")

# ---- Intro ----
gpu_info = """
⚙️  NVIDIA A30 GPU Overview
----------------------------------------
• Architecture: Ampere
• Memory: 24 GB HBM2
• Memory Bandwidth: 933 GB/s
• Form Factor: PCIe Gen4
• Power: 165 W TDP
• Supports Multi-Instance GPU (MIG) – up to 7 partitions
• Ideal for: AI inference, HPC, virtualized workloads
• Key advantage: Excellent balance between performance, efficiency, and density
----------------------------------------
"""

print(gpu_info)
print("🔍 Welcome to the NVIDIA A30 GPU Vector Assistant!")
print("Ask me about specs, performance, MIG profiles, or virtualization.\n")
print("💡 Example queries:")
print(" • What is the peak FP32 performance of the A30?")
print(" • How much GPU memory does it have?")
print(" • Describe the MIG configuration.")
print(" • What is the thermal design power?")
print(" • What software supports virtualization?\n")

# ---- Interactive query loop ----
while True:
    query = input("Enter your query (or type 'exit' to quit): ").strip()
    if query.lower() in ["exit", "quit", "q"]:
        print("👋 Exiting A30 Assistant. Goodbye!")
        break

    # ---- Encode and search ----
    query_vector = model.encode([query])
    D, I = index.search(np.array(query_vector, dtype=np.float32), k=3)

    print(f"\n🔎 Query: {query}")
    print("-" * 60)

    # ---- Display Top Matches ----
    for rank, idx in enumerate(I[0]):
        print(f"{rank+1}. {texts[idx]} (Relevance: {1 - D[0][rank]:.4f})")

    # ---- Give contextual tip based on query ----
    query_lower = query.lower()

    if "mig" in query_lower:
        print("\n🧩 Tip: The A30 supports up to 7 MIG instances – "
              "use MIG to split the GPU into smaller, isolated compute units "
              "for multi-tenant AI inference.")
    elif "inference" in query_lower:
        print("\n🚀 The A30 delivers high inference throughput and "
              "supports mixed precision (FP16/INT8) tensor operations for "
              "optimal performance per watt.")
    elif "power" in query_lower or "thermal" in query_lower:
        print("\n⚡ The A30 operates at 165 W TDP, designed for "
              "efficient deployment in dense server environments.")
    elif "memory" in query_lower:
        print("\n💾 The GPU features 24 GB of high-bandwidth HBM2 memory "
              "with 933 GB/s throughput.")
    elif "virtual" in query_lower or "vgpu" in query_lower:
        print("\n🌐 NVIDIA Virtual GPU (vGPU) software enables "
              "A30 GPUs to share compute resources across multiple "
              "virtual machines for CAD, AI, and HPC workloads.")
    elif "a100" in query_lower:
        print("\n🧠 Compared to the A100, the A30 is more power-efficient "
              "and cost-effective for inference and virtualization workloads.")

    print("-" * 60 + "\n")
