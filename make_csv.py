import pandas as pd

data = {
    "text": [
        "The NVIDIA A30 Tensor Core GPU is a versatile compute accelerator designed for AI inference and mainstream enterprise workloads.",
        "NVIDIA A30 features 24GB of HBM2 memory with a bandwidth of 933 GB/s.",
        "The AMD Radeon Pro W7900 is a professional workstation graphics card built on the RDNA 3 architecture.",
        "AMD Radeon Pro W7900 features 48GB of GDDR6 memory and is designed for heavy 3D rendering and CAD workloads.",
        "For AI workloads, the NVIDIA A30 supports Multi-Instance GPU (MIG) technology, allowing it to be partitioned into smaller instances.",
        "Comparison: The A30 is optimized for data center AI inference, while the W7900 is optimized for workstation visualization and heavy rendering."
    ]
}

df = pd.DataFrame(data)
df.to_csv("a30_vector_texts.csv", index=False)
print("Success! Created 'a30_vector_texts.csv' with sample data.")