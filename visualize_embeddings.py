import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import umap.umap_ as umap
from LLMmap.inference import load_LLMmap

# --- Config ---
dataset_path = "./data/datasets/my_custom_dataset.jsonl"
model_path = "./data/pretrained_models/my_run/"   # change if needed

# --- Load trained LLMmap model ---
conf, llmmap = load_LLMmap(model_path)

# --- Load responses from dataset ---
answers = []
labels = []

possible_fields = ["response", "output", "text", "answer", "traces"]

with open(dataset_path, "r", encoding="utf-8") as f:
    for line in f:
        entry = json.loads(line)
        # find the first matching field
        resp = None
        for field in possible_fields:
            if field in entry:
                resp = entry[field]
                break
        if resp is not None and "llm_name" in entry:
            answers.append(resp)
            labels.append(entry["llm_name"])

if len(answers) == 0:
    raise ValueError(
        f"No usable responses found. Checked fields: {possible_fields}. "
        "Open your dataset JSONL and confirm which field holds the model outputs."
    )

# --- Compute embeddings with LLMmap ---
embeddings = llmmap(answers).cpu().numpy()

# --- Dimensionality reduction (UMAP) ---
reducer = umap.UMAP(n_components=2, random_state=42)
emb_2d = reducer.fit_transform(embeddings)

# --- Plot ---
plt.figure(figsize=(10, 8))
unique_labels = list(set(labels))
colors = {lab: i for i, lab in enumerate(unique_labels)}

for i, lab in enumerate(labels):
    plt.scatter(
        emb_2d[i, 0], emb_2d[i, 1],
        c=f"C{colors[lab]}",
        label=lab if lab not in plt.gca().get_legend_handles_labels()[1] else ""
    )

plt.title("LLMmap Embedding Visualization (UMAP)")
plt.legend()
plt.show()
