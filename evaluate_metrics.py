import os
import numpy as np
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# -------------------------------
# LOAD DATA
# -------------------------------
features = np.load("features.npy")
filenames = pickle.load(open("filenames.pkl", "rb"))
csv_path = r"C:\Desktop\product_similarity_finder\myntradataset\styles.csv"

df = pd.read_csv(csv_path, on_bad_lines="skip")
df["id"] = df["id"].astype(str) + ".jpg"

# Pick a label column (change to 'articleType' if you prefer)
label_map = dict(zip(df["id"], df["masterCategory"]))

labels = [label_map.get(os.path.basename(f), "Unknown") for f in filenames]

# -------------------------------
# METRIC FUNCTIONS
# -------------------------------
def precision_at_k(sim, labels, query_label, k=10):
    top_k = np.argsort(sim)[::-1][:k]
    retrieved = [labels[i] for i in top_k]
    return sum(1 for l in retrieved if l == query_label) / k

def recall_at_k(sim, labels, query_label, k=10):
    total_relevant = labels.count(query_label)
    if total_relevant == 0:
        return 0
    top_k = np.argsort(sim)[::-1][:k]
    retrieved = [labels[i] for i in top_k]
    correct = sum(1 for l in retrieved if l == query_label)
    return correct / total_relevant

def average_precision(sim, labels, query_label, k=10):
    top_k = np.argsort(sim)[::-1][:k]
    precisions, correct = [], 0
    for idx, i in enumerate(top_k, start=1):
        if labels[i] == query_label:
            correct += 1
            precisions.append(correct / idx)
    return np.mean(precisions) if precisions else 0

# -------------------------------
# EVALUATE METRICS
# -------------------------------
avg_prec, avg_recall, avg_map = [], [], []
print(f"Evaluating {len(features)} images...")

for i in tqdm(range(len(features))):
    query_feat = features[i]
    query_label = labels[i]
    if query_label == "Unknown":
        continue

    sim = cosine_similarity([query_feat], features)[0]
    avg_prec.append(precision_at_k(sim, labels, query_label, k=10))
    avg_recall.append(recall_at_k(sim, labels, query_label, k=10))
    avg_map.append(average_precision(sim, labels, query_label, k=10))

print("\n✅ Evaluation Complete")
print(f"📊 Precision@10: {np.mean(avg_prec):.3f}")
print(f"📊 Recall@10:    {np.mean(avg_recall):.3f}")
print(f"📊 mAP@10:       {np.mean(avg_map):.3f}")

