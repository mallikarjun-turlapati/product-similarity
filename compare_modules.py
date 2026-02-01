import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from tensorflow.keras.applications import ResNet50, VGG16, EfficientNetB0
from tensorflow.keras.applications.resnet50 import preprocess_input as preprocess_resnet
from tensorflow.keras.applications.vgg16 import preprocess_input as preprocess_vgg
from tensorflow.keras.applications.efficientnet import preprocess_input as preprocess_eff
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from PIL import Image
import pickle
import time

# -------------------------------
# CONFIGURATION
# -------------------------------
dataset_path = r"C:\Desktop\product_similarity_finder\myntradataset\images"
csv_path = r"C:\Desktop\product_similarity_finder\myntradataset\styles.csv"

MAX_IMAGES = 5000        # limit to 5k samples for faster execution
BATCH_SIZE = 32
IMG_SIZE = (224, 224)
os.makedirs("display_images", exist_ok=True)
os.makedirs("saved_features", exist_ok=True)

# -------------------------------
# LOAD LABELS
# -------------------------------
df = pd.read_csv(csv_path, on_bad_lines="skip")
df = df.dropna(subset=["id"])
if not df["id"].astype(str).str.endswith(".jpg").any():
    df["id"] = df["id"].astype(str) + ".jpg"
label_map = dict(zip(df["id"], df["masterCategory"]))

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
# FEATURE EXTRACTION FUNCTION
# -------------------------------
def extract_features(model, preprocess_func, model_name):
    print(f"\n🔹 Extracting features using {model_name}...")
    feature_path = f"saved_features/{model_name.lower()}_features.npy"
    filename_path = f"saved_features/{model_name.lower()}_filenames.pkl"

    # Always re-extract (fresh run)
    if os.path.exists(feature_path):
        os.remove(feature_path)
        if os.path.exists(filename_path):
            os.remove(filename_path)

    image_names = df["id"].values[:MAX_IMAGES]
    features, filenames, batch = [], [], []

    start_time = time.time()
    for i, file in enumerate(tqdm(image_names)):
        img_path = os.path.join(dataset_path, file)
        if not os.path.exists(img_path):
            continue
        try:
            img = Image.open(img_path).convert("RGB")
            arr = image.img_to_array(img.resize(IMG_SIZE))
            batch.append(arr)
            filenames.append(img_path)

            if len(batch) == BATCH_SIZE or i == len(image_names) - 1:
                batch = np.array(batch)
                batch = preprocess_func(batch)
                feats = model.predict(batch, verbose=0)
                features.extend(feats)
                batch = []
        except Exception as e:
            print(f"⚠️ Skipped {file}: {e}")

    total_time = time.time() - start_time
    avg_time = total_time / len(filenames)
    print(f"🕒 {model_name}: Average feature extraction time per image: {avg_time:.4f} sec")

    features = np.array(features)
    features = features / np.linalg.norm(features, axis=1, keepdims=True)
    print(f"✅ {model_name}: Feature shape = {features.shape}")

    np.save(feature_path, features)
    with open(filename_path, "wb") as f:
        pickle.dump(filenames, f)
    print(f"💾 Saved {model_name} features to '{feature_path}'")

    return np.array(features), filenames, avg_time

# -------------------------------
# MODEL DEFINITIONS
# -------------------------------
models_info = {
    "ResNet50": (ResNet50(weights="imagenet", include_top=False, pooling="avg"), preprocess_resnet),
    "VGG16": (VGG16(weights="imagenet", include_top=False, pooling="avg"), preprocess_vgg),
    "EfficientNetB0": (EfficientNetB0(weights="imagenet", include_top=False, pooling="avg"), preprocess_eff)
}

# -------------------------------
# EVALUATION PIPELINE
# -------------------------------
results = {}

for model_name, (base_model, preprocess_func) in models_info.items():
    model = Model(inputs=base_model.input, outputs=base_model.output)
    features, filenames, avg_inference_time = extract_features(model, preprocess_func, model_name)
    labels = [label_map.get(os.path.basename(f), "Unknown") for f in filenames]

    avg_prec, avg_recall, avg_map = [], [], []
    used_samples = 0
    correct_top1, correct_top5 = 0, 0

    print(f"🔍 Evaluating {model_name} ({len(features)} samples)...")
    for i in tqdm(range(len(features))):
        query_feat = features[i]
        query_label = labels[i]
        if query_label == "Unknown":
            continue
        used_samples += 1
        sim = cosine_similarity([query_feat], features)[0]

        # Metrics
        avg_prec.append(precision_at_k(sim, labels, query_label, k=10))
        avg_recall.append(recall_at_k(sim, labels, query_label, k=10))
        avg_map.append(average_precision(sim, labels, query_label, k=10))

        # Top-1 and Top-5 accuracy
        sorted_idx = np.argsort(sim)[::-1]
        top1 = sorted_idx[1]  # skip itself
        top5 = sorted_idx[1:6]
        if labels[top1] == query_label:
            correct_top1 += 1
        if query_label in [labels[j] for j in top5]:
            correct_top5 += 1

    acc_top1 = correct_top1 / used_samples
    acc_top5 = correct_top5 / used_samples

    results[model_name] = {
        "Precision@10": np.mean(avg_prec),
        "Recall@10": np.mean(avg_recall),
        "mAP@10": np.mean(avg_map),
        "Top-1 Accuracy": acc_top1,
        "Top-5 Accuracy": acc_top5,
        "Avg Inference Time (sec/image)": avg_inference_time,
        "Samples": len(features)
    }

# -------------------------------
# RESULTS AND COMPARISON
# -------------------------------
print("\n📊 Model Comparison Summary:")
summary_df = pd.DataFrame(results).T
print(summary_df)

summary_df.to_csv("saved_features/model_comparison_results.csv")
print("\n💾 Results saved to 'saved_features/model_comparison_results.csv'")

# -------------------------------
# VISUALIZATION
# -------------------------------
metrics = ["Precision@10", "Recall@10", "mAP@10", "Top-1 Accuracy", "Top-5 Accuracy"]
x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 6))
for i, (model_name, vals) in enumerate(results.items()):
    ax.bar(x + i * width, [vals[m] for m in metrics], width, label=model_name)

ax.set_xlabel("Metrics")
ax.set_ylabel("Scores")
ax.set_title("ResNet50 vs VGG16 vs EfficientNetB0 - Image Similarity Evaluation (5k Samples)")
ax.set_xticks(x + width)
ax.set_xticklabels(metrics)
ax.legend()
plt.tight_layout()
plt.show()

# -------------------------------
# SPEED COMPARISON BAR
# -------------------------------
plt.figure(figsize=(8, 5))
plt.bar(results.keys(), [results[m]["Avg Inference Time (sec/image)"] for m in results], color=['#2ecc71','#3498db','#e67e22'])
plt.ylabel("Seconds per Image (lower is faster)")
plt.title("Average Inference Speed per Image")
plt.tight_layout()
plt.show()
