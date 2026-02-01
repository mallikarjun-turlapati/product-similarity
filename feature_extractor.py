import os
import numpy as np
import pandas as pd
import pickle
from tqdm import tqdm
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model
from PIL import Image

# -------------------------------
# CONFIGURATION
# -------------------------------
dataset_path = r"C:\Desktop\product_similarity_finder\myntradataset\images"
csv_path = r"C:\Desktop\product_similarity_finder\myntradataset\styles.csv"

# Limit for faster testing (can increase later)
MAX_IMAGES = 5000
BATCH_SIZE = 16

# Folder to store original-resolution copies (for display)
os.makedirs("display_images", exist_ok=True)

# -------------------------------
# LOAD MODEL
# -------------------------------
base_model = ResNet50(weights="imagenet", include_top=False, pooling="avg")
model = Model(inputs=base_model.input, outputs=base_model.output)

# -------------------------------
# LOAD IMAGE IDS FROM CSV
# -------------------------------
df = pd.read_csv(csv_path, on_bad_lines="skip")
df = df.dropna(subset=["id"])
image_names = [f"{int(x)}.jpg" for x in df["id"].values[:MAX_IMAGES]]

print(f"⚙️ Processing {len(image_names)} images...")

# -------------------------------
# EXTRACT FEATURES
# -------------------------------
features = []
filenames = []
batch = []

for i, file in enumerate(tqdm(image_names)):
    img_path = os.path.join(dataset_path, file)
    if not os.path.exists(img_path):
        continue

    try:
        # Load full-resolution image (keep for HD display)
        original_image = Image.open(img_path).convert("RGB")
        # Save a copy in display_images (optional, for easy web access)
        original_image.save(os.path.join("display_images", file))

        # Create resized version for ResNet input
        resized_img = original_image.resize((224, 224))
        arr = image.img_to_array(resized_img)
        batch.append(arr)
        filenames.append(img_path)

        # Process in batches
        if len(batch) == BATCH_SIZE or i == len(image_names) - 1:
            batch = np.array(batch)
            batch = preprocess_input(batch)
            batch_features = model.predict(batch, verbose=0)
            features.extend(batch_features)
            batch = []

    except Exception as e:
        print(f"⚠️ Skipped {file}: {e}")

features = np.array(features)
features = features / np.linalg.norm(features, axis=1, keepdims=True)  # Normalize

print(f"✅ Extracted features shape: {features.shape}")

# -------------------------------
# SAVE OUTPUTS
# -------------------------------
np.save("features.npy", features)
with open("filenames.pkl", "wb") as f:
    pickle.dump(filenames, f)

print("✅ Saved 'features.npy' and 'filenames.pkl' successfully (ResNet50)")
