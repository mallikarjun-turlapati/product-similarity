import matplotlib.pyplot as plt
import numpy as np

# Data
models = ["ResNet50", "VGG16", "EfficientNetB0"]
precision = [0.97648, 0.97110, 0.98210]
recall = [0.008015, 0.008041, 0.008122]
mAP = [0.993987, 0.991729, 0.995322]
accuracy = [0.9876, 0.9826, 0.9898]  # Using Top-1 Accuracy

# Metrics
metrics = ["Precision@10", "Recall@10", "mAP@10", "Top-1 Accuracy"]
values = np.array([precision, recall, mAP, accuracy])

# Plot setup
x = np.arange(len(metrics))  # Metric positions
width = 0.25  # Bar width

fig, ax = plt.subplots(figsize=(10, 6))

# Create bars for each model
for i, model in enumerate(models):
    bars = ax.bar(x + i * width, values[:, i], width, label=model)
    # Add horizontal value labels on top of each bar
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.001, f"{height:.4f}",
                ha='center', va='bottom', fontsize=9)

# Labels & styling
ax.set_xlabel("Metrics", fontsize=12)
ax.set_ylabel("Values", fontsize=12)
ax.set_title("Model Comparison: Precision, Recall, mAP, and Accuracy", fontsize=14, fontweight='bold')
ax.set_xticks(x + width)
ax.set_xticklabels(metrics)
ax.legend(title="Models")
ax.grid(axis='y', linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()
