"""
Generate Confusion Matrix for Tempo Classification

This script creates a visualization of the tempo model's performance on the test set.
It shows which classes are being confused with each other and calculates per-class accuracy.

The confusion matrix helps us understand:
- Which tempo categories are hardest to classify
- Whether errors occur between similar categories (e.g., slow vs. normal)
- Overall model performance across all five tempo levels
"""

import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Import the feature extraction function from training script
# This is needed because the model was trained with this custom function
try:
    from train_tempo import extract_simple_temporal_features
    print(" Successfully imported feature extraction function from train_tempo.py")
except ImportError as e:
    print(f"Warning: Could not import custom functions: {e}")
    print("The model may fail to load if it uses custom feature extraction.")
    print("Make sure train_tempo.py is in the same directory.\n")

print("="*60)
print("GENERATING TEMPO CONFUSION MATRIX")
print("="*60)

# Find the tempo model file
# Check for model.tempo.joblib first, then fall back to alternatives
if os.path.exists("model.tempo.joblib"):
    tempo_model_path = "model.tempo.joblib"
elif os.path.exists("model.tempo.current.joblib"):
    tempo_model_path = "model.tempo.current.joblib"
else:
    print("\nERROR: No tempo model found!")
    print("Looking for: model.tempo.joblib or model.tempo.current.joblib")
    print("Please train the tempo model first using train_tempo.py")
    exit(1)

print(f"\nUsing model: {tempo_model_path}")

# Load the test data
print("Loading test data from data/fbank_tempo.test1.joblib...")
test_data = joblib.load("data/fbank_tempo.test1.joblib")
X_test = test_data["features"]  # Test features
y_test = test_data["target"]    # True labels

print(f"Test set size: {len(y_test)} samples")

# Load the trained model
print(f"Loading trained model from {tempo_model_path}...")
model = joblib.load(tempo_model_path)

# Make predictions on the test set
print("Making predictions on test set...")
y_pred = model.predict(X_test)

# Calculate overall accuracy
accuracy = np.mean(y_pred == y_test)
print(f"\n Test Accuracy: {accuracy*100:.1f}%")

# Create confusion matrix
# This shows how many samples from each true class were predicted as each class
cm = confusion_matrix(y_test, y_pred)

# Normalize by row (true class) to get percentages
# Each row shows what percentage of that true class was predicted as each class
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

# Create the visualization
print("\nCreating confusion matrix visualization...")
fig, ax = plt.subplots(figsize=(10, 8))

# Create the confusion matrix display
class_labels = ['very slow', 'slow', 'normal', 'fast', 'very fast']
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_normalized,
    display_labels=class_labels
)

# Plot with blue color scheme
disp.plot(
    include_values=True,      # Show numbers in each cell
    cmap='Blues',             # Blue color scheme
    ax=ax,                    # Use our figure
    values_format='.2f',      # Format as percentages with 2 decimals
    colorbar=True             # Show color scale
)

# Add title and labels
ax.set_title(
    f'Tempo Classification - Confusion Matrix\nTest Accuracy: {accuracy*100:.1f}%', 
    fontsize=14, 
    pad=20
)
ax.set_xlabel('Predicted label', fontsize=12)
ax.set_ylabel('True label', fontsize=12)

plt.tight_layout()

# Save the figure as a high-resolution PNG
output_file = 'tempo_confusion_matrix.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"Saved confusion matrix to: {output_file}")
plt.close()

# Print detailed statistics to console
print("\n" + "="*60)
print("DETAILED STATISTICS")
print("="*60)

# Show raw counts
print("\nConfusion Matrix (Raw Counts):")
print("Each cell shows how many samples were predicted as each class")
print("\n        Predicted")
print("True   v.slow  slow  normal  fast  v.fast")
print("-" * 50)

short_labels = ['v.slow', 'slow', 'normal', 'fast', 'v.fast']
for i, label in enumerate(short_labels):
    print(f"{label:7s}", end="")
    for j in range(5):
        print(f"{cm[i,j]:6d}", end="")
    print()

# Show percentages
print("\n" + "-"*60)
print("\nConfusion Matrix (Percentages):")
print("Each row shows what % of that true class was predicted as each class")
print("\n        Predicted")
print("True   v.slow  slow  normal  fast  v.fast")
print("-" * 50)

for i, label in enumerate(short_labels):
    print(f"{label:7s}", end="")
    for j in range(5):
        print(f"{cm_normalized[i,j]*100:5.1f}%", end="")
    print()

# Show per-class accuracy (diagonal of confusion matrix)
print("\n" + "-"*60)
print("\nPer-Class Accuracy:")
print("How well the model performs on each tempo category")
print("-" * 50)

for i, label in enumerate(class_labels):
    # Diagonal elements are correct predictions
    class_accuracy = cm_normalized[i, i] * 100
    correct = cm[i, i]
    total = cm[i].sum()
    print(f"  {label:12s}: {class_accuracy:5.1f}% ({correct}/{total} correct)")

# Final summary
print("\n" + "="*60)
print(f"Overall Test Accuracy: {accuracy*100:.1f}%")

