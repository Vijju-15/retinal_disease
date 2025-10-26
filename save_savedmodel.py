"""
Load existing .keras model and save as SavedModel format
"""

import os
import tensorflow as tf
from models_hybrid_fast import FastHybridMultiEyeModel

# Load the trained model (with custom object)
model_path = 'checkpoints/oct_model/fast_hybrid_teacher/best_teacher.keras'
print(f"Loading model from: {model_path}")
model = tf.keras.models.load_model(
    model_path,
    custom_objects={'FastHybridMultiEyeModel': FastHybridMultiEyeModel}
)

# Save as SavedModel
savedmodel_path = 'checkpoints/oct_model/fast_hybrid_teacher/saved_model'
print(f"Saving SavedModel to: {savedmodel_path}")
tf.saved_model.save(model, savedmodel_path)

print("✓ SavedModel saved successfully!")
print(f"\nYou now have all 3 formats:")
print(f"1. {model_path}")
print(f"2. {savedmodel_path}")
print(f"3. checkpoints/oct_model/fast_hybrid_teacher/best_model.weights.h5")
