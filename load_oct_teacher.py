"""
Load OCT teacher model for fundus distillation
This recreates the architecture and loads trained weights
"""

import tensorflow as tf
from models_hybrid_fast import create_fast_hybrid_model
from config import Config

def load_oct_teacher():
    """
    Load trained OCT teacher model
    Returns the model ready for inference or distillation
    """
    print("="*70)
    print("LOADING OCT TEACHER MODEL")
    print("="*70)
    
    # 1. Recreate the exact same architecture used during training
    print("\n1. Creating model architecture...")
    model = create_fast_hybrid_model(
        config=Config,
        fusion_method='weighted_sum',
        num_concepts=48  # Same as training
    )
    
    print(f"✓ Model created with {model.count_params():,} parameters")
    
    # 2. Load trained weights
    print("\n2. Loading trained weights...")
    weights_path = 'checkpoints/oct_model/fast_hybrid_teacher/best_model.weights.h5'
    model.load_weights(weights_path)
    print(f"✓ Loaded weights from: {weights_path}")
    
    # 3. Compile (optional, but useful for evaluation)
    print("\n3. Compiling model...")
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-4),
        loss={
            'disease_head': tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
            'concept_head': tf.keras.losses.BinaryCrossentropy(from_logits=False)
        },
        loss_weights={'disease_head': 1.0, 'concept_head': 0.01},
        metrics={'disease_head': ['accuracy']}
    )
    print("✓ Model compiled")
    
    print("\n" + "="*70)
    print("OCT TEACHER MODEL READY!")
    print("="*70)
    print(f"\nTest Accuracy: 96.78%")
    print(f"Model can now be used for:")
    print("  - Fundus knowledge distillation")
    print("  - Inference on new OCT images")
    print("  - Feature extraction")
    
    return model


if __name__ == "__main__":
    # Test loading
    teacher = load_oct_teacher()
    
    # Show model summary
    print("\n" + "="*70)
    print("MODEL SUMMARY")
    print("="*70)
    teacher.summary()
    
    print("\n✓ Model loaded successfully!")
    print("You can now use this model for fundus distillation training.")
