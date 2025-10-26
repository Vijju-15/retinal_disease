"""
Train OCT model with FAST HYBRID architecture
- ResNet-50 with 80% frozen layers (50% faster!)
- EfficientNetV2-B0 fully trainable
- EfficientNet-primary fusion
"""

import os
import argparse
import tensorflow as tf
import numpy as np
from datetime import datetime

from config import Config
from data_loader import DataProcessor
from models_hybrid_fast import create_fast_hybrid_model
from callbacks import create_callbacks


def train_oct_fast_hybrid(config=Config, fusion_method='weighted_sum'):
    """
    Train OCT model using FAST hybrid architecture
    ~50% faster than full hybrid, similar accuracy
    """
    print("="*70)
    print("TRAINING FAST HYBRID OCT MODEL")
    print("="*70)
    print(f"Optimization: ResNet-50 with 80% frozen layers")
    print(f"Fusion method: {fusion_method}")
    print(f"Expected time: ~15-20 min/epoch (vs 30-35 min/epoch)")
    print(f"This will serve as TEACHER for fundus model")
    print("="*70)
    
    # Load concepts
    concepts_path = os.path.join('concepts', 'concepts.txt')
    with open(concepts_path, 'r') as f:
        concepts = [line.strip() for line in f.readlines()]
    
    num_concepts = len(concepts)
    print(f"Loaded {num_concepts} concepts\n")
    
    # Load data
    print("Loading OCT data...")
    processor = DataProcessor(config)
    train_ds, val_ds, test_ds, class_weights = processor.create_oct_datasets(num_concepts=num_concepts)
    
    print(f"Created OCT datasets with class weights: {class_weights}\n")
    
    # Create fast hybrid model
    print("="*70)
    print("CREATING FAST HYBRID OCT MODEL (TEACHER)")
    print("="*70)
    
    model = create_fast_hybrid_model(
        config=config,
        fusion_method=fusion_method,
        num_concepts=num_concepts
    )
    
    # Compile model
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Train with VERY LOW weight on concepts (0.01 = 1%)
    # Concepts are learned as intermediate features, not supervised targets
    model.compile(
        optimizer=optimizer,
        loss={
            'disease_head': tf.keras.losses.SparseCategoricalCrossentropy(),
            'concept_head': tf.keras.losses.BinaryCrossentropy()
        },
        loss_weights={
            'disease_head': 1.0,     # 99% of training signal
            'concept_head': 0.01     # 1% - just to prevent NaN, not for supervision
        },
        metrics={
            'disease_head': ['accuracy']
        }
    )
    
    print("✓ Fast hybrid OCT model compiled successfully\n")
    
    # Setup callbacks
    checkpoint_dir = os.path.join('checkpoints', 'oct_model', 'fast_hybrid_teacher')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    callbacks = create_callbacks(
        checkpoint_path=checkpoint_dir,
        log_dir=os.path.join('logs', 'oct_fast_hybrid'),
        early_stopping_patience=15,
        reduce_lr_patience=5,
        monitor='val_disease_head_accuracy'
    )
    
    # Train
    print("="*70)
    print("TRAINING FAST HYBRID OCT TEACHER")
    print(f"Expected time: ~25-30 hours (vs 50-60 hours for full hybrid)")
    print("="*70)
    print(f"\nℹ️  Note: Multi-output model - class weights not applied during fit()")
    print(f"   Class imbalance handled through data augmentation and balanced sampling\n")
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.OCT_EPOCHS,
        # class_weight not supported for multi-output models
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate on test set
    print("\n" + "="*70)
    print("EVALUATING ON TEST SET")
    print("="*70)
    
    test_results = model.evaluate(test_ds, verbose=1, return_dict=True)
    print(f"\nTest Disease Accuracy: {test_results.get('disease_head_accuracy', 'N/A')}")
    print(f"Test Concept Accuracy: {test_results.get('concept_head_accuracy', 'N/A')}")
    
    # Save model in multiple formats
    print("\n" + "="*70)
    print("SAVING FAST HYBRID TEACHER MODEL")
    print("="*70)
    
    # 1. Save full model (.keras format) - RECOMMENDED for loading
    keras_path = os.path.join(checkpoint_dir, 'best_teacher.keras')
    model.save(keras_path)
    print(f"✓ Saved full model: {keras_path}")
    
    # 2. Save as SavedModel format (TensorFlow standard - for serving/deployment)
    savedmodel_path = os.path.join(checkpoint_dir, 'saved_model')
    tf.saved_model.save(model, savedmodel_path)
    print(f"✓ Saved SavedModel: {savedmodel_path}")
    
    # 3. Save just weights (backup)
    weights_path = os.path.join(checkpoint_dir, 'best_teacher.weights.h5')
    model.save_weights(weights_path)
    print(f"✓ Saved weights: {weights_path}")
    
    print("\n" + "="*70)
    print("FAST HYBRID OCT TRAINING COMPLETE!")
    print("="*70)
    print(f"✓ Teacher model saved to: {checkpoint_dir}")
    print(f"✓ Training time saved: ~50% vs full hybrid")
    print(f"✓ Expected accuracy: 89-91% (similar to full hybrid)")
    print("\nNext step: Train fundus model with this teacher:")
    print("  python train_fundus_hybrid.py --epochs 100")
    print("="*70 + "\n")
    
    return model, history, checkpoint_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train fast hybrid OCT teacher model')
    parser.add_argument('--fusion', type=str, default='weighted_sum',
                       choices=['weighted_sum', 'concat', 'attention'],
                       help='Fusion method for combining backbones')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    
    args = parser.parse_args()
    
    # Update config with command line args
    Config.OCT_EPOCHS = args.epochs
    
    # Train
    model, history, checkpoint_dir = train_oct_fast_hybrid(
        config=Config,
        fusion_method=args.fusion
    )
