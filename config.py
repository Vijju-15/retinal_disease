"""
Configuration settings for MultiEYE TensorFlow implementation
"""

import os

class Config:
    # Base paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # Data paths
    FUNDUS_DATA_PATH = os.path.join(BASE_DIR, 'merged_datasets', 'fundus')
    OCT_DATA_PATH = os.path.join(BASE_DIR, 'merged_datasets', 'oct')
    FUNDUS_CSV = os.path.join(FUNDUS_DATA_PATH, 'labels_single.csv')  # Cleaned single-label dataset
    OCT_CSV = os.path.join(OCT_DATA_PATH, 'labels_final.csv')  # Using final CSV with complete dataset
    
    # Model parameters
    FUNDUS_IMG_SIZE = (224, 224, 3)  # Height, Width, Channels
    OCT_IMG_SIZE = (224, 224, 3)     # Height, Width, Channels
    NUM_CLASSES = 7  # 7 classes: AMD, CSC, DR, ERM, RVO, NORMAL, GCL
    BACKBONE = 'efficientnetv2-b0'  # Options: 'efficientnetv2-b0', 'resnet50', etc.
    PROJECTION_DIM = 256
    CONCEPT_DIM = 128
    NUM_CONCEPTS = 50  # Will be determined by concepts file
    
    # Training parameters
    BATCH_SIZE = 32
    OCT_EPOCHS = 100
    FUNDUS_EPOCHS = 150
    LEARNING_RATE = 1e-4
    MIN_LR = 1e-6
    WEIGHT_DECAY = 0.001
    
    # Distillation parameters
    ALPHA_DISTILL = 0.6
    BETA_DISTILL = 0.05
    TEMPERATURE = 10.0
    
    # Augmentation parameters
    AUGMENTATION_INTENSITY = 0.5  # Controls augmentation strength
    
    # Concept generation/loading
    CONCEPT_PATH = os.path.join(BASE_DIR, 'concepts', 'concepts.txt')
    
    # Paths for saving
    OCT_CHECKPOINT_PATH = os.path.join(BASE_DIR, 'checkpoints', 'oct_model')
    FUNDUS_CHECKPOINT_PATH = os.path.join(BASE_DIR, 'checkpoints', 'fundus_model')
    
    # Evaluation parameters
    EVAL_EVERY = 5  # Evaluate every N epochs
    
    # Device settings
    USE_MIXED_PRECISION = True
    DISTRIBUTED_TRAINING = False
    
    # Regularization to prevent overfitting
    DROPOUT_RATE = 0.2
    USE_LABEL_SMOOTHING = True
    LABEL_SMOOTHING = 0.1