"""
Callbacks for model training
"""

import os
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint, 
    TensorBoard, 
    EarlyStopping, 
    ReduceLROnPlateau
)


def create_callbacks(
    checkpoint_path, 
    log_dir=None,
    early_stopping_patience=15,
    reduce_lr_patience=5,
    monitor='val_accuracy'
):
    """Create common callbacks for model training"""
    callbacks = []
    
    # Create checkpoint directory if it doesn't exist
    os.makedirs(checkpoint_path, exist_ok=True)
    
    # Model checkpoint - save best weights
    checkpoint_cb = ModelCheckpoint(
        filepath=os.path.join(checkpoint_path, "best_model.weights.h5"),
        save_weights_only=True,
        monitor=monitor,
        mode='max',
        save_best_only=True,
        verbose=1
    )
    callbacks.append(checkpoint_cb)
    
    # Early stopping
    early_stopping_cb = EarlyStopping(
        monitor=monitor,
        mode='max',  # Maximize accuracy metrics
        patience=early_stopping_patience,
        restore_best_weights=True,
        verbose=1
    )
    callbacks.append(early_stopping_cb)
    
    # Reduce learning rate on plateau
    reduce_lr_cb = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=reduce_lr_patience,
        min_lr=1e-6,
        verbose=1
    )
    callbacks.append(reduce_lr_cb)
    
    # TensorBoard
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        tensorboard_cb = TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True,
            write_images=True,
            update_freq='epoch'
        )
        callbacks.append(tensorboard_cb)
    
    return callbacks