"""
Model architecture for MultiEYE TensorFlow implementation
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetV2B0, ResNet50V2
import numpy as np
from config import Config


class TextEncoder(tf.keras.Model):
    """Simple text encoder for concept descriptions using hash-based embeddings"""
    def __init__(self, vocab_size=1000, output_dim=Config.PROJECTION_DIM, max_length=32):
        super(TextEncoder, self).__init__()
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.output_dim = output_dim
        
        # Use a simple hash-based approach for text encoding
        self.dense1 = layers.Dense(128, activation='relu')
        self.dense2 = layers.Dense(output_dim, activation=None)
        
    def _hash_text(self, text_inputs):
        """Simple hash-based text encoding"""
        # Convert strings to hash values
        hashed = tf.strings.to_hash_bucket_fast(text_inputs, self.vocab_size)
        return tf.cast(hashed, tf.float32)
        
    def call(self, text_inputs):
        # Convert strings to hash-based features
        hashed_features = self._hash_text(text_inputs)  # Shape: (batch_size,)
        
        # Ensure we have a 2D tensor for dense layers
        if len(tf.shape(hashed_features)) == 1:
            features = tf.expand_dims(hashed_features, -1)  # Shape: (batch_size, 1)
        else:
            features = hashed_features
            
        # Process through dense layers
        x = self.dense1(features)  # Shape: (batch_size, 128)
        projected = self.dense2(x)  # Shape: (batch_size, output_dim)
        
        # Normalize embeddings
        return tf.nn.l2_normalize(projected, axis=1)


class VisionBackbone(keras.Model):
    """Vision backbone model"""
    def __init__(self, backbone_name=Config.BACKBONE, input_shape=Config.FUNDUS_IMG_SIZE):
        super(VisionBackbone, self).__init__()
        
        # Initialize the backbone
        if backbone_name == 'efficientnetv2-b0':
            self.backbone = EfficientNetV2B0(
                include_top=False, 
                weights='imagenet',
                input_shape=input_shape
            )
        elif backbone_name == 'resnet50':
            self.backbone = ResNet50V2(
                include_top=False, 
                weights='imagenet',
                input_shape=input_shape
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")
        
        # Add global pooling
        self.global_pool = layers.GlobalAveragePooling2D()
        
        # Add intermediate layers to extract features at different levels
        self.feature_extractor = models.Model(
            inputs=self.backbone.input,
            outputs=[
                self.backbone.get_layer('block2a_expand_activation').output,  # Low level
                self.backbone.get_layer('block4a_expand_activation').output,  # Mid level
                self.backbone.get_layer('block6a_expand_activation').output,  # High level
                self.backbone.output  # Final features
            ]
        )
        
        # Projection layers for each feature level
        self.projections = [
            layers.Conv2D(Config.PROJECTION_DIM, kernel_size=1, padding='same'),
            layers.Conv2D(Config.PROJECTION_DIM, kernel_size=1, padding='same'),
            layers.Conv2D(Config.PROJECTION_DIM, kernel_size=1, padding='same'),
            layers.Conv2D(Config.PROJECTION_DIM, kernel_size=1, padding='same')
        ]
        
        # Final projection
        self.final_projection = layers.Dense(Config.PROJECTION_DIM)
        
    def call(self, inputs, training=None):
        features = self.feature_extractor(inputs)
        
        # Apply global pooling and projection to each feature level
        pooled_features = []
        for i, feature in enumerate(features):
            projected = self.projections[i](feature)
            pooled = self.global_pool(projected)
            pooled_features.append(pooled)
        
        # Combine all features
        combined = tf.concat(pooled_features, axis=-1)
        final_embedding = self.final_projection(combined)
        
        # Normalize the embeddings
        return tf.nn.l2_normalize(final_embedding, axis=1)
    
    def get_intermediate_features(self, inputs):
        """Get intermediate features for distillation"""
        features = self.feature_extractor(inputs)
        
        # Process each feature level
        processed_features = []
        for i, feature in enumerate(features):
            projected = self.projections[i](feature)
            pooled = self.global_pool(projected)
            processed_features.append(pooled)
            
        return processed_features


class ConceptClassifier(keras.Model):
    """Model for classifying images using concepts"""
    def __init__(self, config=Config):
        super(ConceptClassifier, self).__init__()
        self.config = config
        
        # Vision backbone
        self.vision_model = VisionBackbone(
            backbone_name=config.BACKBONE,
            input_shape=config.FUNDUS_IMG_SIZE
        )
        
        # Text encoder for concepts
        self.text_encoder = TextEncoder(output_dim=config.PROJECTION_DIM)
        
        # Concept classifier
        self.concept_classifier = layers.Dense(
            config.NUM_CLASSES,
            kernel_regularizer=keras.regularizers.l2(config.WEIGHT_DECAY),
            name="concept_classifier"
        )
        
        # Dropout for regularization
        self.dropout = layers.Dropout(config.DROPOUT_RATE)
        
    def encode_concepts(self, concepts):
        """Encode concepts using the text encoder"""
        # Convert list of strings to tensor
        concept_tensors = tf.constant(concepts)
        # Get embeddings
        return self.text_encoder(concept_tensors)
    
    def call(self, inputs, training=None):
        """Forward pass"""
        # Get image embeddings
        image_embeddings = self.vision_model(inputs, training=training)
        
        # Apply dropout for regularization during training
        if training:
            image_embeddings = self.dropout(image_embeddings)
        
        # Compute concept similarities
        # Note: concept_embeddings should be pre-computed and set via set_concept_embeddings
        concept_similarities = tf.matmul(image_embeddings, self.concept_embeddings, transpose_b=True)
        
        # Apply classification head
        outputs = self.concept_classifier(concept_similarities)
        
        return outputs
    
    def set_concept_embeddings(self, concept_embeddings):
        """Set the concept embeddings tensor"""
        self.concept_embeddings = concept_embeddings
    
    def get_concept_similarities(self, inputs):
        """Get concept similarities for distillation"""
        # Get image embeddings
        image_embeddings = self.vision_model(inputs)
        
        # Compute concept similarities
        concept_similarities = tf.matmul(image_embeddings, self.concept_embeddings, transpose_b=True)
        
        return concept_similarities


class MultiEyeModel(keras.Model):
    """Full model with distillation capability"""
    def __init__(self, concept_texts, config=Config):
        super(MultiEyeModel, self).__init__()
        self.config = config
        
        # Initialize the concept classifier
        self.concept_classifier = ConceptClassifier(config)
        
        # Encode the concepts
        concept_embeddings = self.concept_classifier.encode_concepts(concept_texts)
        self.concept_classifier.set_concept_embeddings(concept_embeddings)
        
        # Set the number of concepts
        config.NUM_CONCEPTS = len(concept_texts)
        
    def compile(self, optimizer, loss_fn=None, metrics=None):
        """Compile the model with optimizer and loss"""
        if loss_fn is None:
            if self.config.USE_LABEL_SMOOTHING:
                loss_fn = tf.keras.losses.CategoricalCrossentropy(
                    from_logits=True,
                    label_smoothing=self.config.LABEL_SMOOTHING
                )
            else:
                loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
                
        if metrics is None:
            metrics = [
                tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy'),
                tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name='top2_acc'),
                tf.keras.metrics.SparseTopKCategoricalAccuracy(k=3, name='top3_acc')
            ]
            
        super().compile(optimizer=optimizer, loss=loss_fn, metrics=metrics)
        
    def call(self, inputs, training=None):
        """Forward pass"""
        return self.concept_classifier(inputs, training=training)
    
    def get_concept_similarities(self, inputs):
        """Get concept similarities for evaluation or visualization"""
        return self.concept_classifier.get_concept_similarities(inputs)
    
    # Removed custom train_step - using default Keras train_step for now


class DistillationModel(keras.Model):
    """Model with knowledge distillation from OCT to fundus"""
    def __init__(self, student_model, teacher_model, config=Config):
        super(DistillationModel, self).__init__()
        self.student_model = student_model
        self.teacher_model = teacher_model
        self.config = config
        
        # Freeze the teacher model
        for layer in self.teacher_model.layers:
            layer.trainable = False
        self.teacher_model.trainable = False
        
    def compile(self, optimizer, metrics=None):
        """Compile the model with optimizer and metrics"""
        if metrics is None:
            metrics = [
                tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy'),
                tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name='top2_acc'),
                tf.keras.metrics.SparseTopKCategoricalAccuracy(k=3, name='top3_acc')
            ]
        
        self.student_loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        self.kl_loss = tf.keras.losses.KLDivergence()
        self.mse_loss = tf.keras.losses.MeanSquaredError()
        
        super().compile(optimizer=optimizer, metrics=metrics)
        
    def call(self, inputs, training=None):
        """Forward pass - returns student predictions"""
        return self.student_model(inputs, training=training)
    
    def train_step(self, data):
        """Custom train step with distillation"""
        # Unpack the data
        if len(data) == 3:
            # If we have paired data (fundus, oct, label)
            fundus_img, oct_img, y = data
        else:
            # If we only have fundus data
            fundus_img, y = data
            oct_img = None
        
        with tf.GradientTape() as tape:
            # Student predictions
            student_pred = self.student_model(fundus_img, training=True)
            
            # Standard classification loss
            student_loss = self.student_loss(y, student_pred)
            
            total_loss = student_loss
            
            if oct_img is not None:
                # Get teacher predictions and features
                teacher_pred = self.teacher_model(oct_img, training=False)
                
                # Get student concept similarities
                student_concepts = self.student_model.get_concept_similarities(fundus_img)
                
                # Get teacher concept similarities
                teacher_concepts = self.teacher_model.get_concept_similarities(oct_img)
                
                # Distillation losses
                # 1. Soft targets KL divergence
                soft_teacher = tf.nn.softmax(teacher_pred / self.config.TEMPERATURE)
                soft_student = tf.nn.softmax(student_pred / self.config.TEMPERATURE)
                distill_loss = self.kl_loss(soft_teacher, soft_student) * self.config.TEMPERATURE**2
                
                # 2. Concept alignment loss
                concept_loss = self.mse_loss(teacher_concepts, student_concepts)
                
                # Combined loss
                alpha = self.config.ALPHA_DISTILL
                beta = self.config.BETA_DISTILL
                total_loss = (1 - alpha - beta) * student_loss + alpha * distill_loss + beta * concept_loss
        
        # Compute gradients and update student model
        trainable_vars = self.student_model.trainable_variables
        gradients = tape.gradient(total_loss, trainable_vars)
        self.optimizer.apply_gradients(zip(gradients, trainable_vars))
        
        # Update metrics
        self.compiled_metrics.update_state(y, student_pred)
        
        results = {m.name: m.result() for m in self.metrics}
        results['loss'] = total_loss
        if oct_img is not None:
            results['student_loss'] = student_loss
            results['distill_loss'] = distill_loss
            results['concept_loss'] = concept_loss
            
        return results
        
    def test_step(self, data):
        """Test step"""
        x, y = data
        y_pred = self.student_model(x, training=False)
        
        # Update metrics
        self.compiled_metrics.update_state(y, y_pred)
        
        return {m.name: m.result() for m in self.metrics}


# Example usage
if __name__ == "__main__":
    # Test with dummy data
    config = Config()
    
    # Create sample concepts
    sample_concepts = [
        "healthy retina", "clear optical disc", "normal blood vessels",
        "drusen", "pigmentary changes", "atrophy",
        "microaneurysms", "hemorrhages", "cotton wool spots"
    ]
    
    # Create model
    model = MultiEyeModel(sample_concepts, config)
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        metrics=['accuracy']
    )
    
    # Print model summary
    model.build((None, *config.FUNDUS_IMG_SIZE))
    model.summary()