"""
Dataset handling for MultiEYE TensorFlow implementation
"""

import os
import pandas as pd
import numpy as np
import tensorflow as tf
from config import Config
from sklearn.model_selection import train_test_split
import cv2
import matplotlib.pyplot as plt


class DataProcessor:
    def __init__(self, config=Config):
        self.config = config
        
    def load_csv_data(self, csv_path):
        """Load and parse the CSV file with image paths and labels"""
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found at {csv_path}")
        
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} entries from {csv_path}")
        return df
    
    def _preprocess_fundus(self, image_path, label):
        """Preprocess fundus images"""
        img = tf.io.read_file(image_path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, self.config.FUNDUS_IMG_SIZE[:2])
        
        # Convert to float and normalize
        img = tf.cast(img, tf.float32) / 255.0
        
        # Apply CLAHE-like enhancement using TF operations
        # This is a simplified version; for exact CLAHE consider using preprocessing with OpenCV
        img = tf.clip_by_value(img, 0.05, 0.95)  # Simple contrast enhancement
        
        return img, label
    
    def _preprocess_oct(self, image_path, label):
        """Preprocess OCT images"""
        img = tf.io.read_file(image_path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, self.config.OCT_IMG_SIZE[:2])
        
        # Convert to float and normalize
        img = tf.cast(img, tf.float32) / 255.0
        
        return img, label
    
    def _augment_image(self, image, label):
        """Apply data augmentation to images"""
        # Random flip
        image = tf.image.random_flip_left_right(image)
        
        # Random rotation (skip rotation for now as tf.contrib is deprecated)
        # angle = tf.random.uniform([], -0.2, 0.2)
        # image = tf.image.rot90(image, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
        
        # Random brightness, contrast, saturation
        image = tf.image.random_brightness(image, 0.2)
        image = tf.image.random_contrast(image, 0.8, 1.2)
        image = tf.image.random_saturation(image, 0.8, 1.2)
        
        # Random crop and resize
        image = tf.image.random_crop(image, [int(self.config.FUNDUS_IMG_SIZE[0]*0.8), 
                                           int(self.config.FUNDUS_IMG_SIZE[1]*0.8), 3])
        image = tf.image.resize(image, self.config.FUNDUS_IMG_SIZE[:2])
        
        return image, label

    def create_fundus_datasets(self):
        """Create TensorFlow datasets for fundus images"""
        df = self.load_csv_data(self.config.FUNDUS_CSV)
        
        # Assuming the CSV has 'image_path' and 'label' columns
        image_paths = df['image_path'].values
        labels = df['label'].values
        
        # Make sure paths are absolute
        image_paths = [os.path.join(self.config.FUNDUS_DATA_PATH, 'images', p) if not os.path.isabs(p) else p 
                       for p in image_paths]
        
        # Split into train/validation/test (70/15/15)
        train_paths, temp_paths, train_labels, temp_labels = train_test_split(
            image_paths, labels, test_size=0.3, stratify=labels, random_state=42)
        
        val_paths, test_paths, val_labels, test_labels = train_test_split(
            temp_paths, temp_labels, test_size=0.5, stratify=temp_labels, random_state=42)
        
        # Create TF datasets
        train_ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
        val_ds = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
        test_ds = tf.data.Dataset.from_tensor_slices((test_paths, test_labels))
        
        # Apply preprocessing
        train_ds = train_ds.map(self._preprocess_fundus, num_parallel_calls=tf.data.AUTOTUNE)
        val_ds = val_ds.map(self._preprocess_fundus, num_parallel_calls=tf.data.AUTOTUNE)
        test_ds = test_ds.map(self._preprocess_fundus, num_parallel_calls=tf.data.AUTOTUNE)
        
        # Apply augmentation only to training data
        train_ds = train_ds.map(self._augment_image, num_parallel_calls=tf.data.AUTOTUNE)
        
        # Batch and prefetch - OPTIMIZED SETTINGS (eliminates 15s delays)
        train_ds = train_ds.shuffle(100).batch(self.config.BATCH_SIZE).prefetch(2)  # FIXED: 1000→100, AUTOTUNE→2
        val_ds = val_ds.batch(self.config.BATCH_SIZE).prefetch(2)
        test_ds = test_ds.batch(self.config.BATCH_SIZE).prefetch(2)
        
        return train_ds, val_ds, test_ds, self._get_class_weights(train_labels)
        
    def create_oct_datasets(self, num_concepts=48):
        """Create TensorFlow datasets for OCT images"""
        df = self.load_csv_data(self.config.OCT_CSV)
        
        # Assuming the CSV has 'image_path' and 'label' columns
        image_paths = df['image_path'].values
        labels = df['label'].values
        
        # Make sure paths are absolute
        image_paths = [os.path.join(self.config.OCT_DATA_PATH, 'images', p) if not os.path.isabs(p) else p 
                       for p in image_paths]
        
        # Split into train/validation/test (70/15/15)
        train_paths, temp_paths, train_labels, temp_labels = train_test_split(
            image_paths, labels, test_size=0.3, stratify=labels, random_state=42)
        
        val_paths, test_paths, val_labels, test_labels = train_test_split(
            temp_paths, temp_labels, test_size=0.5, stratify=temp_labels, random_state=42)
        
        # Create dummy concept labels (zeros) - concepts are learned, not supervised
        train_concept_labels = np.zeros((len(train_labels), num_concepts), dtype=np.float32)
        val_concept_labels = np.zeros((len(val_labels), num_concepts), dtype=np.float32)
        test_concept_labels = np.zeros((len(test_labels), num_concepts), dtype=np.float32)
        
        # Create TF datasets with both disease and concept labels
        train_ds = tf.data.Dataset.from_tensor_slices((
            train_paths, 
            {'disease_head': train_labels, 'concept_head': train_concept_labels}
        ))
        val_ds = tf.data.Dataset.from_tensor_slices((
            val_paths,
            {'disease_head': val_labels, 'concept_head': val_concept_labels}
        ))
        test_ds = tf.data.Dataset.from_tensor_slices((
            test_paths,
            {'disease_head': test_labels, 'concept_head': test_concept_labels}
        ))
        
        # Apply preprocessing
        train_ds = train_ds.map(self._preprocess_oct, num_parallel_calls=tf.data.AUTOTUNE)
        val_ds = val_ds.map(self._preprocess_oct, num_parallel_calls=tf.data.AUTOTUNE)
        test_ds = test_ds.map(self._preprocess_oct, num_parallel_calls=tf.data.AUTOTUNE)
        
        # Apply augmentation only to training data
        train_ds = train_ds.map(self._augment_image, num_parallel_calls=tf.data.AUTOTUNE)
        
        # Batch and prefetch
        train_ds = train_ds.shuffle(1000).batch(self.config.BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        val_ds = val_ds.batch(self.config.BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        test_ds = test_ds.batch(self.config.BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        
        return train_ds, val_ds, test_ds, self._get_class_weights(train_labels)
    
    def create_oct_datasets_simple(self):
        """
        Create TensorFlow datasets for OCT images (BASE PAPER APPROACH)
        Only disease labels, no concept labels needed
        """
        df = self.load_csv_data(self.config.OCT_CSV)
        
        # Assuming the CSV has 'image_path' and 'label' columns
        image_paths = df['image_path'].values
        labels = df['label'].values
        
        # Make sure paths are absolute
        image_paths = [os.path.join(self.config.OCT_DATA_PATH, 'images', p) if not os.path.isabs(p) else p 
                       for p in image_paths]
        
        # Split into train/validation/test (70/15/15)
        train_paths, temp_paths, train_labels, temp_labels = train_test_split(
            image_paths, labels, test_size=0.3, stratify=labels, random_state=42)
        
        val_paths, test_paths, val_labels, test_labels = train_test_split(
            temp_paths, temp_labels, test_size=0.5, stratify=temp_labels, random_state=42)
        
        # Create TF datasets (simple - only disease labels)
        train_ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
        val_ds = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
        test_ds = tf.data.Dataset.from_tensor_slices((test_paths, test_labels))
        
        # Apply preprocessing
        train_ds = train_ds.map(self._preprocess_oct, num_parallel_calls=tf.data.AUTOTUNE)
        val_ds = val_ds.map(self._preprocess_oct, num_parallel_calls=tf.data.AUTOTUNE)
        test_ds = test_ds.map(self._preprocess_oct, num_parallel_calls=tf.data.AUTOTUNE)
        
        # Apply augmentation only to training data
        train_ds = train_ds.map(self._augment_image, num_parallel_calls=tf.data.AUTOTUNE)
        
        # Batch and prefetch
        train_ds = train_ds.shuffle(1000).batch(self.config.BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        val_ds = val_ds.batch(self.config.BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        test_ds = test_ds.batch(self.config.BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        
        return train_ds, val_ds, test_ds, self._get_class_weights(train_labels)
    
    def _get_class_weights(self, labels):
        """Calculate class weights to handle imbalanced datasets"""
        class_counts = np.bincount(labels)
        total = len(labels)
        class_weights = {}
        
        for i in range(len(class_counts)):
            if class_counts[i] > 0:  # Avoid division by zero
                # More weight to less frequent classes
                class_weights[i] = total / (len(class_counts) * class_counts[i])
        
        return class_weights
    
    def load_concepts(self):
        """Load the concepts from file"""
        concepts = []
        try:
            with open(self.config.CONCEPT_PATH, 'r') as f:
                concepts = [line.strip() for line in f.readlines()]
            print(f"Loaded {len(concepts)} concepts")
        except FileNotFoundError:
            # If concepts file doesn't exist, we'll use a set of default concepts
            print("Concepts file not found. Using default concepts.")
            concepts = self._generate_default_concepts()
            
        return concepts
    
    def _generate_default_concepts(self):
        """Generate default concepts for eye diseases if no concept file is available"""
        default_concepts = [
            # Normal
            "healthy retina", "clear optical disc", "normal blood vessels", "no abnormalities",
            
            # Dry AMD
            "drusen", "pigmentary changes", "atrophy", "dry age-related macular degeneration",
            
            # CSC
            "serous detachment", "central serous chorioretinopathy", "fluid accumulation",
            
            # Diabetic Retinopathy
            "microaneurysms", "hemorrhages", "cotton wool spots", "hard exudates", "neovascularization",
            
            # Glaucoma
            "increased cup-to-disc ratio", "optic disc cupping", "nerve fiber layer defect",
            
            # MEM
            "epiretinal membrane", "surface wrinkling", "macular pucker",
            
            # RVO
            "retinal vein occlusion", "flame-shaped hemorrhages", "tortuous vessels", "dilated veins",
            
            # Wet AMD
            "choroidal neovascularization", "subretinal hemorrhage", "wet age-related macular degeneration"
        ]
        
        return default_concepts

    def visualize_batch(self, dataset, title="Sample Images"):
        """Visualize a batch of images from the dataset"""
        images, labels = next(iter(dataset))
        plt.figure(figsize=(10, 10))
        for i in range(min(9, len(images))):
            ax = plt.subplot(3, 3, i + 1)
            plt.imshow(images[i])
            plt.title(f"Class: {labels[i].numpy()}")
            plt.axis("off")
        plt.suptitle(title)
        plt.show()


# Example usage
if __name__ == "__main__":
    processor = DataProcessor()
    
    # Assuming you have CSV files ready
    try:
        train_ds, val_ds, test_ds, class_weights = processor.create_fundus_datasets()
        print("Fundus datasets created successfully")
        processor.visualize_batch(train_ds, "Fundus Training Images")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please make sure the CSV files and image paths are correct")
        
    # Load concepts
    concepts = processor.load_concepts()
    print(f"First 5 concepts: {concepts[:5]}")