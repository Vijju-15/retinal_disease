"""
Evaluation and prediction script
"""

import os
import tensorflow as tf
import numpy as np
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import pandas as pd
import cv2
import matplotlib.cm as cm

from config import Config
from data_loader import DataProcessor
from models import MultiEyeModel


def load_model(model_path, config=Config):
    """Load saved model"""
    data_processor = DataProcessor(config)
    concepts = data_processor.load_concepts()
    config.NUM_CONCEPTS = len(concepts)
    
    if os.path.isdir(model_path):
        # If it's a directory, load the full model
        print(f"Loading model from {model_path}")
        model = tf.keras.models.load_model(model_path)
    elif model_path.endswith('.h5'):
        # If it's an H5 file, create model and load weights
        print(f"Loading weights from {model_path}")
        model = MultiEyeModel(concepts, config)
        model.load_weights(model_path)
    else:
        raise ValueError(f"Invalid model path: {model_path}")
    
    return model


def evaluate_model(model, data_path, output_dir, config=Config):
    """Evaluate model on test data and generate visualizations"""
    data_processor = DataProcessor(config)
    data_processor.config.FUNDUS_CSV = os.path.join(data_path, 'labels.csv')
    
    # Create datasets
    _, _, test_ds, _ = data_processor.create_fundus_datasets()
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Compile model if not already compiled
    if not model.compiled_loss:
        model.compile(
            optimizer='adam',  # Not used for evaluation
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=[
                tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy'),
                tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name='top2_acc'),
                tf.keras.metrics.SparseTopKCategoricalAccuracy(k=3, name='top3_acc')
            ]
        )
    
    # Evaluate model
    print("Evaluating model...")
    test_results = model.evaluate(test_ds, verbose=1)
    test_metrics = {name: value for name, value in zip(model.metrics_names, test_results)}
    print(f"Test metrics: {test_metrics}")
    
    # Save metrics
    with open(os.path.join(output_dir, "metrics.txt"), "w") as f:
        for name, value in test_metrics.items():
            f.write(f"{name}: {value}\n")
    
    # Generate predictions and collect actual labels
    all_images = []
    all_labels = []
    all_predictions = []
    all_probabilities = []
    
    # Process in batches
    for images, labels in test_ds:
        logits = model.predict(images)
        probabilities = tf.nn.softmax(logits).numpy()
        predictions = np.argmax(probabilities, axis=1)
        
        all_images.extend([img.numpy() for img in images])
        all_labels.extend(labels.numpy())
        all_predictions.extend(predictions)
        all_probabilities.extend(probabilities)
    
    # Convert to arrays
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    
    # Generate confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
    
    # Generate ROC curves (one-vs-rest)
    plt.figure(figsize=(12, 10))
    
    disease_names = [
        "Normal", "AMD", "CSC", "DR", "Glaucoma", 
        "MEM", "RVO"
    ]
    
    for i in range(config.NUM_CLASSES):
        # Convert to binary problem
        y_true = (all_labels == i).astype(int)
        y_score = all_probabilities[:, i]
        
        # Calculate ROC curve and AUC
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        
        # Plot ROC curve
        plt.plot(
            fpr, tpr, 
            label=f"{disease_names[i] if i < len(disease_names) else f'Class {i}'} (AUC = {roc_auc:.2f})"
        )
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves (One-vs-Rest)')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(output_dir, "roc_curves.png"))
    
    # Generate classification report
    cr = classification_report(all_labels, all_predictions, target_names=disease_names[:config.NUM_CLASSES])
    print("Classification Report:")
    print(cr)
    
    with open(os.path.join(output_dir, "classification_report.txt"), "w") as f:
        f.write(cr)
    
    # Generate misclassification examples
    misclassified_indices = np.where(all_labels != all_predictions)[0]
    
    if len(misclassified_indices) > 0:
        # Select up to 16 misclassified examples
        sample_indices = misclassified_indices[:min(16, len(misclassified_indices))]
        
        # Create visualization
        fig, axs = plt.subplots(4, 4, figsize=(15, 15))
        axs = axs.flatten()
        
        for i, idx in enumerate(sample_indices):
            if i < 16:  # Ensure we don't exceed the grid
                img = all_images[idx]
                true_label = all_labels[idx]
                pred_label = all_predictions[idx]
                
                # Display image
                axs[i].imshow(img)
                axs[i].set_title(f"True: {disease_names[true_label]}\nPred: {disease_names[pred_label]}")
                axs[i].axis('off')
        
        # Turn off any unused subplots
        for i in range(len(sample_indices), 16):
            axs[i].axis('off')
            
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "misclassifications.png"))
    
    print(f"Evaluation results saved to {output_dir}")
    
    return test_metrics


def generate_grad_cam(model, img_path, output_path, config=Config):
    """Generate Grad-CAM visualization for a single image"""
    # Load and preprocess the image
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=config.FUNDUS_IMG_SIZE[:2])
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = tf.expand_dims(img_array, 0)
    
    # Create a model that outputs both the predictions and the last conv layer
    last_conv_layer = None
    for layer in reversed(model.concept_classifier.vision_model.backbone.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer.name
            break
    
    if not last_conv_layer:
        print("Could not find convolutional layer for Grad-CAM")
        return
    
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[
            model.concept_classifier.vision_model.backbone.get_layer(last_conv_layer).output,
            model.output
        ]
    )
    
    # Compute gradient of the top predicted class
    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(img_array)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]
    
    # Gradient of the output with respect to the last conv layer
    grads = tape.gradient(class_channel, conv_output)
    
    # Global average pooling of the gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Multiply each channel by its importance and then sum
    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Normalize the heatmap
    heatmap = tf.maximum(heatmap, 0) / tf.reduce_max(heatmap)
    heatmap = heatmap.numpy()
    
    # Resize heatmap to match image size
    heatmap = cv2.resize(heatmap, (img.width, img.height))
    
    # Convert heatmap to RGB
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # Superimpose heatmap on original image
    img_array = img_array[0] * 255
    img_array = img_array.astype(np.uint8)
    superimposed_img = cv2.addWeighted(img_array, 0.6, heatmap, 0.4, 0)
    
    # Save the image
    cv2.imwrite(output_path, superimposed_img)
    
    # Predict the class
    pred_logits = model.predict(tf.expand_dims(img_array / 255.0, 0))
    pred_class = np.argmax(pred_logits[0])
    pred_prob = tf.nn.softmax(pred_logits)[0, pred_class].numpy()
    
    disease_names = [
        "Normal", "AMD", "CSC", "DR", "Glaucoma", 
        "MEM", "RVO"
    ]
    
    pred_name = disease_names[pred_class] if pred_class < len(disease_names) else f"Class {pred_class}"
    
    print(f"Prediction: {pred_name} with {pred_prob:.2%} confidence")
    print(f"Grad-CAM visualization saved to {output_path}")


def predict_batch(model, img_folder, output_csv, config=Config):
    """Predict class for all images in a folder"""
    # List all image files
    image_files = []
    for ext in ('*.png', '*.jpg', '*.jpeg'):
        image_files.extend(glob.glob(os.path.join(img_folder, ext)))
    
    if not image_files:
        print(f"No images found in {img_folder}")
        return
    
    results = []
    disease_names = [
        "Normal", "AMD", "CSC", "DR", "Glaucoma", 
        "MEM", "RVO"
    ]
    
    # Process images in batches
    batch_size = 32
    for i in range(0, len(image_files), batch_size):
        batch_paths = image_files[i:i+batch_size]
        batch_images = []
        
        for img_path in batch_paths:
            try:
                img = tf.keras.preprocessing.image.load_img(img_path, target_size=config.FUNDUS_IMG_SIZE[:2])
                img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
                batch_images.append(img_array)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
        
        if batch_images:
            batch_tensor = tf.stack(batch_images)
            batch_preds = model.predict(batch_tensor)
            batch_probs = tf.nn.softmax(batch_preds).numpy()
            
            for j, (img_path, probs) in enumerate(zip(batch_paths, batch_probs)):
                pred_class = np.argmax(probs)
                pred_prob = probs[pred_class]
                
                results.append({
                    'image_path': os.path.basename(img_path),
                    'predicted_class_id': int(pred_class),
                    'predicted_class_name': disease_names[pred_class] if pred_class < len(disease_names) else f"Class {pred_class}",
                    'confidence': float(pred_prob),
                })
    
    # Create dataframe and save to CSV
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    print(f"Predictions saved to {output_csv}")
    
    # Print summary
    class_counts = df['predicted_class_name'].value_counts()
    print("\nPrediction Summary:")
    print(class_counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate and visualize model predictions')
    parser.add_argument('--model_path', type=str, required=True, help='Path to model or weights file')
    parser.add_argument('--data_path', type=str, help='Path to data for evaluation')
    parser.add_argument('--output_dir', type=str, default='evaluation_results', help='Directory to save results')
    parser.add_argument('--mode', type=str, choices=['evaluate', 'grad_cam', 'predict'], default='evaluate',
                        help='Operation mode')
    parser.add_argument('--image_path', type=str, help='Single image path for Grad-CAM')
    parser.add_argument('--image_folder', type=str, help='Folder with images for batch prediction')
    parser.add_argument('--output_csv', type=str, default='predictions.csv', help='Output CSV for predictions')
    
    args = parser.parse_args()
    
    # Load model
    config = Config()
    model = load_model(args.model_path, config)
    
    # Perform requested operation
    if args.mode == 'evaluate' and args.data_path:
        evaluate_model(model, args.data_path, args.output_dir, config)
    elif args.mode == 'grad_cam' and args.image_path:
        grad_cam_output = os.path.join(args.output_dir, 'grad_cam.jpg')
        os.makedirs(args.output_dir, exist_ok=True)
        generate_grad_cam(model, args.image_path, grad_cam_output, config)
    elif args.mode == 'predict' and args.image_folder:
        predict_batch(model, args.image_folder, args.output_csv, config)
    else:
        print("Error: Missing required arguments for selected mode.")
        parser.print_help()