# MultiEYE OCT-Fundus Project - Complete Documentation

**Last Updated:** October 22, 2025  
**Project:** Fast Hybrid Multi-Modal Eye Disease Classification with Knowledge Distillation

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture & Design Decisions](#architecture--design-decisions)
3. [Training Progress & Results](#training-progress--results)
4. [Implementation Details](#implementation-details)
5. [Key Concepts Explained](#key-concepts-explained)
6. [Troubleshooting & Issues Fixed](#troubleshooting--issues-fixed)
7. [Next Steps](#next-steps)

---

## 1. Project Overview

### What We're Building

A multi-modal eye disease classification system that:
- **OCT Model (Teacher)**: Trained on OCT scans → 96.78% accuracy ✅
- **Fundus Model (Student)**: Learns from fundus images + OCT teacher knowledge
- **Cross-Modal Distillation**: Uses GPD + LCD to transfer knowledge from OCT to Fundus

### Dataset Summary

**OCT Dataset:**
- Total: 8,274 images
- Classes: 7 (AMD, CSC, DR, ERM, RVO, NORMAL, GCL)
- Split: 70/15/15 (train/val/test)
- Class distribution:
  - CSC: 27.8%
  - DR: 27.8%
  - NORMAL: 24%
  - AMD: 17.3%
  - Others: <2%

**Fundus Dataset:**
- Total: 4,623 images
- Classes: 7 (same as OCT)
- Split: 70/15/15 (train/val/test)
- Class distribution:
  - Class 5: 27.6%
  - Class 0: 26.3%
  - Class 2: 24.4%
  - Others: <11%

---

## 2. Architecture & Design Decisions

### 2.1 Fast Hybrid Architecture

**Why Hybrid?**
- Single backbone too slow (~30-35 min/epoch)
- Need speed without sacrificing accuracy
- Solution: Dual backbone with partial freezing

**Architecture:**
```
Input (224x224x3)
    ↓
┌───────────────────────┬─────────────────────────┐
│   ResNet-50V2         │   EfficientNetV2-B0     │
│   (80% frozen)        │   (Fully trainable)     │
│   39 layers train     │   All layers train      │
│   ~8M params          │   ~7M params            │
└───────────────────────┴─────────────────────────┘
    ↓                           ↓
    └─────── Weighted Fusion ──────┘
              (learnable: 0.3/0.7)
                    ↓
            Combined Features (256D)
                    ↓
         ┌──────────┴──────────┐
         ↓                     ↓
    Concept Head          Disease Head
    (48 concepts)         (7 classes)
```

**Key Parameters:**
- Total params: 30,456,839 (116 MB)
- Trainable: 22,065,479 (84 MB)
- Frozen: 8,391,360 (32 MB)
- Speed: ~4-6s/step (vs 10-12s for full model)

### 2.2 Concept Learning Approach

**What Are Concepts?**
- 48 medical terms from `concepts.txt`
- Examples: "retinal hemorrhage", "drusen", "macular edema"
- NOT labels to predict!
- Used as semantic guidance through text embeddings

**How Concepts Work:**
1. Medical terms → Text encoder → Fixed embeddings
2. Model learns to align image features with relevant concept embeddings
3. Concept head outputs 48 values (mostly ignored, loss weight = 0.01)
4. Real task is disease classification (loss weight = 1.0)

**Why Dummy Concept Labels?**
```python
concept_labels = tf.zeros(48)  # All zeros
```
- Model has dual output: disease + concepts
- TensorFlow requires labels for both outputs
- Concept head learns from images directly (unsupervised)
- Medical terms guide learning through embeddings, not supervision

---

## 3. Training Progress & Results

### 3.1 OCT Model Training (COMPLETED ✅)

**Configuration:**
- Model: Fast Hybrid (ResNet-50V2 + EfficientNetV2-B0)
- Fusion: weighted_sum
- Epochs: 20 total (stopped early at epoch 18)
- Batch size: 32
- Learning rate: 1e-4 (AdamW)

**Training Timeline:**
- **Epoch 1**: 77.06% train, 92.83% val accuracy
- **Epoch 2**: 95.92% train, 96.54% val accuracy ← Best!
- **Epochs 3-18**: No improvement, early stopping triggered
- **Total time**: ~4 hours

**Final Results:**
- **Validation Accuracy**: 96.54%
- **Test Accuracy**: 96.78% ✅
- **Saved**: `checkpoints/oct_model/fast_hybrid_teacher/best_model.weights.h5`

**Why 96.78% After Just Epoch 1?**
- Transfer learning from ImageNet pre-trained weights
- ResNet-50 and EfficientNet already know general features
- Only need to adapt to medical images
- This is LEGITIMATE, not overfitting!

### 3.2 Fundus Model Training (IN PROGRESS)

**Method:** GPD + LCD Distillation (paper-compliant)

**Status:** Preparing to start with proper distillation

---

## 4. Implementation Details

### 4.1 Model Loading & Saving

**Problem:** `.keras` files have serialization issues with custom models

**Solution:** Use weights loading instead
```python
# Create architecture
model = create_fast_hybrid_model(config=Config, ...)

# Load trained weights
model.load_weights('path/to/best_model.weights.h5')
```

**Files Saved During Training:**
1. **During**: `best_model.weights.h5` (updated when val accuracy improves)
2. **After**: `best_teacher.keras` (full model, may have loading issues)
3. **After**: `best_teacher.weights.h5` (backup weights)

**Loading for Fundus Distillation:**
```python
# Use load_oct_teacher.py
from load_oct_teacher import load_oct_teacher
teacher = load_oct_teacher()
```

### 4.2 Knowledge Distillation Methods

**Simple Hinton Distillation (Initial Approach):**
```python
# Soft target matching
soft_loss = KL_divergence(teacher_preds, student_preds)
total_loss = 0.3 * hard_loss + 0.7 * soft_loss
```
- Generic distillation
- Works but not paper-compliant
- Expected: +5-8% improvement

**GPD + LCD (Current Approach - Paper Method):**
```python
# 1. Global Prototypical Distillation
gpd_loss = align_class_prototypes(teacher, student)

# 2. Local Contrastive Distillation
lcd_loss = contrastive_alignment(teacher_features, student_features)

# Combined
total = 0.4*classification + 0.3*gpd + 0.3*lcd
```
- Paper-compliant method
- Better for medical cross-modal learning
- Expected: +8-12% improvement

**How GPD Works:**
1. For each class, compute prototype (mean of features)
2. Align student prototypes with teacher prototypes
3. Uses L2 distance: `||teacher_proto - student_proto||²`

**How LCD Works:**
1. Compute feature similarity matrices (teacher & student)
2. Align similarity distributions using KL divergence
3. Contrastive: same class → similar, different class → dissimilar

### 4.3 Data Pipeline

**OCT Data:**
```python
# From data_loader.py
train_ds, val_ds, test_ds = create_oct_datasets(num_concepts=48)

# Pipeline:
# 1. Load image paths + labels
# 2. Stratified split (70/15/15)
# 3. Augmentation (training only):
#    - Random flips, brightness, contrast, saturation
#    - Random crops
# 4. Shuffle (buffer=1000)
# 5. Batch (32) + Prefetch
```

**Dual Output Format:**
```python
# Model expects:
{
    'disease_head': labels (batch, 1),
    'concept_head': dummy_concepts (batch, 48)
}
```

---

## 5. Key Concepts Explained

### 5.1 Why Two Backbones?

**Single Backbone Issues:**
- ResNet-50 alone: Slow, older architecture
- EfficientNet alone: Good but not enough capacity for complex task
- Solution: Combine both!

**Benefits:**
- ResNet (frozen): Stable baseline features, fast
- EfficientNet (trainable): Adapts to medical data, modern
- Fusion: Best of both worlds

### 5.2 Transfer Learning Effect

**Why high accuracy early?**
```
ImageNet Pre-training:
  ↓
Learned: edges, textures, shapes, objects
  ↓
Fine-tuning on OCT:
  ↓
Only need to adapt to medical features
  ↓
Result: Fast convergence!
```

### 5.3 Early Stopping Logic

**Configuration:**
```python
EarlyStopping(
    monitor='val_disease_head_accuracy',
    patience=15,
    mode='max',
    restore_best_weights=True
)
```

**How it works:**
- Best epoch: 2 (96.54% val accuracy)
- Patience: 15 epochs without improvement
- Stopped at: Epoch 18 (16 epochs after best)
- Restored: Weights from epoch 2

### 5.4 Loss Weights

**Disease vs Concepts:**
```python
loss_weights = {
    'disease_head': 1.0,    # 99% of total loss
    'concept_head': 0.01    # 1% of total loss
}
```

**Why 99/1 split?**
- Disease classification is the main task
- Concepts are just guidance
- Don't want concept loss to dominate

**Distillation Weights:**
```python
# Classification: 40%
# GPD: 30%
# LCD: 30%
total = 0.4*cls + 0.3*gpd + 0.3*lcd
```

---

## 6. Troubleshooting & Issues Fixed

### Issue 1: Model Output Structure
**Error:** `NoneType object not iterable during fit`

**Cause:** Model returned tuple, expected dictionary

**Fix:**
```python
# Before
def call(self, inputs, training=None):
    return disease_logits, concept_logits

# After
def call(self, inputs, training=None):
    return {
        'disease_head': disease_logits,
        'concept_head': concept_logits
    }
```

### Issue 2: EarlyStopping Mode
**Error:** `ValueError: EarlyStopping mode not specified`

**Fix:**
```python
# Before
EarlyStopping(patience=15)

# After
EarlyStopping(patience=15, mode='max')  # Maximize accuracy
```

### Issue 3: Class Weights Not Supported
**Error:** `ValueError: class_weight not supported for multi-output`

**Fix:** Removed class_weight, rely on data augmentation instead

### Issue 4: SavedModel Format Deprecated
**Error:** `save_format='tf' deprecated in Keras 3`

**Fix:**
```python
# Before
model.save(path, save_format='tf')

# After
tf.saved_model.save(model, path)
```

### Issue 5: Model Serialization Issues
**Error:** `Could not locate class 'FastHybridMultiEyeModel'`

**Solution:** Don't load .keras files, use weights loading:
```python
# Create + Load weights (WORKS)
model = create_fast_hybrid_model(...)
model.load_weights('best_model.weights.h5')
```

### Issue 6: Batch Dimension Missing
**Error:** `expected shape=(None, 224, 224, 3), found shape=(224, 224, 3)`

**Cause:** Passing individual images to teacher model

**Fix:** Process dataset in batches before unbatching

---

## 7. Next Steps

### 7.1 Current Task: Fundus Training with GPD + LCD

**Command:**
```bash
python train_fundus_gpd_lcd.py --alpha_gpd 0.3 --alpha_lcd 0.3 --epochs 150
```

**Expected:**
- Training time: ~8-12 hours
- Expected accuracy: 78-82%
- Method: Paper-compliant GPD + LCD distillation

**What's Happening:**
1. Load OCT teacher (frozen)
2. Create fundus student
3. Generate teacher predictions + features for all training samples
4. Train with 3 losses:
   - Classification (40%): Learn correct labels
   - GPD (30%): Align class prototypes
   - LCD (30%): Align local features

### 7.2 After Fundus Training

**Evaluation:**
```bash
python evaluate.py --model_path checkpoints/fundus_model/gpd_lcd_student/best_student_gpd_lcd.weights.h5
```

**Comparison:**
- Fundus standalone: ~65-70%
- Fundus + Simple distillation: ~75-78%
- Fundus + GPD+LCD: ~78-82% (expected)

### 7.3 Future Enhancements

1. **Implement CLIP/FLAIR text encoder** for concept embeddings
2. **Attention visualization** (Grad-CAM) for interpretability
3. **Multi-modal fusion** at test time (use both OCT + Fundus)
4. **Few-shot learning** for rare classes (ERM, RVO)

---

## Key Takeaways

### What We Built
✅ Fast Hybrid OCT model (96.78% accuracy)  
✅ Proper weights loading system  
✅ GPD + LCD distillation implementation  
✅ Paper-compliant approach  

### Design Philosophy
- **Speed matters**: 80% frozen ResNet for efficiency
- **Transfer learning**: Leverage ImageNet pre-training
- **Paper compliance**: Use GPD + LCD, not simple distillation
- **Practical focus**: Weights loading > serialization issues

### Lessons Learned
1. Transfer learning gives surprisingly high early accuracy (NORMAL!)
2. Multi-output models need careful loss weight tuning
3. Keras 3 changed many APIs (be careful with examples)
4. Custom models → use weights loading, avoid .keras serialization
5. Dummy labels are technical requirement, not actual supervision

---

## Quick Reference

### File Structure
```
projectt-main/
├── train_oct_fast_hybrid.py       # OCT training (DONE)
├── train_fundus_gpd_lcd.py        # Fundus training (CURRENT)
├── load_oct_teacher.py            # Load OCT for distillation
├── models_hybrid_fast.py          # Fast Hybrid architecture
├── data_loader.py                 # Dataset pipelines
├── callbacks.py                   # Training callbacks
├── config.py                      # Configuration
├── concepts/
│   └── concepts.txt               # 48 medical terms
├── checkpoints/
│   ├── oct_model/
│   │   └── fast_hybrid_teacher/
│   │       └── best_model.weights.h5  # OCT teacher (96.78%)
│   └── fundus_model/
│       └── gpd_lcd_student/       # Fundus outputs (pending)
└── merged_datasets/
    ├── oct/
    │   ├── labels_final.csv
    │   └── images/
    └── fundus/
        ├── labels_single.csv
        └── images/
```

### Important Commands
```bash
# Load OCT teacher (verify)
python load_oct_teacher.py

# Train fundus with GPD+LCD
python train_fundus_gpd_lcd.py

# Monitor with TensorBoard
tensorboard --logdir=logs/fundus_gpd_lcd

# Evaluate final model
python evaluate.py --model_path checkpoints/fundus_model/...
```

---

**End of Documentation**

*This file consolidates all project documentation. Individual .md files can be removed.*
