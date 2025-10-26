# MultiEYE TensorFlow Implementation

TensorFlow/Keras implementation of the MultiEYE paper with **optimized training** using cross-modality knowledge distillation (OCT → Fundus).

## 🚀 Quick Start

**→ For complete documentation, see [`COMPLETE_TRAINING_GUIDE.md`](COMPLETE_TRAINING_GUIDE.md)**

### Prerequisites
```bash
pip install -r requirements.txt
```

### Fast Training (Recommended)
```bash
# 1. Train OCT teacher model (if not already done)
python train_oct_fast_hybrid.py

# 2. Train fundus student with pre-computed features (~60 hours on RTX 3060)
python train_fundus_FAST_PRECOMPUTED.py
```

**Expected Results:**
- Fundus model: ~76-80% validation accuracy
- Training time: ~60 hours (RTX 3060) or ~8-12 hours (RTX 4090/V100)

---

## 📁 Project Structure

### Core Training Files
- **`train_fundus_FAST_PRECOMPUTED.py`** ⭐ - Main training script (production)
- **`train_fundus_ROBUST_GPD_LCD.py`** - Backup training without pre-computation
- **`train_oct_fast_hybrid.py`** - OCT teacher model training
- **`train_oct_for_distillation.py`** - Alternative OCT teacher training

### Architecture & Data
- **`models_hybrid_fast.py`** - Fast hybrid model (ResNet50V2 + EfficientNetV2-B0)
- **`data_loader.py`** - Optimized data pipeline
- **`config.py`** - Configuration settings

### Utilities
- `evaluate.py` - Model evaluation
- `callbacks.py` - Custom training callbacks
- `generate_concepts_gemini.py` - Concept generation
- `verify_setup.py` - Environment verification
- `compare_strategies.py` - Strategy comparison

---

## 🎯 Key Features

### Architecture
- **Dual Backbone**: ResNet-50V2 (80% frozen) + EfficientNetV2-B0 (fully trainable)
- **Concept Bottleneck**: 16 interpretable medical concepts
- **Parameters**: 30.4M total, 22M trainable

### Optimizations
- ✅ **Pre-computed Teacher Features** - Computes OCT features once (saves 60% time)
- ✅ **Vectorized GPD Loss** - Matrix operations replace class-wise loops (2-3× faster)
- ✅ **Optimized LCD Loss** - Single matrix multiply (2× faster)
- ✅ **Reduced Concepts** - 48→16 concepts (3× faster, minimal accuracy loss)
- ✅ **Gradient Clipping** - Prevents explosion
- ✅ **Error Recovery** - Skips bad batches instead of crashing

### Knowledge Distillation
- **GPD (Global Prototypical Distillation)**: Aligns class prototypes
- **LCD (Local Contrastive Distillation)**: Aligns local feature relationships
- **Loss Weights**: 40% classification, 30% GPD, 30% LCD

---

## 📊 Dataset Structure

```
projectt-main/
├── merged_datasets/
│   ├── fundus/
│   │   ├── images/          # 4,623 fundus images
│   │   └── labels.csv       # 7 disease classes
│   └── oct/
│       ├── images/          # 83,484 OCT images
│       └── labels.csv       # 4 classes
├── checkpoints/
│   ├── fundus_model/        # Student model weights
│   └── oct_model/           # Teacher model weights
└── concepts/
    └── concepts.txt         # 16 medical concepts
```

**Dataset Format (CSV):**
- `image_path`: Relative path to image
- `label`: Integer class label
- `split`: train/val/test

---

## 🔧 Configuration

Edit `config.py` for settings:

```python
FUNDUS_IMG_SIZE = (224, 224, 3)
OCT_IMG_SIZE = (224, 224, 3)
BATCH_SIZE = 32
NUM_CONCEPTS = 16
LEARNING_RATE = 1e-4

# Loss weights
ALPHA_DISTILL = 0.3  # GPD weight
BETA_DISTILL = 0.3   # LCD weight
```

---

## 📈 Performance Benchmarks

| Hardware | Time/Batch | Total Time | Cost |
|----------|-----------|------------|------|
| RTX 3060 (12GB) | 130s | ~60 hours | ✅ Tested |
| RTX 4090 (24GB) | 25-35s | 8-12 hours | Estimated |
| V100 (32GB) | 20-30s | 8-11 hours | Estimated |

---

## 🛠️ Training Options

### Option 1: Fast Pre-computed (Recommended)
```bash
python train_fundus_FAST_PRECOMPUTED.py
```
- Pre-computes teacher features once
- Fastest training (~60 hrs on RTX 3060)
- Best for production

### Option 2: Robust Live Computation
```bash
python train_fundus_ROBUST_GPD_LCD.py
```
- Computes teacher features live
- Slower but more flexible
- Good for experimentation

---

## 📖 Documentation

- **[COMPLETE_TRAINING_GUIDE.md](COMPLETE_TRAINING_GUIDE.md)** - Comprehensive guide (600+ lines)
- **[START_HERE.md](START_HERE.md)** - Project overview
- **[METHODOLOGY_DETAILED.md](METHODOLOGY_DETAILED.md)** - Scientific methodology
- **[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)** - Project details
- **[CLOUD_GPU_SETUP.md](CLOUD_GPU_SETUP.md)** - Cloud GPU setup

---

## 🐛 Troubleshooting

### Common Issues

**Training stuck/infinite loops:**
- ✅ Fixed: Removed `dataset.repeat()`, added batch limits

**Out of memory:**
- Reduce batch size in `config.py`
- Use gradient accumulation

**Loss exploding:**
- ✅ Fixed: Gradient clipping at norm 1.0

**Mixed precision errors:**
- ✅ Fixed: Disabled mixed precision, use float32

See [`COMPLETE_TRAINING_GUIDE.md`](COMPLETE_TRAINING_GUIDE.md) Section 8 for detailed troubleshooting.

---

## 📝 Citation

```bibtex
@article{wang2024multieye,
  title={MultiEYE: Dataset and Benchmark for OCT-Enhanced Retinal Disease Recognition from Fundus Images},
  author={Wang, Lehan and Qi, Chongchong and Ou, Chubin and An, Lin and Jin, Mei and Kong, Xiangbin and Li, Xiaomeng},
  journal={arXiv preprint arXiv:2412.09402},
  year={2024}
}
```

---

## 🤝 Contributing

This is an optimized research implementation. For questions or issues:
1. Check [`COMPLETE_TRAINING_GUIDE.md`](COMPLETE_TRAINING_GUIDE.md)
2. Review troubleshooting section
3. Open an issue with training logs

---

## 📄 License

Research use only. See original MultiEYE paper for dataset licensing.
