# Google Colab Setup Guide

## 🚀 How to Run Your Project on Google Colab

Google Colab provides FREE GPU access (Tesla T4) and paid options for faster GPUs (V100/A100).

---

## 📋 **Prerequisites**

- Google account
- Project uploaded to GitHub (or Google Drive)
- WandB API key (from `.env` file)

---

## 🎯 **Best Method: Upload via GitHub (Recommended)**

### **Step 1: Push Your Project to GitHub**

1. **Initialize Git (if not already done):**
```bash
git init
git add .
git commit -m "Initial commit - Multi-EYE fundus training"
```

2. **Create a new repository on GitHub:**
   - Go to https://github.com/new
   - Name: `multieye-fundus-training` (or your choice)
   - Make it **Private** (to protect your API keys in `.env`)
   - Don't initialize with README (you already have one)

3. **Push to GitHub:**
```bash
git remote add origin https://github.com/YOUR-USERNAME/multieye-fundus-training.git
git branch -M main
git push -u origin main
```

**Important:** `.env` file won't be uploaded (protected by `.gitignore`) ✅

---

### **Step 2: Create Colab Notebook**

1. Go to https://colab.research.google.com/
2. Click **File → New notebook**
3. Save as: `train_fundus_colab.ipynb`

---

### **Step 3: Setup Code in Colab Notebook**

**Cell 1: Check GPU and Clone Repository**
```python
# Check GPU
!nvidia-smi

# Clone your repository
!git clone https://github.com/YOUR-USERNAME/multieye-fundus-training.git
%cd multieye-fundus-training
```

**Cell 2: Install Dependencies**
```python
# Install required packages
!pip install -q tensorflow==2.15.0
!pip install -q wandb
!pip install -q python-dotenv

# Verify installation
import tensorflow as tf
print(f"✅ TensorFlow: {tf.__version__}")
print(f"✅ GPU Available: {tf.config.list_physical_devices('GPU')}")
```

**Cell 3: Upload Dataset to Google Drive (One-time Setup)**

**Option A: Manual Upload**
1. Upload your `merged_datasets/` folder to Google Drive
2. Path: `My Drive/multieye-datasets/merged_datasets/`

**Option B: From Colab (if dataset is on your computer)**
```python
from google.colab import drive
drive.mount('/content/drive')

# You'll need to upload datasets manually to Drive first
```

**Cell 4: Link Dataset from Google Drive**
```python
from google.colab import drive
drive.mount('/content/drive')

# Create symbolic link to your dataset
!ln -s "/content/drive/My Drive/multieye-datasets/merged_datasets" merged_datasets
!ls -la merged_datasets/
```

**Cell 5: Set WandB API Key (Secure Method)**
```python
# Add your WandB API key to Colab Secrets
from google.colab import userdata
import os

# Method 1: Use Colab Secrets (RECOMMENDED)
# Go to: 🔑 icon on left sidebar → Add new secret
# Name: WANDB_API_KEY
# Value: [paste your key from .env file]

try:
    os.environ['WANDB_API_KEY'] = userdata.get('WANDB_API_KEY')
    print("✅ WandB API key loaded from secrets")
except:
    print("⚠️ Add WANDB_API_KEY to Colab secrets")
    # Fallback: Manual input (less secure)
    # os.environ['WANDB_API_KEY'] = "paste-your-key-here"
```

**Cell 6: Download OCT Teacher Checkpoint**

Your OCT checkpoint is 286 MB - too large for GitHub. Upload to Google Drive:

```python
# Download OCT teacher from Google Drive
!mkdir -p checkpoints/oct_model/fast_hybrid_teacher

# Option 1: If you uploaded to Drive
!cp "/content/drive/My Drive/multieye-checkpoints/fast_hybrid_teacher/best_model.weights.h5" \
   checkpoints/oct_model/fast_hybrid_teacher/

# Option 2: Download from cloud storage (if you uploaded there)
# !wget "https://your-storage-url/best_model.weights.h5" \
#   -O checkpoints/oct_model/fast_hybrid_teacher/best_model.weights.h5

# Verify
!ls -lh checkpoints/oct_model/fast_hybrid_teacher/
```

**Cell 7: Start Training**
```python
# Run training
!python train_fundus_FAST_PRECOMPUTED.py
```

---

## 🎮 **Alternative Method: Upload via Google Drive**

### **Step 1: Upload Project to Google Drive**

1. Zip your project (exclude large files):
```bash
# On your computer
# Manually zip the project, excluding:
# - merged_datasets/ (upload separately)
# - checkpoints/ (upload separately)
# - wandb/
# - __pycache__/
```

2. Upload zip to Google Drive

### **Step 2: Extract in Colab**
```python
from google.colab import drive
drive.mount('/content/drive')

# Extract project
!unzip "/content/drive/My Drive/projectt-main.zip" -d /content/
%cd /content/projectt-main

# Continue with steps 2-7 from above
```

---

## 💰 **GPU Options in Colab**

### **Free Tier:**
- GPU: Tesla T4 (16GB VRAM)
- RAM: ~12GB
- Time limit: ~12 hours
- **Expected training time:** ~40-50 hours (will need multiple sessions)

### **Colab Pro ($10/month):**
- GPU: Tesla T4 / V100 (16-32GB VRAM)
- RAM: ~25GB
- Time limit: ~24 hours
- Priority access
- **Expected training time:** ~25-35 hours (2-3 sessions)

### **Colab Pro+ ($50/month):**
- GPU: V100 / A100 (40GB VRAM)
- RAM: ~52GB
- Time limit: ~24 hours
- Background execution
- **Expected training time:** ~8-15 hours (1-2 sessions)

---

## 📊 **Monitoring Training**

**WandB Dashboard:**
- Your training logs will appear at https://wandb.ai/
- Monitor in real-time
- View loss curves, accuracy, etc.

**Colab Output:**
- Training progress shown in notebook
- Batch/epoch updates

---

## 💾 **Saving Checkpoints**

**Auto-save to Google Drive during training:**

Add this to your Colab notebook BEFORE training:

```python
# Create checkpoint directory in Drive
!mkdir -p "/content/drive/My Drive/multieye-checkpoints/fundus_model"

# Modify checkpoint path in training script
# (or create symbolic link)
!ln -s "/content/drive/My Drive/multieye-checkpoints" checkpoints

# Now checkpoints will save to Drive automatically!
```

---

## ⚠️ **Important Notes**

### **Session Timeouts:**
- Free tier disconnects after ~12 hours idle
- Save checkpoints regularly
- Use WandB to track progress across sessions

### **Resume Training:**
If session disconnects, your checkpoint will be in Google Drive:

```python
# In new session, training will automatically resume from last checkpoint
!python train_fundus_FAST_PRECOMPUTED.py
```

### **Dataset Size:**
- Your dataset needs to be accessible each session
- Keep it in Google Drive for persistence
- Mount Drive at start of each session

---

## 🔧 **Optimizations for Colab**

### **Reduce Memory Usage:**
```python
# In your notebook, before training:
import os
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
```

### **Enable Mixed Precision (if GPU supports it):**
Already disabled in your code (for stability), but if you want to try:
```python
# Uncomment in train_fundus_FAST_PRECOMPUTED.py line 36-37
```

---

## 📝 **Complete Colab Notebook Template**

Save this as `train_fundus_colab.ipynb`:

```python
# ==========================================
# Cell 1: Setup Environment
# ==========================================
!nvidia-smi
!git clone https://github.com/YOUR-USERNAME/multieye-fundus-training.git
%cd multieye-fundus-training

# ==========================================
# Cell 2: Install Dependencies
# ==========================================
!pip install -q tensorflow==2.15.0 wandb python-dotenv
import tensorflow as tf
print(f"✅ TensorFlow: {tf.__version__}")
print(f"✅ GPUs: {tf.config.list_physical_devices('GPU')}")

# ==========================================
# Cell 3: Mount Google Drive
# ==========================================
from google.colab import drive
drive.mount('/content/drive')

# ==========================================
# Cell 4: Link Datasets and Checkpoints
# ==========================================
!ln -s "/content/drive/My Drive/multieye-datasets/merged_datasets" merged_datasets
!ln -s "/content/drive/My Drive/multieye-checkpoints" checkpoints
!ls -la

# ==========================================
# Cell 5: Set WandB API Key
# ==========================================
from google.colab import userdata
import os
os.environ['WANDB_API_KEY'] = userdata.get('WANDB_API_KEY')
print("✅ WandB configured")

# ==========================================
# Cell 6: Start Training
# ==========================================
!python train_fundus_FAST_PRECOMPUTED.py
```

---

## ✅ **Quick Start Checklist**

- [ ] Push project to GitHub (`.env` will be excluded)
- [ ] Upload datasets to Google Drive: `My Drive/multieye-datasets/merged_datasets/`
- [ ] Upload OCT checkpoint to Drive: `My Drive/multieye-checkpoints/oct_model/fast_hybrid_teacher/`
- [ ] Create new Colab notebook
- [ ] Add WandB API key to Colab Secrets (🔑 icon)
- [ ] Run setup cells (1-5)
- [ ] Start training (cell 6)
- [ ] Monitor at https://wandb.ai/

---

## 🚀 **You're Ready!**

Your training will now run on Google Colab's GPU. Checkpoints will save to Google Drive, so you can resume if disconnected.

**Expected Time on Colab:**
- Free (T4): ~40-50 hours
- Pro (V100): ~25-35 hours  
- Pro+ (A100): ~8-15 hours

Good luck! 🎉
