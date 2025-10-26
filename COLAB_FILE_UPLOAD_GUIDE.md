# How to Add Git-Ignored Files to Google Colab

These files are excluded from GitHub but needed for training. Here's how to get them into Colab:

---

## 📁 **Files You Need to Handle**

| File/Folder | Size | Method | Priority |
|-------------|------|--------|----------|
| `.env` (API key) | ~300 bytes | Colab Secrets | 🔴 CRITICAL |
| Datasets (images) | ~GBs | Google Drive | 🔴 CRITICAL |
| OCT Checkpoint | 286 MB | Google Drive | 🔴 CRITICAL |
| WandB logs | N/A | Auto-generated | ⚪ Skip (recreated) |
| Python cache | N/A | Auto-generated | ⚪ Skip (recreated) |

---

## 🔐 **1. API Keys (.env file) - Use Colab Secrets**

### **Step-by-Step:**

**On Google Colab:**
1. Open your Colab notebook
2. Click the **🔑 (Key) icon** in left sidebar
3. Click **"Add new secret"**
4. Enter:
   - **Name:** `WANDB_API_KEY`
   - **Value:** `b533146d66921ce5d8b849610b68dc455ca1880b` (from your `.env` file)
5. Enable notebook access toggle

**In Your Notebook Code:**
```python
from google.colab import userdata
import os

# Get API key from Colab Secrets
os.environ['WANDB_API_KEY'] = userdata.get('WANDB_API_KEY')
print("✅ WandB API key loaded securely")
```

**Why this method?**
- ✅ Secure (not visible in notebook)
- ✅ No manual file upload needed
- ✅ Persists across sessions
- ✅ Best practice for secrets

---

## 📊 **2. Datasets (Large Images) - Use Google Drive**

### **Method A: Upload to Google Drive (RECOMMENDED)**

**One-Time Setup:**

1. **On Your Computer:**
   - Compress your datasets (optional, speeds up upload):
     ```bash
     # Optional: Zip to speed up upload
     tar -czf fundus_dataset.tar.gz merged_datasets/fundus/
     tar -czf oct_dataset.tar.gz merged_datasets/oct/
     ```

2. **Upload to Google Drive:**
   - Go to https://drive.google.com
   - Create folder: `My Drive/multieye-datasets/`
   - Upload your `merged_datasets/` folder (or zipped files)
   - Structure should be:
     ```
     My Drive/
       └── multieye-datasets/
           └── merged_datasets/
               ├── fundus/
               │   ├── images/
               │   └── labels.csv
               └── oct/
                   ├── images/
                   └── labels.csv
     ```

3. **In Your Colab Notebook:**
   ```python
   from google.colab import drive
   
   # Mount Google Drive
   drive.mount('/content/drive')
   
   # Method 1: Symbolic link (Fast, recommended)
   !ln -s "/content/drive/My Drive/multieye-datasets/merged_datasets" merged_datasets
   
   # Verify
   !ls -la merged_datasets/fundus/
   !ls -la merged_datasets/oct/
   
   # Method 2: Copy to Colab instance (Slower, uses more space)
   # !cp -r "/content/drive/My Drive/multieye-datasets/merged_datasets" .
   ```

**Advantages:**
- ✅ Only upload once
- ✅ Reuse across multiple Colab sessions
- ✅ No need to re-upload every time
- ✅ Can access from any Colab notebook

**Expected Upload Time:**
- On 10 Mbps: ~2-4 hours for GBs of images
- On 50 Mbps: ~30-60 minutes
- On 100 Mbps: ~15-30 minutes

---

### **Method B: Upload Directly to Colab (NOT Recommended)**

Only use if you have small datasets or can't use Drive:

```python
from google.colab import files
import zipfile

# Upload zip file manually
print("Click 'Choose Files' and select your dataset zip...")
uploaded = files.upload()

# Extract
!unzip fundus_dataset.zip -d merged_datasets/
```

**Disadvantages:**
- ❌ Must re-upload every session
- ❌ Slower (browser upload)
- ❌ Session timeout risk during upload

---

## 🤖 **3. OCT Checkpoint (286 MB) - Use Google Drive**

### **Step-by-Step:**

**One-Time Setup:**

1. **Upload to Google Drive:**
   - Create folder: `My Drive/multieye-checkpoints/oct_model/fast_hybrid_teacher/`
   - Upload file: `best_model.weights.h5` (286 MB)

2. **In Your Colab Notebook:**
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   
   # Create checkpoint directory
   !mkdir -p checkpoints/oct_model/fast_hybrid_teacher
   
   # Method 1: Symbolic link (saves space)
   !ln -s "/content/drive/My Drive/multieye-checkpoints/oct_model/fast_hybrid_teacher" \
          checkpoints/oct_model/fast_hybrid_teacher
   
   # Method 2: Copy file (if you need local copy)
   !cp "/content/drive/My Drive/multieye-checkpoints/oct_model/fast_hybrid_teacher/best_model.weights.h5" \
       checkpoints/oct_model/fast_hybrid_teacher/
   
   # Verify
   !ls -lh checkpoints/oct_model/fast_hybrid_teacher/
   ```

---

## 📝 **4. WandB Logs - Skip (Auto-Generated)**

**You don't need to upload these!**

Reason: WandB logs are generated during training and synced to cloud automatically.

- Old local logs: Not needed
- New logs: Created fresh in each Colab session
- Cloud logs: Already at https://wandb.ai/

**In Colab:**
```python
# WandB will create new logs automatically
# No need to upload old ones
```

---

## 🐍 **5. Python Cache - Skip (Auto-Generated)**

**You don't need to upload these!**

Reason: `__pycache__/` folders are regenerated automatically when you import Python modules.

- Old cache: Not needed
- New cache: Created automatically in Colab

---

## 📋 **Complete Colab Setup Template**

Here's the complete setup for your Colab notebook:

```python
# ==========================================
# CELL 1: Clone Repository from GitHub
# ==========================================
!git clone https://github.com/YOUR-USERNAME/multieye-fundus-training.git
%cd multieye-fundus-training

# ==========================================
# CELL 2: Install Dependencies
# ==========================================
!pip install -q tensorflow==2.15.0 wandb python-dotenv

# ==========================================
# CELL 3: Setup API Keys (Colab Secrets)
# ==========================================
from google.colab import userdata
import os

os.environ['WANDB_API_KEY'] = userdata.get('WANDB_API_KEY')
print("✅ WandB API key configured")

# ==========================================
# CELL 4: Mount Google Drive & Link Files
# ==========================================
from google.colab import drive
drive.mount('/content/drive')

# Link datasets (symlink - fast, no copy)
!ln -s "/content/drive/My Drive/multieye-datasets/merged_datasets" merged_datasets

# Link OCT checkpoint
!mkdir -p checkpoints/oct_model
!ln -s "/content/drive/My Drive/multieye-checkpoints/oct_model/fast_hybrid_teacher" \
       checkpoints/oct_model/fast_hybrid_teacher

# Verify everything is linked
print("\n✅ Checking datasets:")
!ls -la merged_datasets/
!ls -la merged_datasets/fundus/ | head -5
!ls -la merged_datasets/oct/ | head -5

print("\n✅ Checking OCT checkpoint:")
!ls -lh checkpoints/oct_model/fast_hybrid_teacher/

# ==========================================
# CELL 5: Setup Checkpoint Saving to Drive
# ==========================================
# Create directory for fundus checkpoints (will save to Drive)
!mkdir -p "/content/drive/My Drive/multieye-checkpoints/fundus_model"
!ln -s "/content/drive/My Drive/multieye-checkpoints/fundus_model" \
       checkpoints/fundus_model

print("✅ Checkpoints will save to Google Drive automatically")

# ==========================================
# CELL 6: Verify GPU
# ==========================================
import tensorflow as tf
print(f"TensorFlow: {tf.__version__}")
print(f"GPUs: {tf.config.list_physical_devices('GPU')}")
!nvidia-smi

# ==========================================
# CELL 7: Start Training
# ==========================================
!python train_fundus_FAST_PRECOMPUTED.py
```

---

## 🚀 **Quick Setup Checklist**

### **Before Opening Colab:**
- [ ] Upload datasets to Drive: `My Drive/multieye-datasets/merged_datasets/`
- [ ] Upload OCT checkpoint to Drive: `My Drive/multieye-checkpoints/oct_model/fast_hybrid_teacher/best_model.weights.h5`
- [ ] Push code to GitHub: `git push`

### **In Colab Notebook:**
- [ ] Add WandB API key to Secrets (🔑 icon → Add: `WANDB_API_KEY`)
- [ ] Clone repository from GitHub
- [ ] Mount Google Drive
- [ ] Create symbolic links to datasets & checkpoints
- [ ] Start training

### **During Training:**
- [ ] Monitor at https://wandb.ai/
- [ ] Checkpoints auto-save to Google Drive
- [ ] Keep browser tab open (or use Colab Pro for background execution)

---

## 📦 **File Sizes & Upload Estimates**

| Item | Size | Drive Upload Time (50 Mbps) |
|------|------|--------------------------|
| Fundus dataset | ~2-4 GB | 10-20 minutes |
| OCT dataset | ~4-8 GB | 15-30 minutes |
| OCT checkpoint | 286 MB | ~1 minute |
| **Total** | ~6-12 GB | **~30-60 minutes** |

**One-time upload to Drive = Reuse forever across Colab sessions! ✅**

---

## 💡 **Pro Tips**

### **Tip 1: Use Symbolic Links (Not Copy)**
```python
# ✅ GOOD: Symbolic link (fast, no space used)
!ln -s "/content/drive/My Drive/data" data

# ❌ AVOID: Copy (slow, uses Colab disk space)
!cp -r "/content/drive/My Drive/data" data
```

### **Tip 2: Verify Links Before Training**
```python
# Check if files are accessible
!ls -la merged_datasets/fundus/images/ | head -5
!ls -lh checkpoints/oct_model/fast_hybrid_teacher/best_model.weights.h5
```

### **Tip 3: Save Checkpoints to Drive**
Your training script already saves to `checkpoints/`, so if you link it to Drive, checkpoints persist!

### **Tip 4: Monitor Drive Quota**
- Free tier: 15 GB
- Check usage: https://drive.google.com/quota

---

## ✅ **Summary**

| File Type | Method | Upload Once? | Persists? |
|-----------|--------|--------------|-----------|
| API Keys | Colab Secrets | ✅ Yes | ✅ Yes |
| Datasets | Google Drive | ✅ Yes | ✅ Yes |
| Checkpoints (OCT) | Google Drive | ✅ Yes | ✅ Yes |
| Checkpoints (Fundus) | Auto-save to Drive | N/A | ✅ Yes |
| Code | GitHub | ✅ Yes | ✅ Yes |
| WandB Logs | Auto-generated | N/A | ☁️ Cloud |
| Python Cache | Auto-generated | N/A | ⚪ Local only |

**Result:** Upload datasets & checkpoint ONCE to Drive → Reuse forever! 🎉

---

## 🎯 **Ready to Start?**

1. Upload to Drive (one-time): ~30-60 minutes
2. Setup Colab notebook: ~5 minutes
3. Start training: One command!

Good luck! 🚀
