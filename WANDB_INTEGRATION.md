# WandB Integration - Now Added! 📊

## ✅ **WandB is NOW integrated into your training!**

I've added safe WandB tracking to `train_fundus_FAST_PRECOMPUTED.py` that:
- ✅ Works on Kaggle (offline mode by default)
- ✅ Works locally (with API key)
- ✅ **Never crashes** if WandB not available
- ✅ Auto-resumes across Kaggle session disconnects
- ✅ Logs all metrics automatically

---

## 🎯 **What Gets Tracked:**

### Per Epoch:
- Training loss & accuracy
- Validation loss & accuracy  
- Epoch time
- Learning rate

### Final Results:
- Test loss & accuracy
- Total training time
- Best validation accuracy

### Config:
- Batch size, learning rate, epochs
- Model architecture
- Loss weights (alpha_gpd, alpha_lcd)
- Number of concepts

---

## 🚀 **How to Use:**

### **Option 1: Offline Mode (Kaggle Default)** - No Setup Needed!

Just run as normal:
```bash
python train_fundus_FAST_PRECOMPUTED.py
```

Output:
```
📊 WandB: Offline mode (logs saved locally)
✅ WandB initialized
```

Logs are saved to `wandb/` folder - download with your model!

---

### **Option 2: Online Mode (Live Tracking)**

**A. Get WandB API Key:**
1. Go to https://wandb.ai/
2. Sign up (free)
3. Settings → API keys → Copy your key

**B. On Local Machine:**
```bash
# Set environment variable
export WANDB_API_KEY="your-key-here"

# Or add to your shell config (~/.bashrc or ~/.zshrc)
echo 'export WANDB_API_KEY="your-key-here"' >> ~/.bashrc

# Run training
python train_fundus_FAST_PRECOMPUTED.py
```

**C. On Kaggle:**
```python
# In notebook cell BEFORE training:
import os
os.environ['WANDB_API_KEY'] = "your-key-here"  # Your actual key

# Or use Kaggle secrets (better):
# Settings → Add-ons → Secrets → Add WANDB_API_KEY
from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()
os.environ['WANDB_API_KEY'] = secrets.get_secret("WANDB_API_KEY")

# Then run training
!python train_fundus_FAST_PRECOMPUTED.py
```

---

## 📈 **View Your Experiments:**

### **Offline Mode:**
After training completes, upload logs manually:
```bash
# Sync offline runs to cloud
wandb sync wandb/offline-run-XXXXX/
```

Then view at: https://wandb.ai/your-username/multieye-fundus

### **Online Mode:**
Just go to https://wandb.ai/your-username/multieye-fundus during training!

**You'll see:**
- 📊 Real-time loss/accuracy curves
- ⏱️ Training progress
- 📱 Monitor from phone/anywhere
- 🔄 Compare multiple runs
- 📥 Download logs/charts

---

## 🎨 **What the Dashboard Looks Like:**

### **Charts Tab:**
```
Train Loss  ───────╮
                   │ Both plotted together
Val Loss    ───────╯

Train Accuracy ────╮
                   │ Side by side
Val Accuracy   ────╯

Epoch Time ──────── Shows if training is slowing down
```

### **Config Tab:**
```
batch_size: 32
learning_rate: 0.0001
epochs: 150
architecture: ResNet50V2+EfficientNetV2-B0
alpha_gpd: 0.3
alpha_lcd: 0.3
```

### **System Tab:**
```
GPU: P100
GPU Memory: 12GB
Python: 3.10
TensorFlow: 2.15.0
```

---

## 💡 **Why WandB is Useful:**

### **1. Compare Experiments (December)**
When you add your proposed changes in December:
```
Run 1: Baseline (current)    → 76% accuracy
Run 2: Your improvements      → ??% accuracy
```

WandB shows them side-by-side!

### **2. Monitor from Anywhere**
Training on Kaggle? Check progress from your phone during the 18-hour run!

### **3. Share Results**
Generate shareable links for your advisor/team:
```
https://wandb.ai/your-username/multieye-fundus/runs/abc123
```

### **4. Automatic Logging**
No manual CSV writing - everything is automatic!

---

## 🐛 **Troubleshooting:**

### **"WandB not installed"**
```bash
pip install wandb
```

### **"Not logged in" error**
Set API key:
```bash
export WANDB_API_KEY="your-key"
# Or run: wandb login
```

### **Want to disable WandB?**
```bash
# Option 1: Uninstall
pip uninstall wandb

# Option 2: Disable
export WANDB_MODE=disabled

# Option 3: Offline
export WANDB_MODE=offline
```

Code will still work - WandB integration is **safe and optional**!

---

## 📋 **Quick Reference:**

| Mode | Setup | Logs Location | Internet Needed |
|------|-------|---------------|-----------------|
| **Offline** | None (default) | `wandb/` folder | No |
| **Online** | API key | WandB cloud | Yes (minimal) |
| **Disabled** | Uninstall/env var | None | No |

---

## 🎯 **Recommended Workflow:**

### **First Run (Now):**
- Use **offline mode** (default)
- Train on Kaggle
- Logs saved automatically

### **December (Experiments):**
- Sign up for WandB (free)
- Use **online mode** (set API key)
- Run baseline again + your improvements
- Compare side-by-side in WandB dashboard!

---

## ✅ **Summary:**

**What changed:**
- ✅ WandB integrated into `train_fundus_FAST_PRECOMPUTED.py`
- ✅ Safe fallback (never crashes)
- ✅ Offline mode by default (Kaggle-friendly)
- ✅ Auto-resume on session disconnect
- ✅ Logs all metrics automatically

**What you need to do:**
- **Nothing!** It works automatically in offline mode
- (Optional) Set API key for online mode

**Benefits:**
- 📊 Beautiful visualizations
- 🔄 Compare experiments
- 📱 Monitor remotely
- 💾 Automatic logging
- **Cost: $0 (free tier is plenty)**

---

Your training will now show:
```
📊 WandB: Offline mode (logs saved locally)
  ✅ WandB initialized

[Training progress...]

  ✅ WandB logs saved
```

**No extra work needed - just run and enjoy the tracking!** 🚀
