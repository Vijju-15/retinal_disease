# Git Workflow Guide - Push to GitHub

## Step 1: Run Cleanup Script

**On Windows (PowerShell):**
```powershell
# Run from project root directory
.\cleanup.ps1
```

**On Linux/Mac (Bash):**
```bash
# Make executable first
chmod +x cleanup.sh

# Run cleanup
./cleanup.sh
```

This will:
- ✅ Delete all test files (`test_*.py`, `debug_*.py`)
- ✅ Delete experimental training files
- ✅ Delete redundant documentation (keeping only `COMPLETE_TRAINING_GUIDE.md`)
- ✅ Update `README.md` with clean GitHub-ready version
- ✅ Remove `__pycache__` directories

---

## Step 2: Verify What Will Be Committed

```bash
# Check status
git status

# Review files to be tracked
git ls-files --others --exclude-standard

# Make sure these are IGNORED (should NOT appear):
# - merged_datasets/
# - checkpoints/
# - logs/
# - wandb/
# - __pycache__/
# - *.h5, *.weights.h5
```

---

## Step 3: Initialize Git (If New Repo)

**If this is NOT yet a git repository:**

```bash
# Initialize repository
git init

# Add all files (respecting .gitignore)
git add .

# Create initial commit
git commit -m "Initial commit: Optimized MultiEYE implementation"
```

**If already a git repository:**

```bash
# Stage all changes
git add .

# Commit with descriptive message
git commit -m "Clean up repository for production

- Removed test and debug files
- Removed experimental training scripts
- Consolidated documentation into COMPLETE_TRAINING_GUIDE.md
- Updated README.md with clean structure
- Keeping only production-ready training files"
```

---

## Step 4: Create GitHub Repository

1. Go to https://github.com/new
2. Create a new repository (e.g., `multieye-tensorflow`)
3. **Do NOT initialize with README** (we already have one)
4. Copy the repository URL (e.g., `https://github.com/YOUR_USERNAME/multieye-tensorflow.git`)

---

## Step 5: Link Local Repo to GitHub

```bash
# Add GitHub as remote origin
git remote add origin https://github.com/YOUR_USERNAME/multieye-tensorflow.git

# Verify remote was added
git remote -v
```

---

## Step 6: Push to GitHub

```bash
# Push to main branch
git push -u origin main

# If you get an error about 'master' vs 'main', try:
# git branch -M main
# git push -u origin main
```

**If pushing fails due to file size:**

Large files might be blocked. Check what's being pushed:

```bash
# Find large files
git ls-files | xargs du -h | sort -rh | head -20

# If you accidentally included checkpoints/datasets, add to .gitignore and:
git rm --cached -r checkpoints/
git rm --cached -r merged_datasets/
git commit -m "Remove large files from tracking"
git push -u origin main
```

---

## Step 7: Verify on GitHub

1. Go to your repository URL
2. Check that files appear correctly
3. Verify README.md displays properly
4. Ensure large files (datasets, checkpoints) are NOT present

---

## Step 8: Clone on Other Computer

**On your laptop with better GPU:**

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/multieye-tensorflow.git

# Navigate to project
cd multieye-tensorflow

# Install dependencies
pip install -r requirements.txt

# Verify setup
python verify_setup.py
```

**Important:** You'll need to:
1. Copy your datasets to `merged_datasets/` (not in git)
2. Copy your OCT teacher checkpoint to `checkpoints/oct_model/` (not in git)
3. Update paths in `config.py` if needed

---

## Alternative: Using Git with Datasets

If you want to track datasets too (not recommended, too large):

### Option A: Use Git LFS (Large File Storage)

```bash
# Install git-lfs
git lfs install

# Track large files
git lfs track "merged_datasets/**/*.png"
git lfs track "merged_datasets/**/*.jpg"
git lfs track "checkpoints/**/*.h5"

# Add .gitattributes
git add .gitattributes

# Push (LFS will handle large files)
git push
```

### Option B: Use External Storage

Keep datasets separate:

```
# On original computer - zip datasets
tar -czf datasets.tar.gz merged_datasets/
tar -czf checkpoints.tar.gz checkpoints/oct_model/best_model.weights.h5

# Upload to Google Drive, Dropbox, or university server

# On new computer - download and extract
tar -xzf datasets.tar.gz
tar -xzf checkpoints.tar.gz
```

---

## Common Git Commands

```bash
# Check current status
git status

# View commit history
git log --oneline

# Create a new branch for experiments
git checkout -b experiment-faster-training

# Switch back to main
git checkout main

# Pull latest changes (if working on multiple computers)
git pull origin main

# Merge experiment branch into main
git merge experiment-faster-training

# Push specific branch
git push origin experiment-faster-training
```

---

## Recommended Workflow for Multi-Computer Development

```bash
# On Computer 1 (RTX 3060):
git add .
git commit -m "Update: Added new optimization"
git push origin main

# On Computer 2 (Laptop with better GPU):
git pull origin main
# Run training
python train_fundus_FAST_PRECOMPUTED.py
```

---

## .gitignore Reminder

Your `.gitignore` already contains:

```
# Datasets (too large)
merged_datasets/

# Model weights (too large)
checkpoints/
*.h5
*.weights.h5

# Logs
logs/
wandb/

# Python cache
__pycache__/
```

This prevents accidentally pushing large files to GitHub.

---

## File Size Limits

- **GitHub regular push:** Max 100 MB per file
- **GitHub LFS:** Max 2 GB per file (free tier: 1 GB storage, 1 GB bandwidth/month)
- **Recommendation:** Keep datasets and trained models on external storage (Google Drive, university server, etc.)

---

## Quick Reference: Your Production Files

**Keep these (already in repo):**
```
train_fundus_FAST_PRECOMPUTED.py      ⭐ Main training
train_fundus_ROBUST_GPD_LCD.py        Backup
train_oct_fast_hybrid.py              OCT teacher
train_oct_for_distillation.py         OCT teacher alt
models_hybrid_fast.py                 Architecture
data_loader.py                        Data pipeline
config.py                             Configuration
COMPLETE_TRAINING_GUIDE.md            Documentation
README.md                             Overview
```

**NOT in repo (too large, in .gitignore):**
```
merged_datasets/                      Datasets
checkpoints/                          Model weights
logs/                                 Training logs
wandb/                                Experiment tracking
```

---

## Example: Complete Workflow

```powershell
# 1. Clean up
.\cleanup.ps1

# 2. Check what changed
git status

# 3. Stage all changes
git add .

# 4. Commit
git commit -m "Production-ready optimized implementation"

# 5. Create GitHub repo (via web)

# 6. Link to GitHub
git remote add origin https://github.com/YOUR_USERNAME/multieye-tensorflow.git

# 7. Push
git push -u origin main

# 8. On other computer
git clone https://github.com/YOUR_USERNAME/multieye-tensorflow.git
cd multieye-tensorflow
pip install -r requirements.txt
# Copy datasets manually
python train_fundus_FAST_PRECOMPUTED.py
```

---

## Troubleshooting

**Error: "remote origin already exists"**
```bash
# Remove old remote
git remote remove origin

# Add new one
git remote add origin https://github.com/YOUR_USERNAME/NEW_REPO.git
```

**Error: "failed to push some refs"**
```bash
# Pull first, then push
git pull origin main --rebase
git push origin main
```

**Error: "large files detected"**
```bash
# Find large files
find . -type f -size +50M

# Add to .gitignore if needed
echo "large_file.h5" >> .gitignore

# Remove from git cache
git rm --cached large_file.h5

# Commit and push
git commit -m "Remove large file"
git push
```

---

**Ready to push! Run `.\cleanup.ps1` first, then follow the steps above.**
