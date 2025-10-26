# WandB API Key Setup - Complete Guide

## ✅ **Secure API Key Storage**

Your WandB API key is now stored in `.env` file:
```
WANDB_API_KEY=your-key-here
```

**Security Features:**
- ✅ `.env` file is in `.gitignore` (won't be committed to Git)
- ✅ API key is private and secure
- ✅ Safe to use in your local environment

---

## 🔒 **Security Best Practices**

**⚠️ IMPORTANT:** Keep your API key private!
- ✅ **DO:** Store in `.env` file (already done!)
- ✅ **DO:** Add `.env` to `.gitignore` (already done!)
- ❌ **DON'T:** Commit API keys to GitHub
- ❌ **DON'T:** Share API keys publicly
- ❌ **DON'T:** Hardcode keys in code files

---

## 🚀 **Getting Your API Key**

1. Go to https://wandb.ai/authorize
2. Log in or create account
3. Copy your API key
4. Add to `.env` file: `WANDB_API_KEY=your-actual-key-here`

---

## 💾 **Setup Methods**

### **Method 1: Use .env File (✅ RECOMMENDED - Already Set Up!)**

**Status:** ✅ Already configured!

Your project already has:
- `.env` file created with your API key
- `.gitignore` protecting the `.env` file
- Training code ready to use it

**How it works:**
```python
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get API key
api_key = os.getenv('WANDB_API_KEY')
```

**Install python-dotenv (if needed):**
```bash
pip install python-dotenv
```

---

### **Method 2: System Environment Variable (Permanent)**

Set permanently in Windows (survives restarts):

**PowerShell (as Administrator):**
```powershell
[System.Environment]::SetEnvironmentVariable('WANDB_API_KEY', 'your-key-here', 'User')
```

Then **restart PowerShell**.

**Verify:**
```powershell
$env:WANDB_API_KEY
# Should show your key
```

---

### **Method 3: Session-Only Variable (Temporary)**

Set for current PowerShell session only (resets when closed):

```powershell
$env:WANDB_API_KEY = "your-key-here"
```

**Good for:** Testing without making permanent changes

---

## ✅ **Verification**

### **Check if .env file exists:**
```powershell
Test-Path ".env"
# Should return: True
```

### **Check if .env is in .gitignore:**
```powershell
Select-String -Path ".gitignore" -Pattern "\.env"
# Should show: .env
```

### **Test WandB connection:**
```powershell
python -c "import wandb; wandb.login(); print('✅ WandB Connected!')"
```

---

## 📝 **Current Project Setup**

Your project is already configured:

1. ✅ `.env` file created with API key
2. ✅ `.env` protected by `.gitignore`
3. ✅ Training code reads from environment variables
4. ✅ Safe to commit to GitHub (API key won't be exposed)

**Your training will automatically use the API key from `.env` file!**

---

## 🔄 **Updating Your API Key**

If you need to change your API key:

1. Open `.env` file
2. Update the line: `WANDB_API_KEY=new-key-here`
3. Save the file
4. Restart your training script

---

## 🌐 **Cloud/Notebook Environments**

### **Google Colab:**
```python
from google.colab import userdata
os.environ['WANDB_API_KEY'] = userdata.get('WANDB_API_KEY')
```

### **Kaggle:**
```python
from kaggle_secrets import UserSecretsClient
user_secrets = UserSecretsClient()
os.environ['WANDB_API_KEY'] = user_secrets.get_secret("WANDB_API_KEY")
```

### **Azure ML / AWS SageMaker:**
Use their respective secret management services.

---

## ✅ **You're All Set!**

Your WandB API key is securely stored and ready to use. Just run your training script:

```bash
python train_fundus_FAST_PRECOMPUTED.py
```

WandB will automatically:
- Read the API key from `.env` file
- Connect to your WandB account
- Track experiments online at https://wandb.ai/

Happy training! 🚀
