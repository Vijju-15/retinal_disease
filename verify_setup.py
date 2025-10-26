"""
Quick setup verification script for new GPU machine
Run this FIRST before starting training
"""

import sys
import os

print("="*70)
print("🔍 SETUP VERIFICATION FOR NEW GPU MACHINE")
print("="*70)

# 1. Check Python version
print(f"\n✓ Python version: {sys.version}")

# 2. Check TensorFlow and GPU
try:
    import tensorflow as tf
    print(f"✓ TensorFlow version: {tf.__version__}")
    
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ GPU detected: {len(gpus)} GPU(s) available")
        for i, gpu in enumerate(gpus):
            print(f"  - GPU {i}: {gpu.name}")
        
        # Check CUDA and cuDNN
        print(f"✓ Built with CUDA: {tf.test.is_built_with_cuda()}")
        print(f"✓ GPU available: {tf.test.is_gpu_available()}")
    else:
        print("⚠️  WARNING: No GPU detected! Training will be very slow.")
        print("   Make sure CUDA and cuDNN are installed correctly.")
except ImportError:
    print("❌ TensorFlow not installed!")
    print("   Run: pip install -r requirements.txt")
    sys.exit(1)

# 3. Check required packages
print("\n📦 Checking required packages...")
required = ['numpy', 'pandas', 'pillow', 'tqdm', 'sklearn']
missing = []

for pkg in required:
    try:
        __import__(pkg)
        print(f"  ✓ {pkg}")
    except ImportError:
        print(f"  ❌ {pkg} missing")
        missing.append(pkg)

if missing:
    print(f"\n⚠️  Install missing packages: pip install {' '.join(missing)}")

# 4. Check critical files
print("\n📁 Checking critical files...")

critical_files = [
    'config.py',
    'data_loader.py',
    'models_hybrid_fast.py',
    'train_fundus_true_gpd_lcd.py',
    'checkpoints/oct_model/fast_hybrid_teacher/best_model.weights.h5',
    'concepts/concepts.txt'
]

all_found = True
for file_path in critical_files:
    if os.path.exists(file_path):
        print(f"  ✓ {file_path}")
    else:
        print(f"  ❌ {file_path} NOT FOUND!")
        all_found = False

# 5. Check dataset
print("\n📊 Checking datasets...")
if os.path.exists('merged_datasets/fundus'):
    fundus_files = len([f for f in os.listdir('merged_datasets/fundus') if f.endswith(('.jpg', '.png'))])
    print(f"  ✓ Fundus dataset: ~{fundus_files} images found")
else:
    print("  ⚠️  Fundus dataset not found in merged_datasets/fundus/")

if os.path.exists('merged_datasets/oct'):
    oct_files = len([f for f in os.listdir('merged_datasets/oct') if f.endswith(('.jpg', '.png', '.jpeg'))])
    print(f"  ✓ OCT dataset: ~{oct_files} images found")
else:
    print("  ⚠️  OCT dataset not found in merged_datasets/oct/")

# 6. Test GPU computation
if gpus:
    print("\n🧪 Testing GPU computation...")
    try:
        with tf.device('/GPU:0'):
            a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
            b = tf.constant([[5.0, 6.0], [7.0, 8.0]])
            c = tf.matmul(a, b)
        print("  ✓ GPU computation test passed!")
    except Exception as e:
        print(f"  ❌ GPU test failed: {e}")

# 7. Summary
print("\n" + "="*70)
if all_found and gpus:
    print("✅ ALL CHECKS PASSED! Ready to start training!")
    print("\nRun: python train_fundus_true_gpd_lcd.py")
elif not gpus:
    print("⚠️  WARNING: No GPU detected. Training will be VERY slow!")
    print("   Consider using Google Colab or Kaggle with GPU.")
else:
    print("❌ SETUP INCOMPLETE! Please fix the issues above.")
print("="*70)
