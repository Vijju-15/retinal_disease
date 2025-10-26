"""
Extract OCT Fast Hybrid Results
"""
from tensorflow.python.summary.summary_iterator import summary_iterator
import glob
import struct

print("\n" + "="*60)
print("🔬 OCT FAST HYBRID MODEL RESULTS")
print("="*60 + "\n")

val_dir = "logs/oct_fast_hybrid/validation"
val_files = glob.glob(f"{val_dir}/events.out.tfevents.*")

best_acc = 0
all_accs = []

for event_file in val_files:
    for event in summary_iterator(event_file):
        for value in event.summary.value:
            if 'acc' in value.tag.lower():
                # Decode value
                actual_value = None
                if value.HasField('simple_value') and value.simple_value != 0.0:
                    actual_value = value.simple_value
                elif value.HasField('tensor') and value.tensor.tensor_content:
                    try:
                        actual_value = struct.unpack('f', value.tensor.tensor_content)[0]
                    except:
                        pass
                
                if actual_value is not None and actual_value > 0:
                    all_accs.append((event.step, actual_value, value.tag))
                    if actual_value > best_acc:
                        best_acc = actual_value

if all_accs:
    print("🎯 ACCURACY METRICS:\n")
    
    # Group by tag
    by_tag = {}
    for step, val, tag in all_accs:
        if tag not in by_tag:
            by_tag[tag] = []
        by_tag[tag].append((step, val))
    
    for tag, values in sorted(by_tag.items()):
        best = max(values, key=lambda x: x[1])
        final = values[-1]
        print(f"{tag}:")
        print(f"  Best:  {best[1]*100:.2f}% (epoch {best[0]})")
        print(f"  Final: {final[1]*100:.2f}% (epoch {final[0]})")
        print()
    
    print("="*60)
    print(f"🏆 BEST VALIDATION ACCURACY: {best_acc*100:.2f}%")
    print("="*60)
else:
    print("⚠️  No accuracy metrics found")

print("\n")
