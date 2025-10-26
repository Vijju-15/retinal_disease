"""
Generate concepts for the MultiEYE project
Simple: Use Gemini AI (FREE) or default medical concepts
"""

import os
import argparse
import numpy as np
from config import Config

# Try to import API key
try:
    from api_keys import GEMINI_API_KEY
    print("✅ Gemini API key loaded")
except ImportError:
    GEMINI_API_KEY = None

# Try importing Gemini
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("Install google-generativeai with: pip install google-generativeai")


def generate_concepts_with_gemini(api_key, num_concepts=50):
    """Generate concepts using Google's Gemini API (FREE)"""
    if not GEMINI_AVAILABLE:
        print("❌ Google Generative AI not installed")
        return None
    
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-1.5-flash')
        
        prompt = f"""Generate {num_concepts} medical concepts for eye disease classification.
        
Focus on these 7 conditions:
1. Normal (healthy eye)
2. Age-Related Macular Degeneration (AMD - includes both dry and wet)
3. Central Serous Chorioretinopathy (CSC)
4. Diabetic Retinopathy (DR)
5. Glaucoma (GLC)
6. Macular Epiretinal Membrane (MEM)
7. Retinal Vein Occlusion (RVO)


Each concept should be 2-5 words describing visible symptoms or features.
Return only a simple list, one concept per line, no numbering."""
        
        response = model.generate_content(prompt)
        concepts = [line.strip() for line in response.text.split('\n') 
                   if line.strip() and not line.strip().startswith(('*', '-', '1.', '2.'))]
        
        return concepts[:num_concepts] if len(concepts) > num_concepts else concepts
        
    except Exception as e:
        print(f"❌ Gemini error: {e}")
        return None


def default_concepts():
    """Default medical concepts (always works)"""
    concepts = [
        # Normal
        "healthy retina", "clear optical disc", "normal blood vessels", "no abnormalities",
        "intact retinal layers", "uniform retinal thickness", "regular foveal depression",
        "choroidal neovascularization", "subretinal hemorrhage", "pigment epithelial detachment",
        "subretinal fluid", "intraretinal fluid", "fibrotic scarring"
        
        # AMD
        "drusen", "pigmentary changes", "retinal atrophy", "geographic atrophy",
        "hyper-reflective foci", "photoreceptor loss", "RPE irregularities",
        
        # CSC
        "serous detachment", "subretinal fluid accumulation", "pigment epithelial detachment",
        "elongated photoreceptor segments", "choroidal thickening",
        
        # Diabetic Retinopathy
        "microaneurysms", "hemorrhages", "cotton wool spots", "hard exudates", 
        "neovascularization", "venous beading", "diabetic macular edema",
        
        # Glaucoma
        "increased cup-to-disc ratio", "optic disc cupping", "nerve fiber layer defect",
        "peripapillary atrophy", "retinal nerve thinning",
        
        # MEM
        "epiretinal membrane", "surface wrinkling", "macular pucker",
        "retinal surface folds", "macular thickening", "loss of foveal depression",
        
        # RVO
        "retinal vein occlusion", "flame-shaped hemorrhages", "tortuous vessels", 
        "dilated veins", "macular edema", "collateral vessels",
      
    ]
    
    return concepts


def save_concepts(concepts, output_file, as_numpy=False):
    """Save concepts to file"""
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    if as_numpy:
        np.save(output_file, np.array(concepts))
        print(f"💾 Saved {len(concepts)} concepts as NumPy array to {output_file}")
    else:
        with open(output_file, 'w') as f:
            for concept in concepts:
                f.write(f"{concept}\n")
        print(f"💾 Saved {len(concepts)} concepts to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate medical concepts for MultiEYE')
    parser.add_argument('--use_gemini', action='store_true', help='Use Gemini AI to generate concepts')
    parser.add_argument('--gemini_key', type=str, help='Gemini API key (if not in api_keys.py)')
    parser.add_argument('--num_concepts', type=int, default=50, help='Number of concepts')
    parser.add_argument('--output_file', type=str, default='concepts/concepts.txt', help='Output file')
    parser.add_argument('--as_numpy', action='store_true', help='Save as .npy file')
    
    args = parser.parse_args()
    
    # Get API key
    gemini_key = args.gemini_key or GEMINI_API_KEY
    
    # Generate concepts
    if args.use_gemini and gemini_key:
        print("🤖 Generating concepts with Gemini AI...")
        concepts = generate_concepts_with_gemini(gemini_key, args.num_concepts)
        if concepts is None:
            print("🔄 Falling back to default concepts...")
            concepts = default_concepts()
    else:
        print("📝 Using default medical concepts...")
        concepts = default_concepts()
    
    # Save concepts
    if args.output_file.endswith('.npy') or args.as_numpy:
        if not args.output_file.endswith('.npy'):
            args.output_file = args.output_file + '.npy'
        save_concepts(concepts, args.output_file, as_numpy=True)
    else:
        save_concepts(concepts, args.output_file, as_numpy=False)
        
    print(f"✅ Ready! Generated {len(concepts)} concepts")
    print("📋 First 5 concepts:", concepts[:5])