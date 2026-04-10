#!/usr/bin/env python3
"""
Simple demo script for Amharic image captioning
Usage: python demo.py path/to/image.jpg
"""

import sys
import os
from inference import load_model, generate_caption

def main():
    if len(sys.argv) != 2:
        print("Usage: python demo.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found")
        sys.exit(1)
    
    print(f"Generating caption for: {image_path}")
    print("Loading model...")
    
    try:
        model = load_model('captioner.pt')
        print("Model loaded successfully!")
        
        print("Generating Amharic caption...")
        caption = generate_caption(model, image_path)
        
        print(f"\nAmharic Caption:")
        print(caption)
        print(f"\nTo translate to English, paste the Amharic text into Google Translate.")
        
    except FileNotFoundError:
        print("Error: Model file 'captioner.pt' not found. Please train the model first.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
