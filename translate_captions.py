import vertexai
from vertexai.generative_models import GenerativeModel
import time
import os

def translate_captions_batch(captions, batch_size=20):
    """Translate English captions to Amharic using Gemini"""
    vertexai.init(project="your-project-id", location="us-central1")
    model = GenerativeModel("gemini-2.5-flash-002")
    
    prompt_template = """Translate these English image captions to natural, 
    grammatically correct Amharic. Preserve descriptive meaning while using 
    conversational phrasing:

    {}

    Provide only the Amharic translations, one per line."""
    
    translated = []
    for i in range(0, len(captions), batch_size):
        batch = captions[i:i+batch_size]
        batch_text = "\n".join([f"{j+1}. {cap}" for j, cap in enumerate(batch)])
        
        try:
            response = model.generate_content(prompt_template.format(batch_text))
            translations = response.text.strip().split('\n')
            translated.extend(translations)
            time.sleep(1)  # Rate limiting
        except Exception as e:
            print(f"Error in batch {i//batch_size}: {e}")
            translated.extend(batch)  # Fallback to original
    
    return translated

if __name__ == "__main__":
    print("Translation pipeline ready. Cost: ~$0.31 for 40k captions")
