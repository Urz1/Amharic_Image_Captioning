import torch
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu
from nltk.translate.meteor_score import meteor_score
import nltk
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)

def evaluate_model(model, test_loader, tokenizer):
    """Evaluate model using BLEU and METEOR scores"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    
    references = []
    hypotheses = []
    
    with torch.no_grad():
        for images, captions in test_loader:
            images = images.to(device)
            
            # Generate captions
            generated = model.generate(
                images, 
                max_length=256,
                num_beams=5,
                early_stopping=True
            )
            
            # Decode generated and reference captions
            for i, (gen, ref) in enumerate(zip(generated, captions)):
                gen_text = tokenizer.decode(gen, skip_special_tokens=True)
                ref_text = ref if isinstance(ref, str) else tokenizer.decode(ref, skip_special_tokens=True)
                
                hypotheses.append(gen_text.split())
                references.append([ref_text.split()])
    
    # Calculate BLEU scores
    bleu1 = corpus_bleu(references, hypotheses, weights=(1, 0, 0, 0))
    bleu2 = corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0))
    bleu3 = corpus_bleu(references, hypotheses, weights=(0.33, 0.33, 0.33, 0))
    bleu4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25))
    
    # Calculate METEOR score
    meteor = sum([meteor_score([ref[0]], hyp) for ref, hyp in zip(references, hypotheses)]) / len(references)
    
    results = {
        'BLEU-1': bleu1,
        'BLEU-2': bleu2, 
        'BLEU-3': bleu3,
        'BLEU-4': bleu4,
        'METEOR': meteor
    }
    
    return results

if __name__ == "__main__":
    print("Evaluation pipeline ready. Supports BLEU and METEOR metrics.")
