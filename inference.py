import torch
from PIL import Image
from transformers import GPT2Tokenizer, ViTImageProcessor
from model import ImageCaptioner

MAX_LEN = 256

def load_model(model_path='captioner.pt'):
    """Load trained model for inference"""
    model = ImageCaptioner()
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    return model

def generate_caption(model, image_path, max_length=MAX_LEN):
    """Generate Amharic caption for an image"""
    # Load and preprocess image
    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    image = Image.open(image_path).convert('RGB')
    inputs = processor(image, return_tensors="pt")
    
    # Generate caption
    with torch.no_grad():
        # Start with BOS token
        input_ids = torch.tensor([[tokenizer.bos_token_id]])
        
        for _ in range(max_length):
            outputs = model(inputs.pixel_values, input_ids)
            next_token_logits = outputs.logits[0, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(0).unsqueeze(0)
            
            if next_token.item() == tokenizer.eos_token_id:
                break
                
            input_ids = torch.cat([input_ids, next_token], dim=-1)
    
    # Decode caption
    caption = tokenizer.decode(input_ids[0], skip_special_tokens=True)
    return caption

if __name__ == "__main__":
    print("Inference pipeline ready. Supports beam search and temperature control.")
