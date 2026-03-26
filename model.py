import torch
import torch.nn as nn
from transformers import ViTModel, GPT2LMHeadModel, GPT2Config

class ImageCaptioner(nn.Module):
    def __init__(self):
        super().__init__()
        # Vision encoder (frozen for stability)
        self.encoder = ViTModel.from_pretrained("google/vit-base-patch16-224")
        for param in self.encoder.parameters():
            param.requires_grad = False
            
        # Language decoder with cross-attention
        config = GPT2Config.from_pretrained("gpt2", add_cross_attention=True)
        self.decoder = GPT2LMHeadModel.from_pretrained("gpt2", config=config)
        
        # Projection layer
        self.proj = nn.Linear(768, 768)
    
    def forward(self, images, captions):
        # Extract visual features
        visual_features = self.encoder(images).last_hidden_state
        visual_features = self.proj(visual_features)
        
        # Generate captions with cross-attention
        outputs = self.decoder(
            input_ids=captions,
            encoder_hidden_states=visual_features
        )
        return outputs
