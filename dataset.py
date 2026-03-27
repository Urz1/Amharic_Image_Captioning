import torch
from torch.utils.data import Dataset
from PIL import Image
import os

MAX_LEN = 256  # Increased for Amharic Ge'ez script

class Flickr8kDataset(Dataset):
    def __init__(self, root_dir, captions_file, split_file, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.captions = self.load_captions(captions_file)
        self.image_files = self.load_split(split_file)
        
    def load_captions(self, captions_file):
        captions = {}
        with open(captions_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    img_id = parts[0].split('#')[0]
                    caption = parts[1]
                    if img_id not in captions:
                        captions[img_id] = []
                    captions[img_id].append(caption)
        return captions
    
    def load_split(self, split_file):
        if not os.path.exists(split_file):
            # Fallback: create splits if files don't exist
            all_images = list(self.captions.keys())
            return all_images[:len(all_images)//10]  # Use subset for demo
        
        with open(split_file, 'r') as f:
            return [line.strip() for line in f]
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_file = self.image_files[idx]
        img_path = os.path.join(self.root_dir, 'Images', img_file)
        
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
            
        captions = self.captions.get(img_file, ["Default caption"])
        caption = captions[0]  # Use first caption
        
        return image, caption
