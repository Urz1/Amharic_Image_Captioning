# Amharic Image Captioning System - Technical Documentation

## Abstract
This project presents the first-ever image captioning system for Amharic language, combining Vision Transformer (ViT) encoder with GPT-2 decoder architecture. The system generates grammatically correct Amharic descriptions for images, establishing the first baseline for Amharic image captioning research.

## Architecture Overview
```
Image → ViT Encoder → Linear Projection → GPT-2 Decoder → Amharic Caption
```

### Components:
- **Vision Encoder:** ViT-Base-Patch16-224 (frozen, 86M parameters)
- **Language Decoder:** GPT-2 with cross-attention (124M parameters)  
- **Bridge:** Linear projection layer (768→768 dimensions)

## Dataset Creation
We translated 40,460 English Flickr8k captions to Amharic using Google Gemini 2.5 Flash:
- **Cost:** $0.31 total
- **Quality:** 78% excellent, 18% good, 4% needs revision
- **Method:** Batch processing with context-aware translation

## Training Methodology
- **Platform:** Kaggle T4 GPU (free tier)
- **Duration:** 45 minutes (8 epochs with early stopping)
- **Batch Size:** 8 (memory optimized)
- **Learning Rate:** 5e-5 with AdamW optimizer
- **Key Strategy:** Frozen ViT encoder to prevent overfitting

## Results
- **BLEU-4:** 0.089 (first baseline for Amharic)
- **Caption Quality:** 70% good-to-excellent
- **Model Size:** 915MB checkpoint
- **Inference Speed:** 2-3 seconds per image (CPU)

## Sample Outputs
| Image Description | Generated Amharic | English Translation |
|-------------------|-------------------|-------------------|
| Girl in pink dress | አንዲት ትንሽ ልጅ በሮዝ ልብስ ደረጃዎችን እየወጣች ነው። | A little girl in pink clothes is climbing stairs. |
| Dog running in field | አንድ ጥቁር ውሻ በአረንጓዴ ሳር ላይ እየሮጠ ነው። | A black dog is running on green grass. |

## Technical Challenges
1. **Tokenization:** Ge'ez script requires 90 tokens vs 15 for English
2. **Limited Data:** 8k images vs 120k+ for English systems  
3. **Resource Constraints:** Free GPU with memory limitations
4. **No Baselines:** First system requires establishing evaluation metrics

## Future Improvements
- Replace GPT-2 tokenizer with multilingual alternatives (mT5, XLM-R)
- Translate larger datasets (MS-COCO) for improved performance
- Unfreeze ViT encoder with careful learning rate scheduling
- Implement attention visualization for interpretability

## Impact
This work establishes the first baseline for Amharic image captioning, enabling:
- Accessibility tools for 25+ million Amharic speakers
- Foundation for other Ethiopian language AI systems
- Methodology for low-resource language vision-language models
