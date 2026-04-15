# Study Notes: Encoder-Decoder Architectures for Image Captioning

## Core Concepts

### 1. Encoder-Decoder Framework
The encoder-decoder architecture is fundamental to sequence-to-sequence tasks:
- **Encoder:** Processes input (image) into fixed-size representation
- **Decoder:** Generates output sequence (caption) from encoded representation
- **Bridge:** Connects encoder and decoder (often with attention)

### 2. Vision Transformers (ViT)
ViT treats images as sequences of patches:
- **Patch Embedding:** 16×16 patches → 768-dim vectors
- **Position Encoding:** Spatial relationships preserved
- **Self-Attention:** Global image understanding
- **Advantages:** Better than CNNs for large datasets

### 3. Cross-Attention Mechanism
Allows decoder to focus on relevant image regions:
```
Attention(Q, K, V) = softmax(QK^T / √d_k)V
```
- **Q:** Query from decoder (what we're generating)
- **K, V:** Key-Value from encoder (image features)
- **Result:** Weighted combination of image features

### 4. Language Generation Strategies
- **Greedy:** Always pick highest probability token
- **Beam Search:** Keep top-k sequences, better quality
- **Temperature:** Control randomness in generation

## Training Strategies

### Early Stopping
Prevents overfitting on small datasets:
- Monitor validation loss
- Stop when no improvement for N epochs
- Save best model checkpoint

### Frozen Encoders
When to freeze pre-trained components:
- **Small datasets:** Freeze to prevent overfitting
- **Large datasets:** Fine-tune end-to-end
- **Our case:** Frozen ViT with 8k images

### Learning Rate Scheduling
- **Warmup:** Gradually increase LR at start
- **Decay:** Reduce LR when loss plateaus
- **Cosine Annealing:** Smooth LR reduction

## Evaluation Metrics

### BLEU Score
Measures n-gram overlap between generated and reference captions:
- **BLEU-1:** Unigram precision (word overlap)
- **BLEU-4:** 4-gram precision (phrase quality)
- **Limitations:** Doesn't capture semantic meaning

### METEOR
More sophisticated than BLEU:
- Considers synonyms and paraphrases
- Better correlation with human judgment
- Accounts for word order

## Low-Resource Language Challenges

### Tokenization Issues
- **Subword tokenization:** BPE, SentencePiece
- **Script-specific:** Ge'ez, Arabic, Chinese
- **Solution:** Language-specific tokenizers

### Data Scarcity
- **Transfer Learning:** Pre-trained models
- **Data Augmentation:** Synthetic data generation
- **Cross-lingual Transfer:** Multilingual models

### Evaluation Difficulties
- **No baselines:** First system sets the standard
- **Cultural context:** Translations may not capture nuances
- **Human evaluation:** Expensive but necessary

## Best Practices

### Model Architecture
1. Start with proven architectures (ViT + GPT-2)
2. Use pre-trained components when possible
3. Add components gradually (cross-attention)
4. Optimize for available resources

### Training Process
1. Implement early stopping
2. Monitor multiple metrics
3. Save checkpoints regularly
4. Use validation set properly

### Evaluation
1. Multiple automatic metrics (BLEU, METEOR)
2. Human evaluation for quality assessment
3. Error analysis for improvement insights
4. Compare with baselines when available

## Research Directions

### Multimodal Understanding
- **Vision-Language Pre-training:** CLIP, ALIGN
- **Unified Architectures:** BLIP, Flamingo
- **Cross-modal Reasoning:** VQA, Visual Reasoning

### Low-Resource Methods
- **Few-shot Learning:** Learn from limited examples
- **Meta-learning:** Learn to learn new languages
- **Multilingual Models:** Share knowledge across languages

This foundation enables understanding of modern vision-language systems and their application to low-resource languages like Amharic.
