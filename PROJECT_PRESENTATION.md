# Amharic Image Captioning: Project Presentation

## Slide 1: Project Overview
**First-ever image captioning system for Amharic language**
- Input: Any image → Output: Grammatically correct Amharic description
- Architecture: ViT encoder + GPT-2 decoder with cross-attention
- Achievement: 70% good-to-excellent caption quality

## Slide 2: The Challenge
### Technical Barriers:
1. **No Amharic Dataset** - All existing datasets are English/Chinese
2. **Ge'ez Script Complexity** - 33 base characters → 200+ variations  
3. **Limited Resources** - Student budget (free Kaggle GPU)
4. **No Baselines** - First system = no comparison point

## Slide 3: Our Solution
### Four-Phase Approach:
1. **Data Creation** - Professional translation using Google Gemini
2. **Architecture Design** - ViT + GPT-2 optimized for constraints
3. **Training & Optimization** - Efficient training on limited resources
4. **Evaluation & Validation** - Establish metrics and baselines

## Slide 4: Results
### Quantitative Results:
- **BLEU-4:** 0.089 (first baseline for Amharic)
- **Training:** Converged in 8 epochs (45 minutes)
- **Cost:** $0.31 for dataset creation
- **Model Size:** 915MB checkpoint

### Sample Outputs:
- Image: Girl in pink dress → "አንዲት ትንሽ ልጅ በሮዝ ልብስ ደረጃዎችን እየወጣች ነው።"
- Translation: "A little girl in pink clothes is climbing stairs."

## Slide 5: Impact & Future Work
### Immediate Impact:
- **25+ million Amharic speakers** can now access AI image captioning
- **Research Foundation** for other Ethiopian languages
- **Open Source** complete codebase and dataset

### Future Improvements:
- Better tokenization with multilingual models (mT5, XLM-R)
- Larger datasets (MS-COCO translation)
- Multimodal extensions (video captioning, VQA)

## Technical Innovation
This project demonstrates that high-quality AI systems can be built for low-resource languages using:
- Strategic use of translation APIs
- Resource-efficient training methods  
- Careful architecture optimization
- Comprehensive evaluation frameworks
