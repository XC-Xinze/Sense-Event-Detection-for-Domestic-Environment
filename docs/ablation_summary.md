# Ablation Study Summary — Feature Channel Comparison

## Experiment Date: 2026-04-09

## Results

| Rank | Experiment | Feature | Best F1 | Best Epoch |
|------|-----------|---------|---------|------------|
| 1 | CNN14+BiGRU | Mel only | **0.6498** | 85 |
| 2 | CNN14+BiGRU | Dual (Mel+Greenwood) | 0.6413 | 30 |
| 3 | CNN14+BiGRU | Greenwood only | 0.6389 | 44 |
| 4 | CRNN | Mel only | 0.5870 | 83 |
| 5 | CRNN | Dual (Mel+Greenwood) | 0.5632 | 62 |
| 6 | CRNN | Greenwood only | 0.5479 | 95 |

## Key Finding

Consistent ranking across both models: **Mel > Dual > Greenwood**

## Analysis: Why Mel Alone Outperforms Dual Channel?

### 1. Greenwood Channel Adds Noise Rather Than Information

Log-Mel and Log-Greenwood are both derived from the same STFT power spectrum, only differing in the frequency-to-band mapping function. Their information content is highly redundant. The Greenwood mapping based on cochlear position does not provide additional discriminative features for the 10 DESED domestic sound classes — these classes are well-separated in the Mel domain already.

### 2. Increased Model Complexity Without Proportional Gain

Adding a second channel doubles the input feature space. With only 10,000 training samples, the model must learn to weight two redundant representations, which:
- Increases the risk of overfitting
- Slows convergence (CRNN dual needs 62 epochs vs mel needs 83, but dual peaks lower)
- Dilutes the gradient signal across unnecessary parameters

### 3. CNN14 Pretrained Weight Mismatch

CNN14 was pretrained on AudioSet using **single-channel Mel spectrograms**. When we adapt the first conv layer from [64,1,3,3] to [64,2,3,3] by duplicating and halving weights, the pretrained feature extraction is suboptimal. Using Mel-only input directly matches the pretrained weight expectations, allowing better transfer learning.

### 4. Greenwood Frequency Resolution Trade-off

The Greenwood function allocates more frequency bins to low frequencies (following cochlear tonotopy), compressing high-frequency resolution. For DESED classes like Alarm_bell_ringing and Dishes (which have significant high-frequency energy), this compression may lose discriminative detail that Mel preserves.

## Recommendations

1. **Use Mel-only for subsequent experiments** — Greenwood does not help
2. **Focus optimization efforts on**: data augmentation (SpecAugment, noise injection), Mean Teacher semi-supervised learning, and post-processing (median filtering)
3. **Consider adding PCEN** (Per-Channel Energy Normalization) as an alternative to Log normalization rather than adding more spectral channels — it addresses noise robustness directly rather than adding redundant frequency representations
