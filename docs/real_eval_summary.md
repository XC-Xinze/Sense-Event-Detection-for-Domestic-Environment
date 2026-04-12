# Real Audio Evaluation Summary

## Evaluation Date: 2026-04-10

## Evaluation Setup
- **Eval Set**: DESED eval/public (692 real recordings)
- **Ground Truth**: /mnt/data/0.origin_data/0.DESED/metadata/eval/public.tsv (2765 events)
- **Metrics**: Event-based F1 (200ms collar), Segment-based F1 (1s segments)
- **Threshold**: 0.5
- **PSDS**: Not computed due to psds_eval incompatibility with pandas 3.0

## Real Audio Evaluation Results

| Rank | Model | Feature | Event F1 | Segment F1 |
|------|-------|---------|----------|------------|
| 1 | CNN14 | PCEN | **40.94%** | **68.79%** |
| 2 | CNN14 | Greenwood | 39.07% | 67.03% |
| 3 | CNN14 | Mel | 36.97% | 68.27% |
| 4 | CNN14 | Dual | 33.63% | 65.33% |
| 5 | CRNN | Mel | 29.95% | 61.03% |
| 6 | CRNN | Greenwood | 26.23% | 58.07% |
| 7 | CRNN | PCEN | 26.12% | 59.79% |
| 8 | CRNN | Dual | 25.49% | 57.13% |

## Comparison: Synthetic Validation vs Real Evaluation

| Model | Feature | Val Frame F1 | Real Event F1 | Real Seg F1 | Rank Change |
|-------|---------|-------------|---------------|-------------|-------------|
| CNN14 | Mel | 64.98% | 36.97% | 68.27% | Val #1 -> Real #3 |
| CNN14 | Dual | 64.13% | 33.63% | 65.33% | Val #2 -> Real #4 |
| CNN14 | Greenwood | 63.89% | 39.07% | 67.03% | Val #3 -> **Real #2** |
| CNN14 | PCEN | 63.68% | 40.94% | 68.79% | Val #4 -> **Real #1** |
| CRNN | Mel | 58.70% | 29.95% | 61.03% | Val #5 -> Real #5 |
| CRNN | Dual | 56.32% | 25.49% | 57.13% | Val #6 -> Real #8 |
| CRNN | Greenwood | 54.79% | 26.23% | 58.07% | Val #7 -> Real #6 |
| CRNN | PCEN | 52.25% | 26.12% | 59.79% | Val #8 -> Real #7 |

## Key Findings

### 1. Ranking Reversal from Synthetic to Real
- Synthetic validation: **Mel > Dual > Greenwood > PCEN**
- Real evaluation (CNN14): **PCEN > Greenwood > Mel > Dual** (Event F1)
- Strong performance on synthetic data does not predict performance on real data; domain gap is significant.

### 2. PCEN Excels on Real Recordings (CNN14)
- CNN14 + PCEN achieves 40.94% Event F1, surpassing Mel's 36.97% (+3.97 points)
- PCEN's adaptive gain control suppresses background noise in real environments, preserving signal-to-noise ratio of foreground events regardless of ambient conditions.

### 3. Greenwood Outperforms Mel on Real Audio (CNN14)
- CNN14 + Greenwood Event F1: 39.07% vs Mel's 36.97%
- Greenwood's cochlear frequency mapping provides higher resolution in low frequencies, where real-world events (Speech, Running_water) are dominant.

### 4. Dual-Channel Consistently Worst
- CRNN Dual: Event F1 = 25.49% (lowest overall)
- CNN14 Dual: Event F1 = 33.63% (lowest among CNN14)
- Dual-channel adds redundancy without complementary information, leading to overfitting with limited training data.

### 5. CNN14 Consistently Outperforms CRNN
- Regardless of feature type, CNN14 Event F1 and Segment F1 exceed CRNN.
- AudioSet pretraining provides stronger generalization to real recordings.
- CNN14 vs CRNN gap is larger on real audio (~+10% Event F1) than on synthetic validation (~+6% Frame F1).

### 6. Event F1 Much Lower Than Segment F1
- Best Segment F1: 68.79% (CNN14 PCEN)
- Best Event F1: 40.94% (CNN14 PCEN)
- Event-based evaluation requires precise onset/offset localization (200ms collar), which is harder for models trained exclusively on synthetic data.

### 7. Quantifying the Domain Gap
- Best synthetic validation F1: 64.98% (CNN14 Mel, frame-level)
- Best real Segment F1: 68.79% (CNN14 PCEN)
- Segment F1 and Frame F1 are not directly comparable, but segment-level performance on real data is comparable.
- The main gap appears in event-based evaluation, indicating that temporal boundary localization degrades significantly across domains.

## Recommendations

1. **Prioritize CNN14 + PCEN** for best overall real-world performance (top in both Event and Segment F1).
2. **Consider Greenwood for ensemble**: CNN14+Greenwood achieves second-best Event F1 and could be fused with PCEN.
3. **Improve event boundary localization**:
   - Median filtering post-processing (smooth frame predictions, reduce fragmented detections)
   - Threshold tuning (0.5 may not be optimal)
   - Add onset/offset-specific loss during training
4. **Reduce domain gap**:
   - Room Impulse Response (RIR) augmentation for synthetic data
   - SpecAugment + noise injection for diversity
   - Domain Adversarial Training
5. **Fix PSDS metric**: Downgrade pandas or patch psds_eval for complete evaluation.
