# Financial Headline Sentiment Classifier

Fine-tuned **ProsusAI/FinBERT** on the Financial PhraseBank dataset to classify financial news headlines as **Positive**, **Negative**, or **Neutral** — achieving **97.9% accuracy** and **96.7% macro-F1** on the held-out test set.

---

## Why financial sentiment is hard

Generic sentiment models fail on finance-specific language. For example:

| Headline | Generic model | This model |
|---|---|---|
| "Revenue declined only 3%, beating expectations" | ❌ Negative | ✅ Positive |
| "Operating losses widened, but management reaffirmed outlook" | ❌ Negative | ✅ Negative |
| "Microsoft announces date of annual shareholder meeting" | ❓ Uncertain | ✅ Neutral |

A domain-aware model understands that *decline less than expected = positive signal* — context generic models miss entirely.

---

## Results

| Model | Test Accuracy | Test Macro-F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 86.8% | 0.813 |
| TF-IDF + Linear SVM | 87.4% | 0.815 |
| **FinBERT fine-tuned** | **97.9%** | **0.967** |

**Per-class F1 (FinBERT):**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.93 | 0.93 | 0.93 | 45 |
| Neutral | 0.98 | 1.00 | 0.99 | 209 |
| Positive | 1.00 | 0.95 | 0.98 | 86 |

---

## Dataset

[Financial PhraseBank](https://huggingface.co/datasets/gtfintechlab/financial_phrasebank_sentences_allagree) — 2,264 financial news sentences manually labeled by domain experts (100% annotator agreement split). Labels: Positive (25%), Neutral (62%), Negative (13%).

---

## ML Pipeline

```
Raw headlines
     │
     ├── TF-IDF (bigrams, sublinear TF) ──► Logistic Regression / Linear SVM
     │                                            [baseline]
     │
     └── ProsusAI/FinBERT tokenizer ──► Fine-tuned FinBERT classifier
                                              [best model]
```

**Key design decisions:**
- **Separate preprocessing paths**: TF-IDF uses lowercased/cleaned text; FinBERT uses raw text (it was pretrained on raw financial prose — cleaning hurts performance)
- **Inverse-frequency class weighting**: negative class is only 13% of data; weighted cross-entropy loss prevents the model from ignoring rare classes
- **Cosine LR schedule + warmup**: standard for BERT fine-tuning; prevents catastrophic forgetting of pretrained weights
- **Early stopping on macro-F1**: best checkpoint at epoch 3 (val macro-F1 = 0.970), before slight overfitting in epochs 4-5

---

## Training Details

| Parameter | Value |
|---|---|
| Base model | ProsusAI/FinBERT |
| Epochs | 5 (early stop at 3) |
| Batch size | 16 |
| Learning rate | 2e-5 |
| LR schedule | Cosine with warmup |
| Max token length | 128 |
| Hardware | Kaggle T4 GPU (~8 min) |
| Split | 70 / 15 / 15 stratified |

---

## Project Structure

```
├── financial_sentiment.ipynb   # Full pipeline: EDA → baselines → FinBERT fine-tuning
├── requirements.txt
└── README.md
```

---

## How to Run

**On Kaggle (recommended — free GPU):**
1. Upload `financial_sentiment.ipynb` to a new Kaggle notebook
2. Enable GPU accelerator (T4) and internet access
3. Run all cells — total runtime ~10 minutes

**Locally:**
```bash
pip install -r requirements.txt
jupyter notebook financial_sentiment.ipynb
```

> Note: FinBERT fine-tuning requires a CUDA GPU. CPU-only inference is possible but training will be very slow.

---

## Skills Demonstrated

- **NLP / Transformers**: BERT fine-tuning, tokenization, sequence classification
- **Domain adaptation**: leveraging finance-specific pretrained weights (FinBERT)
- **Class imbalance handling**: inverse-frequency weighted loss
- **Classical ML baseline**: TF-IDF feature engineering, Logistic Regression, calibrated SVM
- **Evaluation**: macro-F1, per-class precision/recall, confusion matrix analysis
- **PyTorch / HuggingFace Trainer API**

---

## References

- Malo et al. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts.* JASIST.
- Yang et al. (2020). *FinBERT: A Pretrained Language Model for Financial Communications.*
- [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) on HuggingFace
