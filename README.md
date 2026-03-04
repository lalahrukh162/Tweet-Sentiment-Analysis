# COVID-19 Tweet Sentiment Analysis with ALBERT

A fine-tuned ALBERT (A Lite BERT) model for 5-class sentiment classification of COVID-19 tweets, achieving **~85% validation accuracy** and **~80% test accuracy**.

---

## Overview

This project fine-tunes Google's `albert-base-v2` on a COVID-19 tweet dataset to classify tweets into five sentiment categories:

| Label | Class |
|-------|-------|
| 0 | Extremely Negative |
| 1 | Extremely Positive |
| 2 | Negative |
| 3 | Neutral |
| 4 | Positive |

---

## Dataset

| Split | File | Size |
|-------|------|------|
| Train | `Corona_NLP_train_1.csv` | ~16,400 tweets (80% train, 20% val split) |
| Test  | `TEST.xlsx` | 149 tweets |

Columns used: `OriginalTweet`, `Sentiment`  
Dropped: `UserName`, `ScreenName`, `Location`, `TweetAt`

---

## Requirements

```bash
pip install torch transformers pandas numpy scikit-learn openpyxl
```

A **CUDA-capable GPU** is strongly recommended. The notebook was run on a T4 GPU (Google Colab), with each epoch taking approximately 14 minutes.

---

## Project Structure

```
.
├── albert_new.ipynb          # Main training and evaluation notebook
├── Corona_NLP_train_1.csv    # Training data
├── TEST.xlsx                 # Test data
├── albert_saved_model/       # Saved model + tokenizer (generated after training)
├── best_albert_weights.pt    # Best model weights (generated after training)
└── label_encoder.pkl         # Fitted LabelEncoder (generated after training)
```

---

## How It Works

### 1. Data Preprocessing

Tweets are cleaned with a custom `clean_tweet()` function that:
- Removes URLs and @mentions
- Strips hashtag symbols and non-alphabetic characters
- Lowercases and normalises whitespace

### 2. Model

- **Base model:** `albert-base-v2` from Hugging Face
- **Task head:** `AlbertForSequenceClassification` with 5 output labels
- **Max token length:** 128
- **Batch size:** 16

### 3. Training

- **Optimizer:** AdamW (`lr=2e-5`, `eps=1e-8`)
- **Scheduler:** Linear warmup (10% of total steps) + linear decay
- **Loss:** CrossEntropyLoss (no explicit class weighting applied to loss, though class weights are computed)
- **Epochs:** 3
- **Gradient clipping:** max norm = 1.0

The best model (by validation accuracy) is saved after each epoch.

### 4. Results

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|-------|------------|-----------|----------|---------|
| 1     | 0.9572     | 60.67%    | 0.6563   | 75.71%  |
| 2     | 0.5449     | 80.85%    | 0.5329   | 81.37%  |
| 3     | 0.3760     | 87.58%    | 0.4555   | **85.33%** |

**Test Accuracy: 79.87%**

```
               precision    recall  f1-score   support

Ext. Negative       0.94      0.83      0.88        18
Ext. Positive       0.84      0.91      0.88        23
     Negative       0.71      0.81      0.75        36
      Neutral       0.84      0.74      0.79        35
     Positive       0.78      0.76      0.77        37

     accuracy                           0.80       149
    macro avg       0.82      0.81      0.81       149
 weighted avg       0.80      0.80      0.80       149
```

---

## Usage

Run the notebook `albert_new.ipynb` end to end. It is divided into two parts:

**Part 1 — Training:** Loads training data, trains ALBERT for 3 epochs, saves the best model to `albert_saved_model/` and weights to `best_albert_weights.pt`.

**Part 2 — Evaluation:** Loads and preprocesses the test set, reloads the best weights, runs inference, and prints accuracy and a full classification report.

> **Note:** If running on Google Colab, set your `HF_TOKEN` in Colab Secrets to avoid rate-limit warnings when downloading model weights.

---

## Loading the Saved Model & Running Predictions

After training, you can reload the model and run predictions on new tweets without retraining:

```python
import torch
import pickle
import re
from transformers import AlbertTokenizer, AlbertForSequenceClassification

# ── Load tokenizer and model ──────────────────────────────────
tokenizer = AlbertTokenizer.from_pretrained('albert_saved_model')
model = AlbertForSequenceClassification.from_pretrained('albert_saved_model')
model.eval()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# ── Load label encoder ────────────────────────────────────────
with open('label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

# ── Clean input text (same as training) ───────────────────────
def clean_tweet(text):
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ── Predict sentiment for a single tweet ─────────────────────
def predict(tweet: str) -> str:
    cleaned = clean_tweet(tweet)
    encoding = tokenizer(
        cleaned,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    input_ids      = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

    pred_idx = torch.argmax(logits, dim=1).item()
    return label_encoder.inverse_transform([pred_idx])[0]

# ── Example ───────────────────────────────────────────────────
tweet = "Supermarkets are running out of food because of panic buying!"
print(predict(tweet))  # e.g. "Negative"
```

> **Tip:** To predict on a batch of tweets, loop over your list and call `predict()` for each, or adapt the `TweetDataset` + `DataLoader` pattern from the notebook for faster batched inference.

---

## Notes

- The label encoder is saved as `label_encoder.pkl` and must be used consistently between training and inference to ensure the same integer-to-sentiment mapping.
- The model checkpoint includes both the weights (`best_albert_weights.pt`) and the full model + tokenizer (`albert_saved_model/`) for easy reloading.
