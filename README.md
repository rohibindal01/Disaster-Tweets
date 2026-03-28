# 🌪️ Disaster Tweet Classifier — BERT Fine-Tuning

> Binary text classification using **DistilBERT** (HuggingFace Transformers + PyTorch)  
> Dataset: [NLP Getting Started — Kaggle](https://www.kaggle.com/competitions/nlp-getting-started)

---

## 📌 Problem Statement

Twitter has become an important communication channel during emergencies. This project builds a model that classifies whether a tweet is about a **real disaster** or not — a classic NLP binary classification task.

---

## 🏗️ Architecture

```
Raw Tweet
   │
   ▼
Text Cleaning (URLs, @mentions, special chars)
   │
   ▼
DistilBERT Tokenizer  (max_len=128)
   │
   ▼
DistilBERT Base Uncased  (pretrained)
   │
   ▼
Classification Head  (Linear → 2 classes)
   │
   ▼
Predicted Label: Disaster / Not Disaster
```

**Why DistilBERT?**
- 40% smaller and 60% faster than BERT-base
- Retains 97% of BERT's performance
- Perfect balance for intermediate projects

---

## 📁 Project Structure

```
disaster_tweets_nlp/
├── main.py              ← Full pipeline (download → train → evaluate)
├── requirements.txt
├── README.md
├── data/                ← Auto-created; Kaggle CSVs downloaded here
│   ├── train.csv
│   └── test.csv
└── outputs/             ← Auto-created; all artifacts saved here
    ├── eda.png
    ├── training_curves.png
    ├── confusion_matrix.png
    ├── best_model.pt
    └── tokenizer/
```

---

## ⚙️ Setup & Run

### 1. Clone & install dependencies
```bash
git clone https://github.com/YOUR_USERNAME/disaster-tweet-classifier.git
cd disaster-tweet-classifier
pip install -r requirements.txt
```

### 2. Set up Kaggle API credentials
1. Go to [https://www.kaggle.com/settings](https://www.kaggle.com/settings)
2. Scroll to **API** → click **Create New Token**
3. This downloads `kaggle.json`
4. Move it to `~/.kaggle/kaggle.json`
```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```
5. Accept the competition rules at:  
   [https://www.kaggle.com/competitions/nlp-getting-started](https://www.kaggle.com/competitions/nlp-getting-started)

### 3. Run the full pipeline
```bash
python main.py
```

That's it — the script handles **everything** in one go:
- ✅ Downloads the dataset from Kaggle
- ✅ EDA & visualizations
- ✅ Text cleaning & tokenization
- ✅ Fine-tunes DistilBERT
- ✅ Saves best model checkpoint
- ✅ Prints classification report
- ✅ Shows confusion matrix
- ✅ Runs sample predictions

---

## 📊 Results (Expected)

| Metric    | Value     |
|-----------|-----------|
| Val Accuracy  | ~83–85%   |
| F1-Score (Disaster) | ~0.80–0.82 |
| Epochs    | 4         |
| Batch Size | 32       |

> Results may vary slightly due to random seed and hardware differences.

---

## 🧪 Sample Predictions

```
[🔴 Disaster  97.3%]  "Wildfire breaks out in California, thousands evacuated."
[🟢 Not Disaster  94.1%]  "Just had the best cup of coffee this morning!"
[🔴 Disaster  96.8%]  "Massive earthquake hits Japan causing widespread destruction."
[🟢 Not Disaster  91.5%]  "I love sunny weather and spending time at the beach."
```

---

## 🔧 Hyperparameters

| Parameter      | Value                      |
|----------------|----------------------------|
| Model          | distilbert-base-uncased    |
| Max Token Len  | 128                        |
| Batch Size     | 32                         |
| Epochs         | 4                          |
| Learning Rate  | 2e-5                       |
| Warmup Ratio   | 10%                        |
| Optimizer      | AdamW (weight_decay=0.01)  |
| Scheduler      | Linear + Warmup            |

---

## 📦 Dependencies

- `torch` — Deep learning framework
- `transformers` — DistilBERT model & tokenizer
- `scikit-learn` — Metrics & train/val split
- `pandas / numpy` — Data handling
- `matplotlib / seaborn` — Visualizations
- `kaggle` — Dataset download API

---

## 📄 License

MIT License — free to use, modify, and distribute.
