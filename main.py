"""
===============================================================
 Disaster Tweet Classification — BERT Fine-Tuning (PyTorch)
 Dataset : NLP Getting Started (Kaggle)
 Framework: PyTorch + HuggingFace Transformers
===============================================================
"""

# ── 0. Imports ────────────────────────────────────────────────────────────────
import os
import re
import json
import zipfile
import subprocess
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)

# ── 1. Config ─────────────────────────────────────────────────────────────────
CONFIG = {
    "model_name"    : "distilbert-base-uncased",  # lighter & faster than BERT
    "max_len"       : 128,
    "batch_size"    : 32,
    "epochs"        : 4,
    "lr"            : 2e-5,
    "warmup_ratio"  : 0.1,
    "val_split"     : 0.15,
    "seed"          : 42,
    "data_dir"      : "data/",
    "output_dir"    : "outputs/",
    "model_save"    : "outputs/best_model.pt",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")

os.makedirs(CONFIG["data_dir"],   exist_ok=True)
os.makedirs(CONFIG["output_dir"], exist_ok=True)

torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])


# ── 2. Kaggle Download ────────────────────────────────────────────────────────
def setup_kaggle_credentials():
    """
    Looks for kaggle.json in common locations and sets env vars.
    Place your kaggle.json at ~/.kaggle/kaggle.json  OR
    set env vars KAGGLE_USERNAME and KAGGLE_KEY manually.
    """
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.path.exists(kaggle_json):
        with open(kaggle_json) as f:
            creds = json.load(f)
        os.environ["KAGGLE_USERNAME"] = creds["username"]
        os.environ["KAGGLE_KEY"]      = creds["key"]
        print("[INFO] Kaggle credentials loaded from ~/.kaggle/kaggle.json")
    elif "KAGGLE_USERNAME" in os.environ and "KAGGLE_KEY" in os.environ:
        print("[INFO] Kaggle credentials found in environment variables.")
    else:
        raise EnvironmentError(
            "\n[ERROR] Kaggle credentials not found!\n"
            "Fix: Download kaggle.json from https://www.kaggle.com/settings\n"
            "     and place it at ~/.kaggle/kaggle.json\n"
            "     OR set env vars KAGGLE_USERNAME and KAGGLE_KEY."
        )


def download_dataset():
    """Download the Disaster Tweets competition dataset via Kaggle CLI."""
    train_path = os.path.join(CONFIG["data_dir"], "train.csv")
    test_path  = os.path.join(CONFIG["data_dir"], "test.csv")

    if os.path.exists(train_path) and os.path.exists(test_path):
        print("[INFO] Dataset already downloaded. Skipping.")
        return

    setup_kaggle_credentials()

    print("[INFO] Downloading dataset from Kaggle …")
    cmd = [
        "kaggle", "competitions", "download",
        "-c", "nlp-getting-started",
        "-p", CONFIG["data_dir"],
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"[ERROR] Kaggle download failed:\n{result.stderr}")

    # Unzip
    for fname in os.listdir(CONFIG["data_dir"]):
        if fname.endswith(".zip"):
            zip_path = os.path.join(CONFIG["data_dir"], fname)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(CONFIG["data_dir"])
            os.remove(zip_path)

    print("[INFO] Dataset downloaded and extracted.")


# ── 3. EDA ────────────────────────────────────────────────────────────────────
def run_eda(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    fig.suptitle("Exploratory Data Analysis — Disaster Tweets", fontsize=14, fontweight="bold")

    # Class distribution
    counts = df["target"].value_counts()
    axes[0].bar(["Not Disaster (0)", "Disaster (1)"], counts.values,
                color=["#4C72B0", "#DD8452"], edgecolor="black")
    axes[0].set_title("Class Distribution")
    axes[0].set_ylabel("Count")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 20, str(v), ha="center", fontweight="bold")

    # Tweet length distribution
    df["tweet_len"] = df["text"].apply(lambda x: len(x.split()))
    axes[1].hist(df[df["target"] == 0]["tweet_len"], bins=30, alpha=0.6,
                 label="Not Disaster", color="#4C72B0", edgecolor="black")
    axes[1].hist(df[df["target"] == 1]["tweet_len"], bins=30, alpha=0.6,
                 label="Disaster", color="#DD8452", edgecolor="black")
    axes[1].set_title("Tweet Length Distribution")
    axes[1].set_xlabel("Word Count")
    axes[1].legend()

    # Missing values
    missing = df[["keyword", "location", "text"]].isnull().sum()
    axes[2].barh(missing.index, missing.values, color=["#55A868", "#C44E52", "#4C72B0"])
    axes[2].set_title("Missing Values per Column")
    axes[2].set_xlabel("Count")

    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG["output_dir"], "eda.png"), dpi=150)
    plt.show()
    print("[INFO] EDA plot saved.")


# ── 4. Preprocessing ──────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Basic tweet cleaning — removes URLs, @mentions, special chars."""
    text = re.sub(r"http\S+|www\S+", "", text)         # URLs
    text = re.sub(r"@\w+", "", text)                    # @mentions
    text = re.sub(r"#", "", text)                       # hashtag symbol
    text = re.sub(r"[^A-Za-z0-9\s'.,!?]", " ", text)  # special chars
    text = re.sub(r"\s+", " ", text).strip()            # extra whitespace
    return text.lower()


def load_and_preprocess():
    """Load CSVs, clean text, return train/val DataFrames."""
    train_df = pd.read_csv(os.path.join(CONFIG["data_dir"], "train.csv"))
    test_df  = pd.read_csv(os.path.join(CONFIG["data_dir"], "test.csv"))

    print(f"[INFO] Train shape: {train_df.shape}  |  Test shape: {test_df.shape}")

    run_eda(train_df)

    # Fill nulls & clean
    for df in [train_df, test_df]:
        df["keyword"]  = df["keyword"].fillna("")
        df["location"] = df["location"].fillna("")
        df["text"]     = df["text"].apply(clean_text)

    # Combine keyword into text for richer context
    train_df["text"] = train_df.apply(
        lambda r: f"{r['keyword']} {r['text']}".strip(), axis=1)
    test_df["text"]  = test_df.apply(
        lambda r: f"{r['keyword']} {r['text']}".strip(), axis=1)

    train_df, val_df = train_test_split(
        train_df,
        test_size=CONFIG["val_split"],
        random_state=CONFIG["seed"],
        stratify=train_df["target"],
    )

    print(f"[INFO] Train: {len(train_df)}  |  Val: {len(val_df)}")
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ── 5. Dataset & DataLoader ───────────────────────────────────────────────────
class TweetDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids"      : encoding["input_ids"].squeeze(0),
            "attention_mask" : encoding["attention_mask"].squeeze(0),
            "label"          : torch.tensor(self.labels[idx], dtype=torch.long),
        }


def build_loaders(train_df, val_df, tokenizer):
    train_ds = TweetDataset(
        train_df["text"].tolist(), train_df["target"].tolist(),
        tokenizer, CONFIG["max_len"])
    val_ds   = TweetDataset(
        val_df["text"].tolist(), val_df["target"].tolist(),
        tokenizer, CONFIG["max_len"])

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"],
                              shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=CONFIG["batch_size"],
                              shuffle=False, num_workers=0)
    return train_loader, val_loader


# ── 6. Training ───────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, scheduler, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attn_mask = batch["attention_mask"].to(DEVICE)
        labels    = batch["label"].to(DEVICE)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attn_mask)
        loss    = criterion(outputs.logits, labels)
        loss.backward()

        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * labels.size(0)
        preds       = outputs.logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attn_mask = batch["attention_mask"].to(DEVICE)
        labels    = batch["label"].to(DEVICE)

        outputs = model(input_ids=input_ids, attention_mask=attn_mask)
        loss    = criterion(outputs.logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds       = outputs.logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return total_loss / total, correct / total, all_preds, all_labels


# ── 7. Plots ──────────────────────────────────────────────────────────────────
def plot_training_curves(history: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Training History", fontsize=14, fontweight="bold")
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], "o-", label="Train Loss", color="#4C72B0")
    axes[0].plot(epochs, history["val_loss"],   "o-", label="Val Loss",   color="#DD8452")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], "o-", label="Train Acc", color="#4C72B0")
    axes[1].plot(epochs, history["val_acc"],   "o-", label="Val Acc",   color="#DD8452")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG["output_dir"], "training_curves.png"), dpi=150)
    plt.show()
    print("[INFO] Training curves saved.")


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Disaster", "Disaster"],
                yticklabels=["Not Disaster", "Disaster"])
    plt.ylabel("True Label"); plt.xlabel("Predicted Label")
    plt.title("Confusion Matrix — Validation Set")
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG["output_dir"], "confusion_matrix.png"), dpi=150)
    plt.show()
    print("[INFO] Confusion matrix saved.")


# ── 8. Main Pipeline ──────────────────────────────────────────────────────────
def main():
    # --- Step 1: Data ---
    download_dataset()
    train_df, val_df, test_df = load_and_preprocess()

    # --- Step 2: Tokenizer & Model ---
    print(f"[INFO] Loading tokenizer & model: {CONFIG['model_name']} …")
    tokenizer = DistilBertTokenizerFast.from_pretrained(CONFIG["model_name"])
    model     = DistilBertForSequenceClassification.from_pretrained(
        CONFIG["model_name"], num_labels=2
    ).to(DEVICE)

    # --- Step 3: DataLoaders ---
    train_loader, val_loader = build_loaders(train_df, val_df, tokenizer)

    # --- Step 4: Optimizer, Scheduler, Loss ---
    total_steps  = len(train_loader) * CONFIG["epochs"]
    warmup_steps = int(total_steps * CONFIG["warmup_ratio"])

    optimizer  = AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=0.01)
    scheduler  = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps,
        num_training_steps=total_steps)
    criterion  = nn.CrossEntropyLoss()

    # --- Step 5: Training Loop ---
    history    = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    print("\n" + "="*60)
    print(" TRAINING START")
    print("="*60)

    for epoch in range(1, CONFIG["epochs"] + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, scheduler, criterion)
        vl_loss, vl_acc, val_preds, val_labels = evaluate(model, val_loader, criterion)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(vl_loss)
        history["val_acc"].append(vl_acc)

        print(f"Epoch {epoch}/{CONFIG['epochs']}  "
              f"| Train Loss: {tr_loss:.4f}  Train Acc: {tr_acc:.4f}  "
              f"| Val Loss: {vl_loss:.4f}  Val Acc: {vl_acc:.4f}")

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), CONFIG["model_save"])
            print(f"  ✔ Best model saved (Val Acc: {best_val_acc:.4f})")

    print("="*60)
    print(f" TRAINING COMPLETE  |  Best Val Accuracy: {best_val_acc:.4f}")
    print("="*60 + "\n")

    # --- Step 6: Evaluation & Reports ---
    plot_training_curves(history)

    # Reload best model for final evaluation
    model.load_state_dict(torch.load(CONFIG["model_save"], map_location=DEVICE))
    _, _, val_preds, val_labels = evaluate(model, val_loader, criterion)

    print("\n── Classification Report ──────────────────────────────────")
    print(classification_report(val_labels, val_preds,
                                target_names=["Not Disaster", "Disaster"]))

    plot_confusion_matrix(val_labels, val_preds)

    # --- Step 7: Save tokenizer config ---
    tokenizer.save_pretrained(os.path.join(CONFIG["output_dir"], "tokenizer"))
    print(f"[INFO] Tokenizer saved to {CONFIG['output_dir']}tokenizer/")

    # --- Step 8: Sample Predictions ---
    print("\n── Sample Predictions ─────────────────────────────────────")
    samples = [
        "Wildfire breaks out in California, thousands evacuated immediately.",
        "I love sunny weather and spending time at the beach with friends.",
        "Massive earthquake hits Japan causing widespread destruction.",
        "Just had the best cup of coffee this morning, feeling great!",
    ]
    model.eval()
    label_map = {0: "🟢 Not Disaster", 1: "🔴 Disaster"}
    with torch.no_grad():
        for tweet in samples:
            cleaned = clean_text(tweet)
            enc = tokenizer(cleaned, return_tensors="pt",
                            max_length=CONFIG["max_len"],
                            padding="max_length", truncation=True)
            logits = model(
                input_ids=enc["input_ids"].to(DEVICE),
                attention_mask=enc["attention_mask"].to(DEVICE),
            ).logits
            pred  = logits.argmax(dim=1).item()
            conf  = torch.softmax(logits, dim=1).max().item()
            print(f"  [{label_map[pred]}  {conf*100:.1f}%]  \"{tweet[:70]}\"")

    print("\n[DONE] All outputs saved to", CONFIG["output_dir"])


if __name__ == "__main__":
    main()
