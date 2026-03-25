import argparse
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from Model_01_mod import Net

# --------------------------------------------------
# CLI
# --------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--csv_path", type=str, required=True,
                    help="CSV with columns: img_path, question, label")
parser.add_argument("--repetitions", type=int, default=5)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--test_frac", type=float, default=0.2)
parser.add_argument("--output_csv", type=str,
                    default="incremental_finetuning_results.csv")

# early stopping (optional)
parser.add_argument("--early_stopping", action="store_true",
                    help="Enable early stopping")
parser.add_argument("--patience", type=int, default=3,
                    help="Patience for early stopping")

args = parser.parse_args()

# --------------------------------------------------
# Reproducibility
# --------------------------------------------------
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using: {DEVICE}")

# --------------------------------------------------
# Helper functions
# --------------------------------------------------


def get_perception_score(logits):
    """
    Converts model logits to the 1-10 perception scale.
    Formula: 10 * P + 1 * (1 - P)
    """
    prob = torch.sigmoid(logits)
    return 10 * prob + 1 * (1 - prob)

# --------------------------------------------------
# Dataset
# --------------------------------------------------


class PerceptionDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        self.transform = transforms.Compose([
            transforms.Resize((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = row["img_path"].replace(
            "data/svi/", "data/SPECS/svi/"
        )
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)

        raw_label = row["label"]
        # Binary target for the BCE loss function
        binary_label = 1.0 if raw_label >= 5.0 else 0.0
        return img, {
            "binary": torch.tensor(binary_label, dtype=torch.float32),
            "continuous": torch.tensor(raw_label, dtype=torch.float32)
        }


# --------------------------------------------------
# Load data
# --------------------------------------------------
df = pd.read_csv(args.csv_path)
assert {"img_path", "question", "label"}.issubset(df.columns)

questions = sorted(df["question"].unique())

# --------------------------------------------------
# Base model & cached backbone
# --------------------------------------------------
print("Caching pretrained ViT backbone...")
base_model = Net(num_class=1).to(DEVICE)

backbone_cache = {
    k: v.detach().clone()
    for k, v in base_model.model.state_dict().items()
    if not k.startswith("heads.")
}

# binary classification problem
criterion = nn.BCEWithLogitsLoss()  # it's a binary classification problem
results = []

# ==================================================
# Main experiment loop
# ==================================================
for rep in range(args.repetitions):
    print(f"\n========== Repetition {rep+1}/{args.repetitions} ==========")

    for question in questions:
        print(f"\nQuestion: {question}")

        df_q = df[df["question"] == question].sample(
            frac=1, random_state=rep
        )

        n_test = int(len(df_q) * args.test_frac)
        test_df = df_q.iloc[:n_test]
        train_df = df_q.iloc[n_test:]

        test_loader = DataLoader(
            PerceptionDataset(test_df),
            batch_size=args.batch_size,
            shuffle=False,
        )

        # --------------------------------------------------
        # Zero-shot baseline
        # --------------------------------------------------
        base_model.eval()
        all_scores = []
        all_bin_preds = []
        all_bin_targets = []
        all_cont_targets = []

        with torch.no_grad():
            for x, labels in test_loader:
                x = x.to(DEVICE)
                bin_y = labels["binary"].to(DEVICE)
                cont_y = labels["continuous"].to(DEVICE)

                logits = base_model(x).squeeze()

                # Metrics logic
                score = get_perception_score(logits)  # Reconstructed 1-10
                bin_pred = (torch.sigmoid(logits) >=
                            0.5).float()  # 0 or 1 prediction

                all_scores.append(score)
                all_bin_preds.append(bin_pred)
                all_bin_targets.append(bin_y)
                all_cont_targets.append(cont_y)

        # Concatenate and calculate
        baseline_mse = torch.nn.functional.mse_loss(
            torch.cat(all_scores), torch.cat(all_cont_targets)).item()
        baseline_acc = (torch.cat(all_bin_preds) == torch.cat(
            all_bin_targets)).float().mean().item()

        results.append({
            "question": question,
            "repetition": rep,
            "n_samples": 0,
            "model": "baseline",
            "mse": baseline_mse,
            "accuracy": baseline_acc,
        })

        # --------------------------------------------------
        # Incremental budgets
        # --------------------------------------------------
        N_train = len(train_df)
        budgets = list(range(50, N_train, 50)) + [N_train]
        budgets = sorted(set(budgets))

        for n in budgets:
            print(f"  Fine-tuning with n = {n}")

            subset_df = train_df.iloc[:n]

            # Optional validation split
            if args.early_stopping:
                n_val = max(1, int(0.2 * len(subset_df)))
                val_df = subset_df.iloc[:n_val]
                train_sub_df = subset_df.iloc[n_val:]
            else:
                train_sub_df = subset_df

            train_loader = DataLoader(
                PerceptionDataset(train_sub_df),
                batch_size=args.batch_size,
                shuffle=True,
            )

            if args.early_stopping:
                val_loader = DataLoader(
                    PerceptionDataset(val_df),
                    batch_size=args.batch_size,
                    shuffle=False,
                )

            # Restore backbone
            base_model.model.load_state_dict(
                backbone_cache, strict=False
            )

            # Reset head and re-initialize the head with Xavier Uniform
            for m in base_model.model.heads.head.modules():
                if isinstance(m, nn.Linear):
                    # This ensures we use the same distribution as pre-trained Model_01.py
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

            # Freeze backbone
            for p in base_model.model.parameters():
                p.requires_grad = False
            for p in base_model.model.heads.head.parameters():
                p.requires_grad = True

            optimizer = torch.optim.Adam(
                base_model.model.heads.head.parameters(),
                lr=args.lr,
            )

            # --------------------------------------------------
            # Train
            # --------------------------------------------------
            best_val_loss = float("inf")
            epochs_no_improve = 0

            for epoch in range(args.epochs):
                base_model.train()
                for x, labels in train_loader:
                    x = x.to(DEVICE)

                    y = labels["binary"].to(DEVICE)  # Use binary for training

                    optimizer.zero_grad()
                    out = base_model(x).squeeze()
                    loss = criterion(out, y)  # BCE loss
                    loss.backward()
                    optimizer.step()

                # Early stopping
                if args.early_stopping:
                    base_model.eval()
                    vp, vt = [], []

                    with torch.no_grad():
                        for x, labels in val_loader:
                            x = x.to(DEVICE) # Correctly access the binary target
                            y = labels["binary"].to(DEVICE)
                            out = base_model(x).squeeze()
                            vp.append(out)
                            vt.append(y)

                    vp = torch.cat(vp)
                    vt = torch.cat(vt)
                    val_loss = criterion(vp, vt).item()

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        epochs_no_improve = 0
                        best_head = {
                            k: v.detach().clone() # ensure weihts are not modified during training loop
                            for k, v in base_model.model.heads.head.state_dict().items()
                        }
                    else:
                        epochs_no_improve += 1

                    if epochs_no_improve >= args.patience:
                        break

            if args.early_stopping:
                base_model.model.heads.head.load_state_dict(best_head)

            # --------------------------------------------------
            # Evaluate
            # --------------------------------------------------
            base_model.eval()
            all_scores = []      # Reconstructed 1-10 scores
            all_bin_preds = []   # 0 or 1 predictions for accuracy
            all_bin_targets = []  # Ground truth binary labels
            all_cont_targets = []  # Ground truth 0-10 labels
            perceptual_scores, targets = [], []

            with torch.no_grad():
                for x, labels in test_loader:
                    x = x.to(DEVICE)
                    bin_y = labels["binary"].to(DEVICE)
                    cont_y = labels["continuous"].to(DEVICE)

                    logits = base_model(x).squeeze()

                    # calculate the 1-10 reconstructed score
                    score = get_perception_score(logits)

                    # calculate binary prediction (Prob > 0.5)
                    bin_pred = (torch.sigmoid(logits) >= 0.5).float()

                    all_scores.append(score)
                    all_bin_preds.append(bin_pred)
                    all_bin_targets.append(bin_y)
                    all_cont_targets.append(cont_y)

            # Concatenate everything
            preds_1_10 = torch.cat(all_scores)
            preds_binary = torch.cat(all_bin_preds)
            targets_binary = torch.cat(all_bin_targets)
            targets_continuous = torch.cat(all_cont_targets)

            # Calculate Metrics
            mse_val = torch.nn.functional.mse_loss(
                preds_1_10, targets_continuous).item()
            acc_val = (preds_binary == targets_binary).float().mean().item()

            results.append({
                "question": question,
                "repetition": rep,
                "n_samples": n,
                "model": "finetuned",
                "mse": mse_val,
                "accuracy": acc_val
            })

# --------------------------------------------------
# Save results
# --------------------------------------------------
results_df = pd.DataFrame(results)
results_df.to_csv(args.output_csv, index=False)

print("\nExperiment completed.")
print(f"Results saved to: {args.output_csv}")

