from pathlib import Path
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.metrics import roc_auc_score

DATA_ROOT = Path("crc_binary")
BATCH_SIZE = 128
EPOCHS = 3
LR = 3e-4
NUM_WORKERS = 4

def make_loaders():
    # CRC patches are already 224x224; keep transforms minimal for baseline
    train_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(DATA_ROOT / "train", transform=train_tf)
    val_ds   = datasets.ImageFolder(DATA_ROOT / "val",   transform=eval_tf)
    test_ds  = datasets.ImageFolder(DATA_ROOT / "test",  transform=eval_tf)

    # Expect class order: NON then TUM (ImageFolder sorts alphabetically)
    print("Class mapping:", train_ds.class_to_idx)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True)
    return train_loader, val_loader, test_loader

def build_model(device):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model.to(device)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_probs = []
    all_y = []
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        probs = torch.softmax(logits, dim=1)[:, 1]  # P(TUM)

        all_probs.append(probs.detach().cpu().numpy())
        all_y.append(y.detach().cpu().numpy())

        preds = torch.argmax(logits, dim=1)
        correct += (preds == y).sum().item()
        total += y.numel()

    all_probs = np.concatenate(all_probs)
    all_y = np.concatenate(all_y)

    acc = correct / total
    try:
        auc = roc_auc_score(all_y, all_probs)
    except ValueError:
        auc = float("nan")
    return acc, auc

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_loader, val_loader, test_loader = make_loaders()
    model = build_model(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best_val_auc = -1
    best_path = Path("best_resnet18_crc.pt")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_acc, val_auc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch}: train_loss={train_loss:.4f}  val_acc={val_acc:.4f}  val_auc={val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), best_path)

    print("\nLoading best model and evaluating on TEST...")
    model.load_state_dict(torch.load(best_path, map_location=device))
    test_acc, test_auc = evaluate(model, test_loader, device)
    print(f"TEST: acc={test_acc:.4f}  auc={test_auc:.4f}")

if __name__ == "__main__":
    train()
