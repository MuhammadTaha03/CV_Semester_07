# Lab 13: Vision Transformer (ViT) vs. CNN
**Roll No:** FA23-BAI-055  |  **d1 = 5, d2 = 5**  |  **Random seed = (5 × 10) + 5 = 55**

Inductive bias, patch shuffling and self-attention dynamics on a 4-class CIFAR-10 subset (Airplane, Automobile, Bird, Cat): 2,000 training and 500 test images.

## 1. Setup and Personal Seed

```python
import time, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import torchvision
import torchvision.transforms as T
import matplotlib.pyplot as plt

D1, D2 = 5, 5
SEED = D1 * 10 + D2   # = 55

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Seed:", SEED, "| Device:", device)
```

**Output:**
```text
Seed: 55 | Device: cpu
```

## 2. Data: 4-class CIFAR-10 subset (2,000 train / 500 test)

```python
CLASSES = [0, 1, 2, 3]   # airplane, automobile, bird, cat
CLASS_NAMES = ["airplane", "automobile", "bird", "cat"]
TRAIN_PER_CLASS = 500    # 4 x 500 = 2000
TEST_PER_CLASS  = 125    # 4 x 125 = 500

train_raw = torchvision.datasets.CIFAR10(root="./data", train=True,  download=True)
test_raw  = torchvision.datasets.CIFAR10(root="./data", train=False, download=True)

def make_subset(dataset, per_class, rng):
    targets = np.array(dataset.targets)
    idx = []
    for new_label, c in enumerate(CLASSES):
        c_idx = np.where(targets == c)[0]
        idx.extend(rng.choice(c_idx, per_class, replace=False))
    idx = np.array(idx)
    rng.shuffle(idx)
    X = torch.tensor(dataset.data[idx]).permute(0, 3, 1, 2).float() / 255.0   # (N,3,32,32)
    y = torch.tensor([CLASSES.index(targets[i]) for i in idx])
    return X, y

rng = np.random.RandomState(SEED)
X_train, y_train = make_subset(train_raw, TRAIN_PER_CLASS, rng)
X_test,  y_test  = make_subset(test_raw,  TEST_PER_CLASS,  rng)

# Normalize with training-set statistics
mean = X_train.mean(dim=(0, 2, 3), keepdim=True)
std  = X_train.std(dim=(0, 2, 3), keepdim=True)
X_train = (X_train - mean) / std
X_test  = (X_test  - mean) / std

print("Train:", X_train.shape, "| Test:", X_test.shape)
print("Train class counts:", torch.bincount(y_train).tolist())
print("Test class counts :", torch.bincount(y_test).tolist())

BATCH = 64
g = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH, shuffle=True, generator=g)
```

**Output:**
```text
Train: torch.Size([2000, 3, 32, 32]) | Test: torch.Size([500, 3, 32, 32])
Train class counts: [500, 500, 500, 500]
Test class counts : [125, 125, 125, 125]
```

## 3. Corrupted Test Set (Patch-Shuffled)
Every test image is split into a **4 × 4 grid (16 blocks of 8 × 8 pixels)** and the blocks are randomly permuted (a different permutation per image, seeded for reproducibility).

```python
def shuffle_blocks(x, grid=4, seed=SEED):
    """x: (N,C,H,W). Split into grid x grid blocks and randomly permute them per image."""
    N, C, H, W = x.shape
    bh, bw = H // grid, W // grid
    gen = torch.Generator().manual_seed(seed)
    # (N,C,grid,bh,grid,bw) -> (N,grid,grid,C,bh,bw) -> (N,grid*grid,C,bh,bw)
    blocks = x.reshape(N, C, grid, bh, grid, bw).permute(0, 2, 4, 1, 3, 5).reshape(N, grid * grid, C, bh, bw)
    out = torch.empty_like(blocks)
    for i in range(N):
        perm = torch.randperm(grid * grid, generator=gen)
        out[i] = blocks[i][perm]
    # back to (N,C,H,W)
    out = out.reshape(N, grid, grid, C, bh, bw).permute(0, 3, 1, 4, 2, 5).reshape(N, C, H, W)
    return out

X_test_shuf = shuffle_blocks(X_test)

def denorm(x): return (x * std + mean).clamp(0, 1)

fig, ax = plt.subplots(2, 6, figsize=(14, 5))
for i in range(6):
    ax[0, i].imshow(denorm(X_test[i:i+1])[0].permute(1, 2, 0)); ax[0, i].set_title(f"Original: {CLASS_NAMES[y_test[i]]}", fontsize=9); ax[0, i].axis("off")
    ax[1, i].imshow(denorm(X_test_shuf[i:i+1])[0].permute(1, 2, 0)); ax[1, i].set_title("Shuffled", fontsize=9); ax[1, i].axis("off")
plt.tight_layout(); plt.show()
```

![output](images/sample_original_vs_shuffled.png)

## 4. Model A: Standard CNN (3 × [Conv2D → ReLU → MaxPool] + Linear head)

```python
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),  nn.ReLU(), nn.MaxPool2d(2),   # 32 -> 16
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16 -> 8
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 8 -> 4
        )
        self.classifier = nn.Linear(64 * 4 * 4, num_classes)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.flatten(1))
```

## 5. Model B: Mini-ViT
32 × 32 image → non-overlapping 4 × 4 patches (8 × 8 = **64 patches**), embedding dimension **D = 32**, **2** Transformer encoder blocks, **2** attention heads, a learnable [CLS] token and learnable positional embeddings.

```python
class MiniViT(nn.Module):
    def __init__(self, img_size=32, patch=4, in_ch=3, dim=32, depth=2, heads=2, mlp_dim=64, num_classes=4, use_pos=True):
        super().__init__()
        self.num_patches = (img_size // patch) ** 2          # 64
        # Patch embedding: equivalent to flatten each 4x4x3 patch and apply a linear layer
        self.patch_embed = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, dim), requires_grad=use_pos)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=mlp_dim,
                                           dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)   # (B,64,D)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed       # (B,65,D)
        x = self.encoder(x)
        return self.head(self.norm(x[:, 0]))                  # classify from [CLS]

def count_params(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)
```

## 6. Training and Evaluation Utilities

```python
EPOCHS = 10

@torch.no_grad()
def evaluate(model, X, y, bs=250):
    model.eval()
    correct = 0
    for i in range(0, len(X), bs):
        xb, yb = X[i:i+bs].to(device), y[i:i+bs].to(device)
        correct += (model(xb).argmax(1) == yb).sum().item()
    return 100.0 * correct / len(X)

def train_model(model, name, lr=1e-3, epochs=EPOCHS):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if device.type == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, correct, n = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(xb)
            correct += (out.argmax(1) == yb).sum().item()
            n += len(xb)
        print(f"[{name}] Epoch {ep:2d}/{epochs} | loss {tot_loss/n:.4f} | train acc {100*correct/n:.2f}%")
    if device.type == "cuda": torch.cuda.synchronize()
    return time.time() - t0
```

## 7. Train Model A (CNN)

```python
set_seed()
cnn = SimpleCNN()
cnn_params = count_params(cnn)
cnn_time = train_model(cnn, "CNN")
cnn_orig = evaluate(cnn, X_test, y_test)
cnn_shuf = evaluate(cnn, X_test_shuf, y_test)
print(f"\nCNN | params {cnn_params:,} | time {cnn_time:.1f}s | original {cnn_orig:.2f}% | shuffled {cnn_shuf:.2f}%")
```

**Output:**
```text
[CNN] Epoch  1/10 | loss 1.2092 | train acc 44.85%
[CNN] Epoch  2/10 | loss 0.9785 | train acc 59.85%
[CNN] Epoch  3/10 | loss 0.8907 | train acc 63.80%
[CNN] Epoch  4/10 | loss 0.7363 | train acc 70.15%
[CNN] Epoch  5/10 | loss 0.6737 | train acc 73.85%
[CNN] Epoch  6/10 | loss 0.6241 | train acc 74.85%
[CNN] Epoch  7/10 | loss 0.6213 | train acc 74.35%
[CNN] Epoch  8/10 | loss 0.5685 | train acc 77.50%
[CNN] Epoch  9/10 | loss 0.5496 | train acc 78.50%
[CNN] Epoch 10/10 | loss 0.5114 | train acc 80.75%

CNN | params 27,684 | time 15.8s | original 67.20% | shuffled 42.00%
```

## 8. Train Model B (Mini-ViT)

```python
set_seed()
vit = MiniViT()
vit_params = count_params(vit)
vit_time = train_model(vit, "ViT")
vit_orig = evaluate(vit, X_test, y_test)
vit_shuf = evaluate(vit, X_test_shuf, y_test)
print(f"\nViT | params {vit_params:,} | time {vit_time:.1f}s | original {vit_orig:.2f}% | shuffled {vit_shuf:.2f}%")
```

**Output:**
```text
[ViT] Epoch  1/10 | loss 1.2547 | train acc 43.30%
[ViT] Epoch  2/10 | loss 1.1097 | train acc 52.40%
[ViT] Epoch  3/10 | loss 1.0445 | train acc 57.15%
[ViT] Epoch  4/10 | loss 0.9937 | train acc 60.05%
[ViT] Epoch  5/10 | loss 0.9356 | train acc 62.00%
[ViT] Epoch  6/10 | loss 0.9168 | train acc 63.35%
[ViT] Epoch  7/10 | loss 0.9074 | train acc 62.35%
[ViT] Epoch  8/10 | loss 0.8189 | train acc 67.45%
[ViT] Epoch  9/10 | loss 0.8099 | train acc 67.90%
[ViT] Epoch 10/10 | loss 0.8058 | train acc 68.05%

ViT | params 20,964 | time 25.6s | original 61.60% | shuffled 60.60%
```

## 9. Required Results Table

```python
results = pd.DataFrame({
    "Evaluation Metric / Experimental Condition": [
        "Total Trainable Parameters",
        "Training Time (10 Epochs)",
        "Accuracy on Original Test Set (%)",
        "Accuracy on Patch-Shuffled Test Set (%)",
        "Accuracy Drop (Δ%)",
    ],
    "Model A (CNN)": [f"{cnn_params:,}", f"{cnn_time:.1f} s", f"{cnn_orig:.2f}", f"{cnn_shuf:.2f}", f"{cnn_orig - cnn_shuf:.2f}"],
    "Model B (Mini-ViT)": [f"{vit_params:,}", f"{vit_time:.1f} s", f"{vit_orig:.2f}", f"{vit_shuf:.2f}", f"{vit_orig - vit_shuf:.2f}"],
})
display(results.style.hide(axis="index"))
results.to_csv("lab13_results.csv", index=False)
```

**Output:**

| Evaluation Metric / Experimental Condition | Model A (CNN) | Model B (Mini-ViT) |
|---|---|---|
| Total Trainable Parameters | 27,684 | 20,964 |
| Training Time (10 Epochs) | 15.8 s | 25.6 s |
| Accuracy on Original Test Set (%) | 67.20 | 61.60 |
| Accuracy on Patch-Shuffled Test Set (%) | 42.00 | 60.60 |
| Accuracy Drop (Δ%) | 25.20 | 1.00 |

```python
labels = ["Original", "Patch-Shuffled"]
x = np.arange(2); w = 0.35
plt.figure(figsize=(6, 4))
b1 = plt.bar(x - w/2, [cnn_orig, cnn_shuf], w, label="CNN")
b2 = plt.bar(x + w/2, [vit_orig, vit_shuf], w, label="Mini-ViT")
plt.bar_label(b1, fmt="%.1f"); plt.bar_label(b2, fmt="%.1f")
plt.xticks(x, labels); plt.ylabel("Test accuracy (%)"); plt.title("CNN vs Mini-ViT: normal vs shuffled test set")
plt.axhline(25, color="gray", ls="--", lw=1, label="Chance (25%)"); plt.legend(); plt.tight_layout(); plt.show()
```

![output](images/accuracy_comparison.png)

## 10. Optional: Quick Observations (write your own after seeing the results)
- Which model has more parameters, and which trained faster?
- Which model has the larger accuracy drop (Δ%) on the shuffled test set, and why?
- Chance level for 4 classes is 25%. How close is each model to chance on shuffled images?

> Note: results vary slightly between runs and hardware, even with a fixed seed. Report the numbers from your final run.


---

## 11. Observations (from this run, CPU, seed = 55)

- **Parameters and speed:** the CNN has more parameters (27,684 vs 20,964) and trained faster (15.8 s vs 25.6 s). Attention over 65 tokens is costlier than small convolutions.
- **Original test set:** the CNN scored higher (67.20% vs 61.60%). This matches the small-data expectation, because the CNN has locality and weight sharing built in.
- **Patch-shuffled test set:** the CNN dropped from 67.20% to 42.00% (Δ = 25.20%). The Mini-ViT dropped only from 61.60% to 60.60% (Δ = 1.00%). Chance level is 25%, so neither model fell to chance.
- **Why the result differs from the usual expectation:** with only 2,000 training images, the ViT likely learned weak positional information and behaved close to a "bag of patches" (permutation-invariant) model that relies on colour and texture statistics. The CNN's linear head and deeper receptive fields depend on where features appear, and shuffling 8×8 blocks creates false edges at block borders and moves features to unexpected locations.
- **Caveat:** this is a single run on a small test set (500 images), so a difference of about 1% is within noise. Different seeds or more training could change the gap.
