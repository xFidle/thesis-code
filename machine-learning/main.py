import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoImageProcessor

MODEL_ID = "facebook/dinov2-base"
DATASET = Path(__file__).resolve().parent.parent / "dataset"
TRAIN_DIR = DATASET / "train"
TEST_DIR = DATASET / "validation_partial"
TEST_LABELS_DIR = DATASET / "validation_annotations" / "labels" / "Validation"

EMB_DIM = 128
P, K = 25, 4  # classes per batch, images per class
EPOCHS = 20
LR = 1e-3
MARGIN = 0.2
VAL_FRAC = 0.3  # fraction of real photos (per set) used for validation, rest is test
TOP_K = 3
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --- Data ---

# TODO: preprocessor does weird stuff, should do interpolation manually ()
# TODO: better augmentations, maybe pytorch native?
# TODO: cleanup the code, it is ugly as hell


def list_train(classes: list[str]) -> list:
    return [(p, label, None) for label, cls in enumerate(classes) for p in sorted((TRAIN_DIR / cls).glob("*.png"))]


def list_real(classes: list[str]) -> tuple[list, list]:
    """Real photos split per set by photo (not by box), so boxes of one photo never land in both splits."""
    val, test = [], []
    for label, cls in enumerate(classes):
        if not (TEST_DIR / cls).exists():
            continue
        img_paths = [
            p for p in sorted((TEST_DIR / cls).iterdir()) if (TEST_LABELS_DIR / f"{cls}_{p.stem}.txt").exists()
        ]
        random.shuffle(img_paths)
        n_val = int(len(img_paths) * VAL_FRAC)
        for i, img_path in enumerate(img_paths):
            # YOLO: class x_center y_center width height (normalized); one query per box
            for line in (TEST_LABELS_DIR / f"{cls}_{img_path.stem}.txt").read_text().splitlines():
                box = tuple(map(float, line.split()[1:]))
                (val if i < n_val else test).append((img_path, label, box))
    return val, test


def load_rgb(path: Path, box: tuple | None = None):
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    if box is not None:
        h, w = img.shape[:2]
        xc, yc, bw, bh = box
        x1, y1 = max(int((xc - bw / 2) * w), 0), max(int((yc - bh / 2) * h), 0)
        x2, y2 = min(int((xc + bw / 2) * w), w), min(int((yc + bh / 2) * h), h)
        img = img[y1:y2, x1:x2]
    return img


processor = AutoImageProcessor.from_pretrained(MODEL_ID)
val, test = list_real(sorted(d.name for d in TRAIN_DIR.iterdir() if d.is_dir()))
mean, std = np.array(processor.image_mean), np.array(processor.image_std)
for img, label, box in val:
    crop = load_rgb(img, box)
    pixels = processor(images=crop, return_tensors="pt")["pixel_values"][0].numpy()  # (3, 224, 224), normalized
    shown = (pixels.transpose(1, 2, 0) * std + mean).clip(0, 1)  # undo normalization, CHW -> HWC

    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 4))
    a.imshow(crop)
    a.set_title(f"YOLO crop {crop.shape[1]}x{crop.shape[0]}")
    b.imshow(shown)
    b.set_title("model input 224x224")
    for ax in (a, b):
        ax.axis("off")
    plt.show()

#
#
# def augment(img):
#     """Push clean renders toward real-photo look: loose crop, lighting, blur, sensor noise, JPEG artifacts."""
#     h, w = img.shape[:2]
#     s = random.uniform(0.7, 1.0)
#     ch, cw = int(h * s), int(w * s)
#     y, x = random.randint(0, h - ch), random.randint(0, w - cw)
#     img = img[y : y + ch, x : x + cw]
#
#     hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
#     hsv[..., 1] *= random.uniform(0.6, 1.4)  # saturation
#     hsv[..., 2] = hsv[..., 2] * random.uniform(0.6, 1.4) + random.uniform(-30, 30)  # brightness/contrast
#     img = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
#
#     if random.random() < 0.5:
#         k = random.choice([3, 5])
#         img = cv2.GaussianBlur(img, (k, k), 0)
#     if random.random() < 0.5:
#         # torch RNG is seeded per DataLoader worker, numpy's global one is not
#         noise = torch.randn(img.shape).numpy() * random.uniform(2, 10)
#         img = (img + noise).clip(0, 255).astype(np.uint8)
#     if random.random() < 0.5:
#         _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, random.randint(30, 90)])
#         img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
#     return img
#
#
# class ImageDataset(Dataset):
#     def __init__(self, samples: list, augment: bool = False):
#         self.samples = samples
#         self.augment = augment
#
#     def __len__(self):
#         return len(self.samples)
#
#     def __getitem__(self, i):
#         path, label, box = self.samples[i]
#         img = load_rgb(path, box)
#         if self.augment:
#             img = augment(img)
#         pixels = processor(images=img, return_tensors="pt")["pixel_values"][0]
#         return pixels, label
#
#
# class PKSampler(Sampler):
#     """Each batch holds P classes x K images, so every anchor has in-batch positives."""
#
#     def __init__(self, samples: list):
#         self.by_class = defaultdict(list)
#         for i, (_, label, _) in enumerate(samples):
#             self.by_class[label].append(i)
#         self.n_batches = len(samples) // (P * K)
#
#     def __len__(self):
#         return self.n_batches
#
#     def __iter__(self):
#         for _ in range(self.n_batches):
#             classes = random.sample(list(self.by_class), P)
#             yield [i for c in classes for i in random.sample(self.by_class[c], K)]
#
#
# # --- Model ---
#
#
# class EmbeddingHead(nn.Module):
#     def __init__(self, in_dim: int):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Linear(in_dim, 512),
#             nn.ReLU(),
#             nn.Dropout(0.1),
#             nn.Linear(512, EMB_DIM),
#         )
#
#     def forward(self, x):
#         return F.normalize(self.net(x), dim=-1)
#
#
# def embed(backbone, head, pixels):
#     with torch.no_grad():
#         cls = backbone(pixel_values=pixels).last_hidden_state[:, 0]  # CLS token
#     return head(cls)
#
#
# def batch_hard_triplet_loss(emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
#     """Per anchor: hardest positive (farthest same set) and hardest negative (closest other set) in batch."""
#     # emb is L2-normalized, so squared euclidean distance = 2 - 2 * cosine similarity
#     dist = (2 - 2 * emb @ emb.T).clamp_min(1e-12).sqrt()
#     same = labels[:, None] == labels[None, :]
#     hardest_pos = (dist * same).max(dim=1).values
#     hardest_neg = dist.masked_fill(same, float("inf")).min(dim=1).values
#     return F.relu(hardest_pos - hardest_neg + MARGIN).mean()
#
#
# # --- Evaluation ---
#
#
# @torch.no_grad()
# def embed_all(backbone, head, loader):
#     embs, labels = [], []
#     for pixels, y in loader:
#         embs.append(embed(backbone, head, pixels.to(DEVICE)))
#         labels.append(y.to(DEVICE))
#     return torch.cat(embs), torch.cat(labels)
#
#
# @torch.no_grad()
# def recall_at_k(backbone, head, gallery_loader, query_loader, n_classes: int) -> float:
#     """Gallery = per-class mean embedding; hit if true class is among TOP_K nearest prototypes."""
#     head.eval()
#     g, gy = embed_all(backbone, head, gallery_loader)
#     prototypes = F.normalize(torch.zeros(n_classes, g.shape[1], device=DEVICE).index_add_(0, gy, g), dim=-1)
#     q, qy = embed_all(backbone, head, query_loader)
#     q = F.normalize(q, dim=-1)
#     top = (q @ prototypes.T).topk(TOP_K, dim=1).indices
#     return (top == qy[:, None]).any(dim=1).float().mean().item()
#
#
# # --- Training ---
#
#
# def main():
#     random.seed(SEED)
#     torch.manual_seed(SEED)
#
#     classes = sorted(d.name for d in TRAIN_DIR.iterdir() if d.is_dir())
#     train = list_train(classes)
#     val, test = list_real(classes)
#     print(f"{DEVICE=} classes={len(classes)} train={len(train)} val={len(val)} test={len(test)}")
#
#     train_loader = DataLoader(ImageDataset(train, augment=True), batch_sampler=PKSampler(train), num_workers=4)
#     gallery_loader = DataLoader(ImageDataset(train), batch_size=64, num_workers=4)
#     val_loader = DataLoader(ImageDataset(val), batch_size=64, num_workers=4)
#     test_loader = DataLoader(ImageDataset(test), batch_size=64, num_workers=4)
#
#     backbone = AutoModel.from_pretrained(MODEL_ID).to(DEVICE).eval().requires_grad_(False)
#     head = EmbeddingHead(backbone.config.hidden_size).to(DEVICE)
#     optimizer = torch.optim.AdamW(head.parameters(), lr=LR)
#
#     # Epoch 0 baseline: raw DINOv2 CLS embeddings, no head
#     baseline = recall_at_k(backbone, nn.Identity(), gallery_loader, val_loader, len(classes))
#     print(f"epoch 0/{EPOCHS} (raw DINOv2) val recall@{TOP_K}={baseline:.4f}")
#
#     best = -1.0
#     for epoch in range(EPOCHS):
#         head.train()
#         losses = []
#         for pixels, labels in train_loader:
#             emb = embed(backbone, head, pixels.to(DEVICE))
#             loss = batch_hard_triplet_loss(emb, labels.to(DEVICE))
#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()
#             losses.append(loss.item())
#
#         val_recall = recall_at_k(backbone, head, gallery_loader, val_loader, len(classes))
#         print(f"epoch {epoch + 1}/{EPOCHS} loss={sum(losses) / len(losses):.4f} val recall@{TOP_K}={val_recall:.4f}")
#         if val_recall > best:
#             best = val_recall
#             torch.save(head.state_dict(), "head.pt")
#
#     head.load_state_dict(torch.load("head.pt"))
#     test_recall = recall_at_k(backbone, head, gallery_loader, test_loader, len(classes))
#     print(f"test recall@{TOP_K}={test_recall:.4f}")
#
#
# if __name__ == "__main__":
#     main()
