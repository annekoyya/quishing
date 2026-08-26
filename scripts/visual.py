"""
visual.py
---------
Phase 2.2 — Visual feature extraction from QR code PNGs using a CNN
backbone (proposed: frozen MobileNetV2), plus the optional comparison
branches from the checklist (A-E).

Backbones supported via --backbone:
    mobilenet_v2   (proposed, frozen, 1280-dim)      -- default
    mobilenet_v2_finetune_full     (Test A)
    mobilenet_v2_finetune_last2    (Test B)
    resnet18                        (Test C, 512-dim)
    efficientnet_b0                 (Test D, 1280-dim)
    raw_pixels                      (Test E, 69x69 flattened = 4761-dim)

Usage
-----
    python visual.py --manifest data/qr_images/manifest.csv \
                      --imgdir data/qr_images \
                      --out data/features/visual_mobilenet.npy \
                      --labels-out data/features/visual_labels.npy \
                      --backbone mobilenet_v2

Fine-tuning (Tests A/B) additionally needs --epochs and writes a checkpoint
to models/ before extracting the penultimate-layer embeddings.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))
from utils import set_seed, get_logger, GLOBAL_SEED, PATHS  # noqa: E402

logger = get_logger("visual")


# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------
def build_dataset_class():
    """Import torch lazily so scripts that don't need it (structural.py,
    lexical.py) never require the heavy dependency."""
    import torch
    from torch.utils.data import Dataset
    from torchvision import transforms

    class QRImageDataset(Dataset):
        def __init__(self, manifest: pd.DataFrame, imgdir: Path):
            self.manifest = manifest.reset_index(drop=True)
            self.imgdir = imgdir
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])

        def __len__(self):
            return len(self.manifest)

        def __getitem__(self, idx):
            row = self.manifest.iloc[idx]
            img = Image.open(self.imgdir / row["filename"]).convert("RGB")
            x = self.transform(img)
            y = int(row["label"])
            return x, y

    return QRImageDataset, torch


# ----------------------------------------------------------------------
# Backbones
# ----------------------------------------------------------------------
def load_backbone(name: str, torch_module):
    """
    Returns (model, embedding_dim). Model output is the penultimate
    (feature) representation, i.e. the classification head is stripped.
    """
    import torch.nn as nn
    import torchvision.models as tvm

    if name in ("mobilenet_v2", "mobilenet_v2_finetune_full", "mobilenet_v2_finetune_last2"):
        weights = tvm.MobileNet_V2_Weights.IMAGENET1K_V1
        model = tvm.mobilenet_v2(weights=weights)
        model.classifier[1] = nn.Identity()
        dim = 1280

        if name == "mobilenet_v2":  # PROPOSED: frozen
            for p in model.parameters():
                p.requires_grad = False
        elif name == "mobilenet_v2_finetune_full":  # Test A: unfreeze everything
            for p in model.parameters():
                p.requires_grad = True
        elif name == "mobilenet_v2_finetune_last2":  # Test B: unfreeze last 2 blocks only
            for p in model.parameters():
                p.requires_grad = False
            for block in list(model.features)[-2:]:
                for p in block.parameters():
                    p.requires_grad = True

    elif name == "resnet18":  # Test C
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1
        model = tvm.resnet18(weights=weights)
        model.fc = nn.Identity()
        dim = 512
        for p in model.parameters():
            p.requires_grad = False

    elif name == "efficientnet_b0":  # Test D
        weights = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = tvm.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Identity()
        dim = 1280
        for p in model.parameters():
            p.requires_grad = False

    else:
        raise ValueError(f"Unknown backbone: {name}")

    return model, dim


# ----------------------------------------------------------------------
# Fine-tuning loop (Tests A / B)
# ----------------------------------------------------------------------
def finetune(model, torch_module, dataset, epochs: int = 10, lr: float = 1e-4, patience: int = 5,
             val_frac: float = 0.15, batch_size: int = 32, ckpt_path: Path = None):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, random_split

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # Temporary classification head for supervised fine-tuning; discarded
    # after training (we only keep the backbone for embedding extraction).
    head = nn.Linear(list(model.modules())[-1].out_features if hasattr(list(model.modules())[-1], "out_features") else 1280, 1).to(device)

    n_val = int(len(dataset) * val_frac)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val],
                                     generator=torch.Generator().manual_seed(GLOBAL_SEED))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    epochs_no_improve = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch+1}/{epochs} [train]"):
            x, y = x.to(device), y.float().to(device)
            optimizer.zero_grad()
            emb = model(x)
            logits = head(emb).squeeze(-1)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= n_train

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.float().to(device)
                emb = model(x)
                logits = head(emb).squeeze(-1)
                val_loss += criterion(logits, y).item() * x.size(0)
        val_loss /= max(1, n_val)

        logger.info(f"epoch {epoch+1}: train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(f"Early stopping at epoch {epoch+1} (patience={patience})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_path)
        logger.info(f"Saved fine-tuned checkpoint -> {ckpt_path}")

    return model


# ----------------------------------------------------------------------
# Feature extraction (checkpointed to survive a crash mid-run)
# ----------------------------------------------------------------------
def extract_cnn_features(model, torch_module, dataset, batch_size: int = 32,
                          checkpoint_path: Path = None, checkpoint_every: int = 25) -> np.ndarray:
    """Extract features in batches, periodically writing progress to
    checkpoint_path so a crash (segfault, OOM kill, etc.) only loses
    work since the last checkpoint, not the entire run. If checkpoint_path
    already has partial results, resumes from where it left off instead
    of starting over.

    Lowering batch_size trades speed for lower peak memory -- useful on
    machines with limited free RAM (a segfault partway through a large
    run is a common symptom of memory pressure, not necessarily a code
    bug; reducing batch_size from the default 32 to e.g. 8 or 4 is the
    first thing to try before assuming something is broken). Also forces
    single-threaded torch and explicitly frees Python/torch memory after
    every batch, both of which reduce peak resident memory on
    memory-constrained machines at some cost to speed. checkpoint_every
    defaults to 25 (not 50) so less work is lost per crash."""
    import gc
    import torch
    from torch.utils.data import DataLoader, Subset

    # Multi-threaded BLAS/MKL kernels inside torch keep extra scratch
    # buffers per thread; on a machine that's already nearly out of free
    # RAM, forcing single-threaded execution trades some speed for a
    # smaller, more predictable memory footprint.
    torch.set_num_threads(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    start_idx = 0
    existing_feats = None
    if checkpoint_path is not None and checkpoint_path.exists():
        existing_feats = np.load(checkpoint_path)
        start_idx = existing_feats.shape[0]
        logger.info(f"Resuming visual extraction from checkpoint: {start_idx}/{len(dataset)} already done.")

    remaining = Subset(dataset, range(start_idx, len(dataset))) if start_idx > 0 else dataset
    loader = DataLoader(remaining, batch_size=batch_size, shuffle=False)

    all_feats = [existing_feats] if existing_feats is not None else []
    batch_count = 0
    with torch.no_grad():
        for x, _ in tqdm(loader, desc="Extracting CNN embeddings", initial=0):
            x = x.to(device)
            emb = model(x)
            all_feats.append(emb.cpu().numpy())
            del x, emb  # release the tensor references immediately rather
                        # than waiting for the next loop iteration to
                        # overwrite them
            batch_count += 1

            if checkpoint_path is not None and batch_count % checkpoint_every == 0:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                merged = np.concatenate(all_feats, axis=0)
                np.save(checkpoint_path, merged)
                # Collapse the list of many small chunks down to one array
                # in memory too, not just on disk -- otherwise the list
                # keeps growing for the whole run regardless of
                # checkpointing, and checkpointing only helps crash
                # recovery, not actual peak memory during a healthy run.
                all_feats = [merged]
                del merged
                gc.collect()
                logger.info(f"Checkpoint saved: {sum(f.shape[0] for f in all_feats)}/{len(dataset)}")

    result = np.concatenate(all_feats, axis=0)
    if checkpoint_path is not None:
        np.save(checkpoint_path, result)  # final checkpoint, in case run() is interrupted right after this
    return result


def extract_raw_pixels(manifest: pd.DataFrame, imgdir: Path, size: int = 69) -> np.ndarray:
    """Test E — flatten grayscale pixels to a raw feature vector, matching
    the Trad & Chehab baseline (69x69 = 4761 dims)."""
    feats = []
    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Raw pixel baseline"):
        img = Image.open(imgdir / row["filename"]).convert("L").resize((size, size))
        feats.append(np.asarray(img, dtype=np.float32).flatten() / 255.0)
    return np.stack(feats, axis=0)


def run(manifest_path: Path, imgdir: Path, out_path: Path, labels_out: Path,
        backbone: str, epochs: int, seed: int = GLOBAL_SEED, batch_size: int = 32):
    set_seed(seed)
    manifest = pd.read_csv(manifest_path)

    if backbone == "raw_pixels":
        features = extract_raw_pixels(manifest, imgdir)
    else:
        QRImageDataset, torch = build_dataset_class()
        dataset = QRImageDataset(manifest, imgdir)
        model, dim = load_backbone(backbone, torch)

        if backbone in ("mobilenet_v2_finetune_full", "mobilenet_v2_finetune_last2"):
            ckpt = PATHS["models"] / f"{backbone}.pth"
            model = finetune(model, torch, dataset, epochs=epochs, ckpt_path=ckpt)

        checkpoint_path = out_path.parent / f".{out_path.stem}_checkpoint.npy"
        features = extract_cnn_features(model, torch, dataset, batch_size=batch_size,
                                          checkpoint_path=checkpoint_path)
        if checkpoint_path.exists():
            checkpoint_path.unlink()  # extraction completed successfully, drop the checkpoint

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, features)
    np.save(labels_out, manifest["label"].to_numpy())
    logger.info(f"Saved {features.shape} visual features -> {out_path}")
    return features


def build_parser():
    p = argparse.ArgumentParser(description="Extract visual (CNN) QR features.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imgdir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--labels-out", type=Path, required=True)
    p.add_argument("--backbone", default="mobilenet_v2",
                    choices=["mobilenet_v2", "mobilenet_v2_finetune_full",
                             "mobilenet_v2_finetune_last2", "resnet18",
                             "efficientnet_b0", "raw_pixels"])
    p.add_argument("--epochs", type=int, default=10, help="Only used for finetune backbones")
    p.add_argument("--batch-size", type=int, default=32,
                    help="Lower (e.g. 8-16) if you hit segfaults/OOM on memory-constrained machines")
    p.add_argument("--seed", type=int, default=GLOBAL_SEED)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args.manifest, args.imgdir, args.out, args.labels_out, args.backbone, args.epochs, args.seed,
        args.batch_size)
