
import os
import math
import argparse
from typing import List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import utils as vutils
from torchvision.transforms.functional import to_pil_image
from tqdm import tqdm
from PIL import Image, ImageDraw

# Import building blocks from model.py
from model import (
    PairedKVLayerDataset,
    ConditionalUNet,
    PerceptualLoss,
)

# -----------------------
# Utils
# -----------------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def make_grid_no_padding(tensors: List[torch.Tensor], nrow: int) -> Image.Image:
    """
    tensors: list of [3,H,W] in [0,1] range (CPU)
    returns PIL Image with no padding between tiles
    """
    assert len(tensors) > 0
    _, H, W = tensors[0].shape
    rows = (len(tensors) + nrow - 1) // nrow
    canvas = Image.new("RGB", (nrow * W, rows * H), (128, 128, 128))
    for i, t in enumerate(tensors):
        r = i // nrow
        c = i % nrow
        pil = to_pil_image(t)
        canvas.paste(pil, (c * W, r * H))
    return canvas

def _denorm(x: torch.Tensor) -> torch.Tensor:
    # [-1,1] -> [0,1]
    return (x.clamp(-1, 1) * 0.5 + 0.5)

# -----------------------
# Training
# -----------------------
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    set_seed(args.seed)
    ensure_dir(args.save_dir)

    # Dataset
    ds = PairedKVLayerDataset(
        root=args.root,
        img_size=args.img_size,
        augment=bool(args.augment),
        include_25kv=True,
        include_1kv=True,
    )
    val_split = max(1, int(0.05 * len(ds)))
    train_len = len(ds) - val_split
    train_ds, val_ds = torch.utils.data.random_split(
        ds, [train_len, val_split],
        generator=torch.Generator().manual_seed(args.seed)
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    # Model & optimizer
    model = ConditionalUNet(cond_channels=4, base_c=args.base_c).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    l1 = nn.L1Loss()
    percept = PerceptualLoss().to(device) if args.use_perceptual else None

    start_epoch = 1
    best_val = math.inf

    # Resume if requested
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        if not args.reset_opt and "opt" in ckpt:
            opt.load_state_dict(ckpt["opt"])
        if "epoch" in ckpt:
            start_epoch = int(ckpt["epoch"]) + 1
        if "val_loss" in ckpt:
            best_val = float(ckpt["val_loss"])
        print(f"Resumed from {args.resume}: epoch={start_epoch-1}, best_val={best_val:.4f}")

    for epoch in range(start_epoch, args.epochs + 1):
        # -------- Train --------
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for x, y, cond, meta in pbar:
            x, y, cond = x.to(device), y.to(device), cond.to(device)
            y_hat = model(x, cond)

            loss = l1(y_hat, y)
            if percept is not None:
                loss = loss + args.perc_weight * percept(y_hat, y)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            running += loss.item() * x.size(0)

            # optional: 배치 내 분포 간단 표기
            pbar.set_postfix(loss=float(loss.item()),
                             p1kv=float(cond[:,0].mean().item()),
                             p25=float(cond[:,1].mean().item()),
                             pL=float(cond[:,2].mean().item()))

        train_loss = running / train_len

        # -------- Val --------
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y, cond, meta in val_loader:
                x, y, cond = x.to(device), y.to(device), cond.to(device)
                y_hat = model(x, cond)
                loss = l1(y_hat, y)
                if percept is not None:
                    loss = loss + args.perc_weight * percept(y_hat, y)
                val_loss += loss.item() * x.size(0)
        val_loss /= len(val_ds)

        # -------- Save labeled samples (no padding) --------
        with torch.no_grad():
            x, y, cond, meta = next(iter(val_loader))
            x, y, cond = x.to(device), y.to(device), cond.to(device)
            y_hat = model(x, cond)

            n = min(args.nsample, x.size(0))
            nrow = min(args.nrow, n)

            tiles: List[torch.Tensor] = []
            labels: List[str] = []
            # triplet per sample: INPUT(15kV), PRED(→target), GT(target)
            for i in range(n):
                is_1kv  = cond[i,0,0,0].item() > 0.5
                is_25kv = cond[i,1,0,0].item() > 0.5
                target_kv = "1kv" if is_1kv else ("25kv" if is_25kv else "?")
                layer = "L" if cond[i,2,0,0].item() > 0.5 else "U"

                triplet = [
                    ("INPUT 15kV " + layer,  _denorm(x[i].cpu())),
                    (f"PRED → {target_kv} {layer}", _denorm(y_hat[i].cpu())),
                    (f"GT {target_kv} {layer}", _denorm(y[i].cpu())),
                ]
                for txt, t in triplet:
                    # 라벨을 이미지 상단에 얹되, 테두리/패딩 없이 저장
                    pil = to_pil_image(t)
                    draw = ImageDraw.Draw(pil)
                    draw.rectangle([(0,0),(pil.width, 24)], fill=(0,0,0,160))
                    draw.text((6,4), txt, fill=(255,255,255))
                    tiles.append(torch.from_numpy(torch.ByteTensor(bytearray(pil.tobytes()))\
                                  .numpy()).view(pil.height, pil.width, 3).permute(2,0,1).float()/255.0)
                    labels.append(txt)

            grid_img = make_grid_no_padding(tiles, nrow=nrow)
            grid_path = os.path.join(args.save_dir, f"samples_epoch{epoch:03d}_labeled.png")
            grid_img.save(grid_path)

            # meta 저장
            meta_path = os.path.join(args.save_dir, f"samples_epoch{epoch:03d}_meta.txt")
            with open(meta_path, "w") as f:
                f.write("Row order per sample: INPUT(15kV), PRED(→target), GT(target)\n")
                for i in range(n):
                    is_1kv  = cond[i,0,0,0].item() > 0.5
                    is_25kv = cond[i,1,0,0].item() > 0.5
                    target_kv = "1kv" if is_1kv else ("25kv" if is_25kv else "?")
                    layer = "L" if cond[i,2,0,0].item() > 0.5 else "U"
                    fname = meta["filename"][i]
                    f.write(f"[{i}] filename={fname} target={target_kv} layer={layer}\n")

        # -------- Save checkpoints --------
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "args": vars(args),
            "val_loss": val_loss,
        }
        torch.save(ckpt, os.path.join(args.save_dir, "last.pt"))
        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, os.path.join(args.save_dir, "best.pt"))

        print(f"Epoch {epoch}: train {train_loss:.4f} | val {val_loss:.4f} | best {best_val:.4f}")

    print("Training complete.")

# -----------------------
# CLI
# -----------------------
def parse_args():
    p = argparse.ArgumentParser(description="Train conditional 15kv -> (1kv/25kv) translator")
    p.add_argument("--root", type=str, default="./data/images", help="Root folder containing 1kv/15kv/25kv subfolders or flat-named files")
    p.add_argument("--save_dir", type=str, default="./runs/train", help="Where to save checkpoints and samples")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--base_c", type=int, default=64, help="Base channels for U-Net")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--augment", type=int, default=1, help="Use random flips/rotations (rotation fill 색은 model.py에서 조정)")
    p.add_argument("--cpu", action="store_true", help="Force CPU")
    p.add_argument("--use_perceptual", type=int, default=0, help="Add VGG perceptual loss")
    p.add_argument("--perc_weight", type=float, default=0.1, help="Weight of perceptual loss if enabled")
    p.add_argument("--seed", type=int, default=42)
    # resume / reset
    p.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume from")
    p.add_argument("--reset_opt", action="store_true", help="Ignore optimizer state when resuming")
    # sample grid options
    p.add_argument("--nsample", type=int, default=8, help="#validation samples to visualize per epoch")
    p.add_argument("--nrow", type=int, default=4, help="#columns in labeled grid")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    ensure_dir(args.save_dir)
    train(args)