#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inference for 15kv -> (1kv or 25kv) translation.

Examples:
  # Run on a single image (flat filename style)
  python inference.py --ckpt ./runs/exp_train/best.pt --img ./data/images/15kv/00001_15kv_L.tif --target_kv 1kv --layer L --img_size 256 --out_dir ./outs

  # Run on a folder of 15kv images (any extensions)
  python inference.py --ckpt ./runs/exp_train/best.pt --dir ./data/images/15kv --target_kv 25kv --layer U --img_size 256 --out_dir ./outs

  # Using paired root and auto-discover all 15kv images
  python inference.py --ckpt ./runs/exp_train/best.pt --root ./data/images --target_kv 1kv --layer L --img_size 256 --out_dir ./outs

Notes:
- target_kv: one of {1kv, 25kv}
- layer    : one of {L, U}
- Output files keep original basename and append _pred_<target_kv>_<layer>.png
"""

import os
import argparse
from glob import glob
from typing import List, Tuple

import torch
from PIL import Image
from torchvision import transforms

# Import model
from model import ConditionalUNet

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")

def list_images(path: str) -> List[str]:
    if os.path.isfile(path):
        return [path]
    files = []
    for ext in IMG_EXTS:
        files.extend(glob(os.path.join(path, f"*{ext}")))
    return sorted(files)

def make_cond(batch: int, H: int, W: int, target_kv: str, layer: str, device):
    target_kv = target_kv.lower().replace(" ", "")
    layer = layer.upper()
    is_1kv  = 1.0 if target_kv == "1kv" else 0.0
    is_25kv = 1.0 if target_kv == "25kv" else 0.0
    is_L    = 1.0 if layer == "L" else 0.0
    is_U    = 1.0 if layer == "U" else 0.0
    cond = torch.tensor([is_1kv, is_25kv, is_L, is_U], dtype=torch.float32, device=device)
    cond = cond.view(1,4,1,1).expand(batch,4,H,W)
    return cond

def load_image(path: str, img_size: int):
    img = Image.open(path).convert("RGB")
    tfm = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5]),
    ])
    tens = tfm(img).unsqueeze(0)  # [1,3,H,W]
    return tens

def save_tensor_image(t: torch.Tensor, path: str):
    # t in [-1,1], [1,3,H,W]
    t = (t.clamp(-1,1)[0] * 0.5 + 0.5).cpu()
    pil = transforms.ToPILImage()(t)
    pil.save(path)

def infer_on_paths(
    ckpt_path: str,
    inputs: List[str],
    out_dir: str,
    img_size: int,
    target_kv: str,
    layer: str,
    base_c: int = 64,
    device: str = None,
):
    device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(out_dir, exist_ok=True)

    # Load model
    checkpoint = torch.load(ckpt_path, map_location=device)
    # try to read base_c from ckpt args
    if isinstance(checkpoint, dict) and "args" in checkpoint and "base_c" in checkpoint["args"]:
        base_c = checkpoint["args"]["base_c"]
    model = ConditionalUNet(cond_channels=4, base_c=base_c).to(device)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.eval()

    for p in inputs:
        x = load_image(p, img_size).to(device)
        _, _, H, W = x.shape
        cond = make_cond(batch=1, H=H, W=W, target_kv=target_kv, layer=layer, device=device)
        with torch.no_grad():
            y_hat = model(x, cond)
        base = os.path.splitext(os.path.basename(p))[0]
        save_path = os.path.join(out_dir, f"{base}_pred_{target_kv}_{layer}.png")
        save_tensor_image(y_hat, save_path)
        print(f"Saved: {save_path}")

def main():
    ap = argparse.ArgumentParser(description="Inference: 15kv -> (1kv/25kv)")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to best.pt/last.pt")
    # one of the following to provide input images
    ap.add_argument("--img", type=str, default="", help="Single input image path")
    ap.add_argument("--dir", type=str, default="", help="Directory of input images")
    ap.add_argument("--root", type=str, default="", help="If set, uses <root>/15kv/*.{ext}")
    ap.add_argument("--out_dir", type=str, default="./outs")
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--target_kv", type=str, default="1kv", choices=["1kv", "25kv"])
    ap.add_argument("--layer", type=str, default="L", choices=["L", "U"])
    ap.add_argument("--base_c", type=int, default=64)
    ap.add_argument("--device", type=str, default=None, help="cuda or cpu")
    args = ap.parse_args()

    # Collect inputs
    inputs: List[str] = []
    if args.img:
        inputs = list_images(args.img)
    elif args.dir:
        inputs = list_images(args.dir)
    elif args.root:
        inputs = list_images(os.path.join(args.root, "15kv"))
    else:
        raise SystemExit("Please provide --img or --dir or --root.")

    if not inputs:
        raise SystemExit("No input images found.")

    infer_on_paths(
        ckpt_path=args.ckpt,
        inputs=inputs,
        out_dir=args.out_dir,
        img_size=args.img_size,
        target_kv=args.target_kv,
        layer=args.layer,
        base_c=args.base_c,
        device=args.device,
    )

if __name__ == "__main__":
    main()
