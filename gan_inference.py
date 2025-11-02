#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Image Translation Inference (15kv -> 1kv/25kv, L/U) supporting both U-Net and GAN checkpoints.
"""
import os
import argparse
from glob import glob
from typing import List

import torch
from PIL import Image
from torchvision import transforms

from model import ConditionalUNet  # U-Net

import torch.nn as nn

class ResnetBlock(nn.Module):
    def __init__(self, dim, use_bias=True):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, bias=use_bias),
            nn.InstanceNorm2d(dim),
            nn.ReLU(True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, bias=use_bias),
            nn.InstanceNorm2d(dim),
        )
    def forward(self, x): return x + self.block(x)

class ResnetGenerator(nn.Module):
    def __init__(self, cond_ch=4, ngf=64, n_blocks=9):
        super().__init__()
        in_ch = 3 + cond_ch
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_ch, ngf, kernel_size=7, bias=True),
            nn.InstanceNorm2d(ngf), nn.ReLU(True),
        ]
        mult = 1
        for _ in range(2):
            model += [
                nn.Conv2d(ngf*mult, ngf*mult*2, 3, 2, 1, bias=True),
                nn.InstanceNorm2d(ngf*mult*2), nn.ReLU(True),
            ]
            mult *= 2
        for _ in range(n_blocks):
            model += [ResnetBlock(ngf*mult)]
        for _ in range(2):
            model += [
                nn.ConvTranspose2d(ngf*mult, ngf*mult//2, 3, 2, 1, 1, bias=True),
                nn.InstanceNorm2d(ngf*mult//2), nn.ReLU(True),
            ]
            mult //= 2
        model += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, 3, 7), nn.Tanh()]
        self.model = nn.Sequential(*model)
    def forward(self, x, cond): return self.model(torch.cat([x, cond], dim=1))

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

def to_tensor_resize(img_pil: Image.Image, size: int) -> torch.Tensor:
    tfm = transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
    ])
    return tfm(img_pil).unsqueeze(0)

def to_tensor_noscale(img_pil: Image.Image) -> torch.Tensor:
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
    ])
    return tfm(img_pil).unsqueeze(0)

def to_pil_from_tensor(t: torch.Tensor) -> Image.Image:
    t = (t.clamp(-1,1)[0]*0.5+0.5).cpu()
    return transforms.ToPILImage()(t)

def load_model(ckpt_path: str, device, base_c_default=64):
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and 'G' in ckpt:
        args = ckpt.get('args', {})
        ngf = args.get('ngf', 64)
        n_blocks = args.get('n_resblocks', 9)
        model = ResnetGenerator(cond_ch=4, ngf=ngf, n_blocks=n_blocks).to(device)
        model.load_state_dict(ckpt['G'])
        kind = 'gan'
        return model.eval(), kind, args
    else:
        args = ckpt.get('args', {})
        base_c = args.get('base_c', base_c_default)
        model = ConditionalUNet(cond_channels=4, base_c=base_c).to(device)
        state = ckpt.get('model', ckpt)
        model.load_state_dict(state)
        kind = 'unet'
        return model.eval(), kind, args

def tile_infer(img_pil: Image.Image, model, device, target_kv: str, layer: str,
               tile: int, overlap: int) -> Image.Image:
    W, H = img_pil.size
    stride = tile - overlap
    out = torch.zeros(1, 3, H, W, device=device)
    weight = torch.zeros(1, 1, H, W, device=device)

    to_t = transforms.Compose([transforms.ToTensor(),
                               transforms.Normalize([0.5]*3, [0.5]*3)])
    for y0 in range(0, H, stride):
        for x0 in range(0, W, stride):
            y1 = min(y0+tile, H); x1 = min(x0+tile, W)
            crop = img_pil.crop((x0, y0, x1, y1))
            tens = to_t(crop).unsqueeze(0).to(device)
            _, _, h, w = tens.shape
            cond = make_cond(1, h, w, target_kv, layer, device)
            with torch.no_grad():
                pred = model(tens, cond)
            out[:, :, y0:y1, x0:x1] += pred
            weight[:, :, y0:y1, x0:x1] += 1.0
    out = out / weight.clamp_min(1.0)
    return to_pil_from_tensor(out)

def simple_infer(img_pil: Image.Image, model, device, target_kv: str, layer: str, img_size: int, keep_size: bool):
    orig_size = img_pil.size
    x = to_tensor_resize(img_pil, img_size).to(device)
    _,_,H,W = x.shape
    cond = make_cond(1,H,W,target_kv,layer,device)
    with torch.no_grad():
        yhat = model(x, cond)
    out = to_pil_from_tensor(yhat)
    if keep_size and out.size != orig_size:
        out = out.resize(orig_size, Image.BICUBIC)
    return out

def run_on_paths(ckpt: str, paths: List[str], out_dir: str, target_kv: str, layer: str,
                 device: str, img_size: int, keep_size: bool, tile: int, overlap: int,
                 save_grid: bool, grid_n: int):
    device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(out_dir, exist_ok=True)
    model, kind, args = load_model(ckpt, device)
    print(f"[INFO] Loaded checkpoint as {kind}. Saving to: {out_dir}")

    for i, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        if keep_size and tile > 0:
            pred = tile_infer(img, model, device, target_kv, layer, tile, overlap)
        else:
            pred = simple_infer(img, model, device, target_kv, layer, img_size, keep_size)

        base = os.path.splitext(os.path.basename(p))[0]
        out_path = os.path.join(out_dir, f"{base}_pred_{target_kv}_{layer}.png")
        pred.save(out_path)

        if save_grid and i < grid_n:
            from PIL import ImageDraw
            inp = img.resize(pred.size, Image.BICUBIC)
            def caption(im, txt):
                im = im.copy()
                dr = ImageDraw.Draw(im)
                dr.rectangle([(0,0),(im.width,24)], fill=(0,0,0,160))
                dr.text((6,4), txt, fill=(255,255,255))
                return im
            canvas = Image.new("RGB", (pred.width*2, pred.height), (128,128,128))
            canvas.paste(caption(inp, "INPUT 15kV"), (0,0))
            canvas.paste(caption(pred, f"PRED → {target_kv} {layer}"), (pred.width,0))
            canvas.save(os.path.join(out_dir, f"{base}_grid.png"))

        print(f"Saved: {out_path}")

def main():
    ap = argparse.ArgumentParser(description="Image translation inference (U-Net or GAN generator)")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint")
    ap.add_argument("--img", type=str, default="", help="Single input image")
    ap.add_argument("--dir", type=str, default="", help="Directory of input images")
    ap.add_argument("--root", type=str, default="", help="If set, uses <root>/15kv/*")
    ap.add_argument("--out_dir", type=str, default="./outs")
    ap.add_argument("--target_kv", type=str, default="1kv", choices=["1kv","25kv"])
    ap.add_argument("--layer", type=str, default="L", choices=["L","U"])
    ap.add_argument("--img_size", type=int, default=256, help="Model input size for simple inference")
    ap.add_argument("--keep_size", action="store_true", help="Keep original resolution (resize back)")
    ap.add_argument("--tile", type=int, default=0, help="Tile size for sliding-window (use with --keep_size). 0=off")
    ap.add_argument("--overlap", type=int, default=32, help="Tile overlap")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--grid", action="store_true", help="Save small (input|pred) grid for first few images")
    ap.add_argument("--grid_n", type=int, default=8)
    args = ap.parse_args()

    inputs: List[str] = []
    if args.img:
        inputs = list_images(args.img)
    elif args.dir:
        inputs = list_images(args.dir)
    elif args.root:
        inputs = list_images(os.path.join(args.root, "15kv"))
    else:
        raise SystemExit("Provide --img or --dir or --root")

    if not inputs:
        raise SystemExit("No input images found.")

    run_on_paths(args.ckpt, inputs, args.out_dir, args.target_kv, args.layer,
                 args.device, args.img_size, args.keep_size, args.tile, args.overlap,
                 args.grid, args.grid_n)

if __name__ == "__main__":
    main()
