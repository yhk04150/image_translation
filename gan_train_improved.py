#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Improved Pix2Pix-style conditional GAN for 15kv -> (1kv or 25kv)

개선사항:
- Perceptual Loss 기본 활성화
- Feature Matching Loss 추가
- Discriminator 학습 빈도 조정 (n_critic)
- Learning Rate Scheduler (Cosine Annealing)
- Mixed Precision Training 지원
- 더 큰 기본 모델 크기

Usage:
  python gan_train_improved.py --root ./data/images --epochs 200 --batch_size 8 \
    --img_size 256 --save_dir ./runs/gan_improved
"""

import os, math, argparse
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.cuda.amp import autocast, GradScaler
from torchvision.transforms.functional import to_pil_image
from PIL import Image, ImageDraw
from tqdm import tqdm

from model import PairedKVLayerDataset, PerceptualLoss

# -----------------------------
# Generator (ResNet)
# -----------------------------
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
    """Input: [B, 3+cond_ch, H, W]  -> Output: [B,3,H,W] in [-1,1]"""
    def __init__(self, cond_ch=4, ngf=64, n_blocks=9):
        super().__init__()
        in_ch = 3 + cond_ch
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_ch, ngf, kernel_size=7, bias=True),
            nn.InstanceNorm2d(ngf), nn.ReLU(True),
        ]
        # downsample x2
        mult = 1
        for _ in range(2):
            model += [
                nn.Conv2d(ngf*mult, ngf*mult*2, 3, 2, 1, bias=True),
                nn.InstanceNorm2d(ngf*mult*2), nn.ReLU(True),
            ]
            mult *= 2
        # residual blocks
        for _ in range(n_blocks):
            model += [ResnetBlock(ngf*mult)]
        # upsample x2
        for _ in range(2):
            model += [
                nn.ConvTranspose2d(ngf*mult, ngf*mult//2, 3, 2, 1, 1, bias=True),
                nn.InstanceNorm2d(ngf*mult//2), nn.ReLU(True),
            ]
            mult //= 2
        model += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, 3, 7), nn.Tanh()]
        self.model = nn.Sequential(*model)

    def forward(self, x, cond):
        return self.model(torch.cat([x, cond], dim=1))

# -----------------------------
# Discriminator (70x70 PatchGAN with Feature Matching)
# -----------------------------
class NLayerDiscriminator(nn.Module):
    """Input: concat([x, y], cond) -> logits [B,1,h',w'] + features"""
    def __init__(self, cond_ch=4, ndf=64, n_layers=3):
        super().__init__()
        in_ch = 3 + 3 + cond_ch
        kw = 4; padw = 1
        
        # 각 레이어를 개별적으로 저장하여 중간 features 추출 가능하게
        self.layers = nn.ModuleList()
        
        # Initial layer
        self.layers.append(nn.Conv2d(in_ch, ndf, kw, 2, padw))
        self.layers.append(nn.LeakyReLU(0.2, True))
        
        nf_mult = 1
        for n in range(1, n_layers):
            nf_prev = nf_mult
            nf_mult = min(2**n, 8)
            self.layers.append(nn.Conv2d(ndf*nf_prev, ndf*nf_mult, kw, 2, padw, bias=False))
            self.layers.append(nn.InstanceNorm2d(ndf*nf_mult))
            self.layers.append(nn.LeakyReLU(0.2, True))
        
        nf_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        self.layers.append(nn.Conv2d(ndf*nf_prev, ndf*nf_mult, kw, 1, padw, bias=False))
        self.layers.append(nn.InstanceNorm2d(ndf*nf_mult))
        self.layers.append(nn.LeakyReLU(0.2, True))
        
        # Final layer
        self.layers.append(nn.Conv2d(ndf*nf_mult, 1, kw, 1, padw))

    def forward(self, x, y, cond, return_features=False):
        inp = torch.cat([x, y, cond], dim=1)
        
        if not return_features:
            h = inp
            for layer in self.layers:
                h = layer(h)
            return h
        
        # Feature Matching을 위한 중간 features 반환
        features = []
        h = inp
        for layer in self.layers:
            h = layer(h)
            if isinstance(layer, nn.LeakyReLU):
                features.append(h)
        
        return h, features

# -----------------------------
# Utils
# -----------------------------
def ensure_dir(p): os.makedirs(p, exist_ok=True)
def set_seed(seed=42):
    import random
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
def denorm(t): return (t.clamp(-1,1)*0.5+0.5)

def save_labeled_grid(x, yhat, y, cond, meta, path, n=8, nrow=4):
    """라벨 오버레이 + 패딩 0 (INPUT / PRED / GT)"""
    W = H = None
    tiles = []
    n = min(n, x.size(0))
    for i in range(n):
        is_1 = cond[i,0,0,0].item() > 0.5
        is_25 = cond[i,1,0,0].item() > 0.5
        kv = "1kv" if is_1 else ("25kv" if is_25 else "?")
        layer = "L" if cond[i,2,0,0].item() > 0.5 else "U"
        triplet = [
            ("INPUT 15kV " + layer,  denorm(x[i])),
            (f"PRED → {kv} {layer}", denorm(yhat[i])),
            (f"GT {kv} {layer}",     denorm(y[i])),
        ]
        for txt, t in triplet:
            pil = to_pil_image(t.cpu())
            if W is None: W, H = pil.width, pil.height
            draw = ImageDraw.Draw(pil)
            draw.rectangle([(0,0),(pil.width,24)], fill=(0,0,0,160))
            draw.text((6,4), txt, fill=(255,255,255))
            tiles.append(pil)
    cols = min(nrow, n); rows = 3
    canvas = Image.new("RGB", (cols*W, rows*H), (128,128,128))
    for c in range(cols):
        canvas.paste(tiles[c*3 + 0], (c*W, 0*H))
        canvas.paste(tiles[c*3 + 1], (c*W, 1*H))
        canvas.paste(tiles[c*3 + 2], (c*W, 2*H))
    canvas.save(path)

# -----------------------------
# Training
# -----------------------------
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    set_seed(args.seed)
    ensure_dir(args.save_dir)

    # Train/Val split
    ds_train_full = PairedKVLayerDataset(root=args.root, img_size=args.img_size, augment=bool(args.augment))
    ds_val_full   = PairedKVLayerDataset(root=args.root, img_size=args.img_size, augment=False)

    val_n = max(1, int(0.05 * len(ds_train_full)))
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(ds_train_full), generator=g)
    val_idx = perm[:val_n].tolist()
    train_idx = perm[val_n:].tolist()

    train_ds = Subset(ds_train_full, train_idx)
    val_ds   = Subset(ds_val_full,   val_idx)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=True)

    # Models
    G = ResnetGenerator(cond_ch=4, ngf=args.ngf, n_blocks=args.n_resblocks).to(device)
    D = NLayerDiscriminator(cond_ch=4, ndf=args.ndf).to(device)

    # Optimizers
    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    # Schedulers
    scheduler_G = torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, args.epochs)
    scheduler_D = torch.optim.lr_scheduler.CosineAnnealingLR(opt_D, args.epochs)

    # Loss functions
    bce = nn.BCEWithLogitsLoss()
    l1  = nn.L1Loss()
    percept = PerceptualLoss().to(device) if args.use_perceptual else None

    # Mixed Precision
    scaler_G = GradScaler() if args.amp else None
    scaler_D = GradScaler() if args.amp else None

    start_epoch, best_val = 1, math.inf

    # Resume
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        G.load_state_dict(ckpt['G']); D.load_state_dict(ckpt['D'])
        opt_G.load_state_dict(ckpt['opt_G']); opt_D.load_state_dict(ckpt['opt_D'])
        if 'scheduler_G' in ckpt:
            scheduler_G.load_state_dict(ckpt['scheduler_G'])
            scheduler_D.load_state_dict(ckpt['scheduler_D'])
        start_epoch = ckpt.get('epoch', 0) + 1
        best_val = ckpt.get('val_loss', best_val)
        print(f"Resumed from {args.resume}: epoch={start_epoch-1}")

    for epoch in range(start_epoch, args.epochs+1):
        # ---------- Train ----------
        G.train(); D.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        iteration = 0
        
        for x, y, cond, meta in pbar:
            x, y, cond = x.to(device), y.to(device), cond.to(device)
            
            # -- Discriminator 학습 (n_critic iteration마다) --
            if iteration % args.n_critic == 0:
                with torch.no_grad():
                    y_hat = G(x, cond)
                
                if args.amp:
                    with autocast():
                        d_real = D(x, y, cond)
                        d_fake = D(x, y_hat.detach(), cond)
                        loss_D = 0.5 * (bce(d_real, torch.ones_like(d_real)) + 
                                       bce(d_fake, torch.zeros_like(d_fake)))
                    opt_D.zero_grad(set_to_none=True)
                    scaler_D.scale(loss_D).backward()
                    scaler_D.step(opt_D)
                    scaler_D.update()
                else:
                    d_real = D(x, y, cond)
                    d_fake = D(x, y_hat.detach(), cond)
                    loss_D = 0.5 * (bce(d_real, torch.ones_like(d_real)) + 
                                   bce(d_fake, torch.zeros_like(d_fake)))
                    opt_D.zero_grad(set_to_none=True)
                    loss_D.backward()
                    opt_D.step()
            
            # -- Generator 학습 --
            if args.amp:
                with autocast():
                    y_hat = G(x, cond)
                    
                    # Adversarial loss
                    d_fake, feats_fake = D(x, y_hat, cond, return_features=True)
                    loss_adv = bce(d_fake, torch.ones_like(d_fake))
                    
                    # L1 loss
                    loss_l1 = args.lambda_L1 * l1(y_hat, y)
                    
                    # Feature Matching loss
                    loss_fm = 0
                    if args.lambda_fm > 0:
                        with torch.no_grad():
                            _, feats_real = D(x, y, cond, return_features=True)
                        for ff, fr in zip(feats_fake, feats_real):
                            loss_fm += F.l1_loss(ff, fr)
                        loss_fm = args.lambda_fm * loss_fm / len(feats_fake)
                    
                    # Total G loss
                    loss_G = loss_adv + loss_l1 + loss_fm
                    
                    # Perceptual loss
                    if percept is not None:
                        loss_perc = args.lambda_perc * percept(y_hat, y)
                        loss_G = loss_G + loss_perc
                
                opt_G.zero_grad(set_to_none=True)
                scaler_G.scale(loss_G).backward()
                scaler_G.step(opt_G)
                scaler_G.update()
            else:
                y_hat = G(x, cond)
                
                # Adversarial loss
                d_fake, feats_fake = D(x, y_hat, cond, return_features=True)
                loss_adv = bce(d_fake, torch.ones_like(d_fake))
                
                # L1 loss
                loss_l1 = args.lambda_L1 * l1(y_hat, y)
                
                # Feature Matching loss
                loss_fm = 0
                if args.lambda_fm > 0:
                    with torch.no_grad():
                        _, feats_real = D(x, y, cond, return_features=True)
                    for ff, fr in zip(feats_fake, feats_real):
                        loss_fm += F.l1_loss(ff, fr)
                    loss_fm = args.lambda_fm * loss_fm / len(feats_fake)
                
                # Total G loss
                loss_G = loss_adv + loss_l1 + loss_fm
                
                # Perceptual loss
                if percept is not None:
                    loss_perc = args.lambda_perc * percept(y_hat, y)
                    loss_G = loss_G + loss_perc
                
                opt_G.zero_grad(set_to_none=True)
                loss_G.backward()
                opt_G.step()
            
            iteration += 1
            pbar.set_postfix(
                loss_G=f"{loss_G.item():.4f}",
                loss_D=f"{loss_D.item():.4f}" if iteration % args.n_critic == 0 else "N/A",
                lr=f"{scheduler_G.get_last_lr()[0]:.2e}"
            )

        # Step schedulers
        scheduler_G.step()
        scheduler_D.step()

        # ---------- Validation ----------
        G.eval(); val_loss = 0.0
        with torch.no_grad():
            for x, y, cond, meta in val_loader:
                x, y, cond = x.to(device), y.to(device), cond.to(device)
                y_hat = G(x, cond)
                l = l1(y_hat, y)
                if percept is not None:
                    l = l + args.lambda_perc * percept(y_hat, y)
                val_loss += l.item() * x.size(0)
        val_loss /= len(val_ds)

        # ---------- Save samples ----------
        with torch.no_grad():
            x, y, cond, meta = next(iter(val_loader))
            x, y, cond = x.to(device), y.to(device), cond.to(device)
            y_hat = G(x, cond)
            save_labeled_grid(
                x.cpu(), y_hat.cpu(), y.cpu(), cond.cpu(), meta,
                os.path.join(args.save_dir, f"samples_epoch{epoch:03d}.png"),
                n=min(args.nsample, x.size(0)), nrow=min(args.nrow, x.size(0))
            )

        # ---------- Save checkpoint ----------
        ckpt = {
            'epoch': epoch,
            'G': G.state_dict(), 'D': D.state_dict(),
            'opt_G': opt_G.state_dict(), 'opt_D': opt_D.state_dict(),
            'scheduler_G': scheduler_G.state_dict(),
            'scheduler_D': scheduler_D.state_dict(),
            'args': vars(args), 'val_loss': val_loss,
        }
        torch.save(ckpt, os.path.join(args.save_dir, 'last.pt'))
        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, os.path.join(args.save_dir, 'best.pt'))
        
        print(f"[Epoch {epoch}] val_loss: {val_loss:.4f} | best: {best_val:.4f} | lr: {scheduler_G.get_last_lr()[0]:.2e}")

    print("Training finished.")

# -----------------------------
# CLI
# -----------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Improved Pix2Pix cGAN for 15kv -> (1kv/25kv)")
    
    # Data
    ap.add_argument("--root", type=str, default="./data/images")
    ap.add_argument("--save_dir", type=str, default="./runs/gan_improved")
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--augment", type=int, default=1)
    
    # Training
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--amp", type=int, default=1, help="Use mixed precision training")
    
    # Loss weights
    ap.add_argument("--use_perceptual", type=int, default=1)
    ap.add_argument("--lambda_L1", type=float, default=100.0)
    ap.add_argument("--lambda_perc", type=float, default=1.0)
    ap.add_argument("--lambda_fm", type=float, default=10.0, help="Feature matching weight")
    
    # Model architecture
    ap.add_argument("--ngf", type=int, default=96, help="Generator base channels")
    ap.add_argument("--ndf", type=int, default=96, help="Discriminator base channels")
    ap.add_argument("--n_resblocks", type=int, default=12)
    
    # Training strategy
    ap.add_argument("--n_critic", type=int, default=1, help="Train D every n_critic iterations")
    
    # Resume & visualization
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--nsample", type=int, default=8)
    ap.add_argument("--nrow", type=int, default=4)
    
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    ensure_dir(args.save_dir)
    train(args)


##command  CUDA_VISIBLE_DEVICES=4 python gan_train_improved.py   --root ./data/images   --save_dir ./runs/gan_large   --epochs 200   --batch_size 4   --img_size 768   --ngf 128   --ndf 128   --n_resblocks 8   --lr 1e-4