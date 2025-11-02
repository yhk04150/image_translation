
import torch.nn as nn
import os
from glob import glob
from typing import List, Tuple, Dict
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


# ↓↓↓ PerceptualLoss 전체를 이 버전으로 교체 ↓↓↓
class PerceptualLoss(nn.Module):
    """
    VGG16 기반 perceptual loss.
    [-1,1] 범위 이미지를 [0,1] -> VGG 정규화 후 중간 feature L1을 합산.
    torchvision 미존재/실패 시 자동 비활성화(항상 0 반환)로 안전하게 동작.
    """
    def __init__(self, layers=None):
        super().__init__()
        if layers is None:
            layers = ["0", "5", "10", "17"]  # conv1_1, conv2_1, conv3_1, conv4_1 근처
        self.layers = [int(l) for l in layers]

        self.enabled = False
        self.vgg = None
        # 토치비전 가용성 체크
        try:
            from torchvision import models
            try:
                vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
            except Exception:
                vgg = models.vgg16(pretrained=True).features  # 구버전 호환
            for p in vgg.parameters():
                p.requires_grad = False
            self.vgg = vgg
            self.enabled = True
        except Exception:
            # torchvision 사용 불가 -> loss=0 모드
            self.vgg = None
            self.enabled = False

        # VGG 정규화 상수 버퍼
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        # [-1,1] -> [0,1] -> VGG 정규화
        x = (x + 1.0) / 2.0
        if self.enabled:
            x = (x - self.mean) / self.std
        return x

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self.enabled or self.vgg is None:
            # 토치비전 없으면 0 loss
            return input.new_zeros([])
        x = self._prep(input)
        y = self._prep(target)
        loss = 0.0
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            y = layer(y)
            if i in self.layers:
                loss = loss + F.l1_loss(x, y)
        return loss


def _list_images(folder: str) -> List[str]:
    files = []
    for ext in IMG_EXTS:
        files.extend(glob(os.path.join(folder, f"*{ext}")))
    return sorted(files)

    
import os, re
from glob import glob
from typing import List, Tuple, Dict
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")

def _list_images(folder: str) -> List[str]:
    files = []
    for ext in IMG_EXTS:
        files.extend(glob(os.path.join(folder, f"*{ext}")))
    return sorted(files)

# 파일명에서 id/kv/layer를 뽑기 위한 정규식
# 허용 형태: <id>_<kv>_<layer>.<ext>  예) 00012_15kv_L.tif
# 대소문자 무시, kv 앞뒤 공백도 허용
NAME_RE = re.compile(r"^(?P<id>.+?)_(?P<kv>\d+\s*kv)_(?P<layer>[LU])\.[^.]+$", re.IGNORECASE)

def _parse_name(basename: str):
    m = NAME_RE.match(basename)
    if not m:
        return None
    sid = m.group("id")
    kv = m.group("kv").lower().replace(" ", "")  # '15kv'
    layer = m.group("layer").upper()             # 'L' or 'U'
    return sid, kv, layer

class PairedKVLayerDataset(Dataset):
    """
    15kV -> (1kV or 25kV) paired dataset.
    두 가지 레이아웃을 자동 지원:
      (A) layer 하위 폴더: <root>/<kv>/<L|U>/<filename>
      (B) flat 파일명:     <root>/<kv>/<id>_<kv>_<L|U>.<ext>

    __getitem__:
      x  : 15kV 텐서 [-1,1]  [3,H,W]
      y  : 타깃(1kV/25kV) [-1,1] [3,H,W]
      cond: [4,H,W] = [is_1kv,is_25kv,is_L,is_U]
      meta: {"filename", "layer", "target_kv"}
    """
    def __init__(
        self,
        root: str,
        img_size: int = 256,
        augment: bool = True,
        include_1kv: bool = True,
        include_25kv: bool = True,
    ):
        super().__init__()
        self.root = root
        self.img_size = img_size
        self.augment = augment

        # 어떤 레이아웃인지 자동 판별
        # 1) flat 파일명 존재 확인
        flat_15_dir = os.path.join(root, "15kv")
        has_flat = any(_parse_name(os.path.basename(p)) for p in _list_images(flat_15_dir))

        self.samples: List[Tuple[str, str, str, str]] = []  # (src, tgt, layer, tgt_kv)

        if has_flat:
            # --------- (B) flat 파일명 레이아웃 ----------
            # 15kv 폴더의 파일을 기준으로, 같은 id와 layer의 1kv/25kv를 찾음
            fifteen_files = _list_images(flat_15_dir)
            # 빠른 조회용 인덱스: {(kv, layer, id): path}
            index: Dict[Tuple[str,str,str], str] = {}
            for kv in ["1kv", "15kv", "25kv"]:
                dir_kv = os.path.join(root, kv)
                for p in _list_images(dir_kv):
                    b = os.path.basename(p)
                    parsed = _parse_name(b)
                    if not parsed:
                        continue
                    sid, kv_tag, layer = parsed
                    index[(kv_tag, layer, sid)] = p

            for p in fifteen_files:
                b = os.path.basename(p)
                parsed = _parse_name(b)
                if not parsed:
                    continue
                sid, kv_tag, layer = parsed
                if kv_tag != "15kv":
                    continue
                # target kvs
                for tgt_kv in ["1kv", "25kv"]:
                    if tgt_kv == "1kv" and not include_1kv:  continue
                    if tgt_kv == "25kv" and not include_25kv: continue
                    tgt_path = index.get((tgt_kv, layer, sid))
                    if tgt_path and os.path.isfile(tgt_path):
                        self.samples.append((p, tgt_path, layer, tgt_kv))
        else:
            # --------- (A) L/U 하위 폴더 레이아웃 ----------
            for layer in ["L", "U"]:
                src_dir = os.path.join(root, "15kv", layer)
                src_files = [os.path.basename(p) for p in _list_images(src_dir)]
                if not src_files:
                    continue
                for tgt_kv in ["1kv", "25kv"]:
                    if tgt_kv == "1kv" and not include_1kv:  continue
                    if tgt_kv == "25kv" and not include_25kv: continue
                    tgt_dir = os.path.join(root, tgt_kv, layer)
                    tgt_set = set(os.path.basename(p) for p in _list_images(tgt_dir))
                    for fname in src_files:
                        if fname in tgt_set:
                            self.samples.append((
                                os.path.join(src_dir, fname),
                                os.path.join(tgt_dir, fname),
                                layer,
                                tgt_kv
                            ))

        if not self.samples:
            raise RuntimeError(
                f"No paired samples found under {root}. "
                "확인: 파일명이 <id>_<kv>_<L|U>.* 형태로 세 전압(1/15/25kv)에 공통 존재하거나, "
                "L/U 하위 폴더 구조가 올바른지."
            )

        # 변환
        t_list = [transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC)]
        if augment:
            t_list += [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(10),
            ]
        t_list += [transforms.ToTensor()]
        self.to_tensor = transforms.Compose(t_list)
        self.normalize = transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5])

    def __len__(self): return len(self.samples)

    def _open_rgb(self, p: str): return Image.open(p).convert("RGB")

    def __getitem__(self, idx: int):
        src_path, tgt_path, layer, tgt_kv = self.samples[idx]
        x = self.normalize(self.to_tensor(self._open_rgb(src_path)))
        y = self.normalize(self.to_tensor(self._open_rgb(tgt_path)))

        H, W = x.shape[1], x.shape[2]
        is_1kv, is_25kv = float(tgt_kv == "1kv"), float(tgt_kv == "25kv")
        is_L,   is_U    = float(layer == "L"),   float(layer == "U")
        cond = torch.tensor([is_1kv, is_25kv, is_L, is_U], dtype=torch.float32).view(4,1,1).expand(4,H,W)

        meta: Dict[str,str] = {"filename": os.path.basename(src_path), "layer": layer, "target_kv": tgt_kv}
        return x, y, cond, meta

class ConditionalUNet(nn.Module):
    def __init__(self, cond_channels: int = 4, base_c: int = 64):
        super().__init__()
        in_ch = 3 + cond_channels  # 이미지 + 조건 채널

        self.inc   = ConvBlock(in_ch, base_c, use_bn=False)
        self.down1 = Down(base_c,     base_c*2)
        self.down2 = Down(base_c*2,   base_c*4)
        self.down3 = Down(base_c*4,   base_c*8)

        # (1) 보틀넥을 *16으로 올리기
        self.down4 = Down(base_c*8,   base_c*16)

        # (2) Up 경로 채널을 보틀넥에 맞게 조정
        self.up1 = Up(base_c*16, base_c*8)
        self.up2 = Up(base_c*8,  base_c*4)
        self.up3 = Up(base_c*4,  base_c*2)
        self.up4 = Up(base_c*2,  base_c)

        self.outc = nn.Conv2d(base_c, 3, kernel_size=1)

    def forward(self, x, cond):
        x = torch.cat([x, cond], dim=1)  # 조건을 채널로 concat
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x  = self.up1(x5, x4)
        x  = self.up2(x,  x3)
        x  = self.up3(x,  x2)
        x  = self.up4(x,  x1)
        return torch.tanh(self.outc(x))  # [-1,1]


import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, use_bn=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.ReLU(inplace=True),
        ]
        if use_bn:
            layers.insert(1, nn.BatchNorm2d(out_c))
            layers.insert(-1, nn.BatchNorm2d(out_c))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class Down(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block = ConvBlock(in_c, out_c)

    def forward(self, x):
        x = self.pool(x)
        return self.block(x)

class Up(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        # up-sampling halves channels
        self.up = nn.ConvTranspose2d(in_c, in_c // 2, kernel_size=2, stride=2)
        self.block = ConvBlock(in_c, out_c)  # concat(skip, up) -> in_c

    def forward(self, x, skip):
        x = self.up(x)
        # handle odd shapes (pad to match skip)
        diffY = skip.size(2) - x.size(2)
        diffX = skip.size(3) - x.size(3)
        x = F.pad(x, [diffX // 2, diffX - diffX // 2,
                      diffY // 2, diffY - diffY // 2])
        x = torch.cat([skip, x], dim=1)
        return self.block(x)
