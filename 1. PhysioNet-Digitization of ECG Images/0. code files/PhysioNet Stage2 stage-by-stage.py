import sys
sys.path.append('/kaggle/input/physionet-cc3d-package')
!pip install 'connected-components-3d' -q
#================================================================================
import os
import json
import gc
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm
from tqdm import tqdm
#=================================================================================
torch.backends.cudnn.benchmark = True
torch.cuda.empty_cache()
gc.collect()
#=================================================================================
# Settings (메모리 최적화)
IMG_SIZE = (832, 1088)  # 🔥 Original의 1/2 크기로 축소
BATCH_SIZE = 2          # 🔥 4 → 2
GRAD_ACCUM_STEPS = 2    # 🔥 Effective batch = 2*2 = 4
EPOCHS = 30
LR = 1e-4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

BASE_DIR = '/kaggle/input/physionet-ecg-image-digitization'
TRAIN_DIR = '/kaggle/input/physionet-ecg-image-digitization/train'
STAGE0_DIR = '/kaggle/input/physionet-stage0-stage-by-stage/stage0'
STAGE1_DIR = '/kaggle/input/physionet-stage1-stage-by-stage/stage1'
WORKING_DIR = '/kaggle/working/stage2'
os.makedirs(WORKING_DIR, exist_ok=True)
#==================================================================================
# Lead info
LEAD_GROUPS = [
    ['I', 'aVR', 'V1', 'V4'],
    ['II', 'aVL', 'V2', 'V5'],
    ['III', 'aVF', 'V3', 'V6'],
]
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'rhythm']

# Rectified coordinate parameters (scaled)
ORIG_SIZE = (1696, 2176)
SCALE = IMG_SIZE[0] / ORIG_SIZE[0]  # 0.5

X0, X1 = int(0 * SCALE), int(2176 * SCALE)
Y0, Y1 = int(0 * SCALE), int(1696 * SCALE)
ZERO_MV = [int(z * SCALE) for z in [703.5, 987.5, 1271.5, 1531.5]]
MV_TO_PIXEL = 79.0 * SCALE
TIMESPAN = [int(t * SCALE) for t in [118, 2080]]

print(f"   Scaled ZERO_MV: {ZERO_MV}")
print(f"   Scaled TIMESPAN: {TIMESPAN}")
#==================================================================================
### ============================================================================
### GT Pixel Map Generation (simplified)
### ============================================================================

def create_pixel_gt_from_series(series_dict, image_shape=(1696, 2176)):
    """
    Create pixel GT from series data
    series_dict: {lead_name: array}
    returns: (4, H, W) pixel probability map
    """
    H, W = image_shape
    pixel_gt = np.zeros((4, H, W), dtype=np.float32)
    
    t0, t1 = TIMESPAN
    W_valid = t1 - t0
    
    # 각 lead group별로 처리
    for group_idx in range(3):
        leads_in_group = LEAD_GROUPS[group_idx]
        zero_mv = ZERO_MV[group_idx]
        
        # 각 lead의 series를 합침
        combined_series = []
        for lead in leads_in_group:
            if lead in series_dict:
                combined_series.append(series_dict[lead])
        
        if not combined_series:
            continue
            
        combined = np.concatenate(combined_series)
        
        # series → pixel coordinate
        if len(combined) != W_valid:
            # resample
            x_old = np.linspace(0, 1, len(combined))
            x_new = np.linspace(0, 1, W_valid)
            from scipy.interpolate import interp1d
            f = interp1d(x_old, combined, kind='linear', fill_value='extrapolate')
            combined = f(x_new)
        
        # mV → pixel y coordinate
        y_coords = (zero_mv - combined * MV_TO_PIXEL).astype(int)
        y_coords = np.clip(y_coords, 0, H-1)
        
        # 🔥 메모리 최적화: Gaussian spread 범위 축소
        sigma = 2  # 3 → 2
        for x_idx, y in enumerate(y_coords):
            x_real = t0 + x_idx
            if 0 <= x_real < W:
                for dy in range(-6, 7):  # -10~10 → -6~6
                    yy = y + dy
                    if 0 <= yy < H:
                        weight = np.exp(-(dy**2) / (2 * sigma**2))
                        pixel_gt[group_idx, yy, x_real] = max(
                            pixel_gt[group_idx, yy, x_real], 
                            weight
                        )
    
    # rhythm (group 3)
    if 'rhythm' in series_dict or 'II' in series_dict:
        rhythm_series = series_dict.get('rhythm', series_dict.get('II', None))
        if rhythm_series is not None:
            zero_mv = ZERO_MV[3]
            
            if len(rhythm_series) != W_valid:
                x_old = np.linspace(0, 1, len(rhythm_series))
                x_new = np.linspace(0, 1, W_valid)
                from scipy.interpolate import interp1d
                f = interp1d(x_old, rhythm_series, kind='linear', fill_value='extrapolate')
                rhythm_series = f(x_new)
            
            y_coords = (zero_mv - rhythm_series * MV_TO_PIXEL).astype(int)
            y_coords = np.clip(y_coords, 0, H-1)
            
            sigma = 2
            for x_idx, y in enumerate(y_coords):
                x_real = t0 + x_idx
                if 0 <= x_real < W:
                    for dy in range(-6, 7):
                        yy = y + dy
                        if 0 <= yy < H:
                            weight = np.exp(-(dy**2) / (2 * sigma**2))
                            pixel_gt[3, yy, x_real] = max(
                                pixel_gt[3, yy, x_real],
                                weight
                            )
    
    return pixel_gt
#==============================================================================
print("Generating GT pixel maps...")
train_df = pd.read_csv(f'{BASE_DIR}/train.csv')
train_ids = train_df['id'].unique()[:100]  # 처음 100개만

for id_ in tqdm(train_ids, desc='Pixel GT Maps'):
    rect_path = f'{STAGE0_DIR}/{id_}_rect.png'
    
    if not os.path.exists(rect_path):
        continue
    
    signals_csv = f'{TRAIN_DIR}/{id_}/{id_}.csv'
    if not os.path.exists(signals_csv):
        continue
    
    signals_df = pd.read_csv(signals_csv)
    
    series_dict = {}
    for lead in LEADS[:12]:
        if lead in signals_df.columns:
            series_dict[lead] = signals_df[lead].dropna().values
    
    if 'II' in signals_df.columns:
        series_dict['rhythm'] = signals_df['II'].dropna().values
    
    pixel_gt = create_pixel_gt_from_series(series_dict, IMG_SIZE)
    
    # 🔥 메모리 최적화: float16으로 저장
    np.save(f'{WORKING_DIR}/{id_}_pixel_gt.npy', pixel_gt.astype(np.float16))

print(f'✅ Pixel GT maps saved in {WORKING_DIR}')
#===============================================================================
class Stage2Dataset(Dataset):
    def __init__(self, ids, transform=None):
        self.ids = ids
        self.transform = transform or A.Compose([
            A.HorizontalFlip(p=0.5),
            A.GaussNoise(p=0.2),  # 0.3 → 0.2
            A.RandomBrightnessContrast(p=0.2),  # 0.3 → 0.2
            ToTensorV2()
        ])
    
    def __len__(self):
        return len(self.ids)
    
    def __getitem__(self, idx):
        id_ = self.ids[idx]
        
        rect_path = f'{STAGE0_DIR}/{id_}_rect.png'
        img = cv2.imread(rect_path)
        if img is None:
            raise ValueError(f'Missing {rect_path}')
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE[1], IMG_SIZE[0]))
        img = img.astype(np.float32) / 255.0
        
        gt_path = f'{WORKING_DIR}/{id_}_pixel_gt.npy'
        pixel_gt = np.load(gt_path).astype(np.float32)  # float16 → float32
        
        pixel_gt_list = [pixel_gt[i] for i in range(4)]
        
        augmented = self.transform(image=img, masks=pixel_gt_list)
        img_t = augmented['image']
        
        pixel_gt_t = torch.stack([
            torch.from_numpy(m) if isinstance(m, np.ndarray) else m
            for m in augmented['masks']
        ])
        
        return {
            'image': img_t,
            'pixel_gt': pixel_gt_t,
            'id': id_
        }
#===============================================================================
# Split dataset
val_ids = train_ids[-20:]
train_ids = train_ids[:-20]

train_ds = Stage2Dataset(train_ids)
val_ds = Stage2Dataset(val_ids)

train_loader = DataLoader(
    train_ds, 
    batch_size=BATCH_SIZE, 
    shuffle=True, 
    num_workers=2,
    pin_memory=True
)
val_loader = DataLoader(
    val_ds, 
    batch_size=BATCH_SIZE, 
    shuffle=False, 
    num_workers=2,
    pin_memory=True
)
#===============================================================================
class CoordConv(nn.Module):
    def forward(self, x):
        B, C, H, W = x.shape
        y_coords = torch.linspace(-1, 1, H, device=x.device).view(1, 1, H, 1).repeat(B, 1, 1, W)
        x_coords = torch.linspace(-1, 1, W, device=x.device).view(1, 1, 1, W).repeat(B, 1, H, 1)
        coords = torch.cat([y_coords, x_coords], dim=1)
        return torch.cat([x, coords], dim=1)

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch//2, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch//2 + skip_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            # 🔥 크기 자동 맞추기 (더 robust)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x

class Stage2Net(nn.Module):
    def __init__(self):
        super().__init__()
        
        # 🔥 메모리 최적화: ResNet18 사용 (ResNet34 → ResNet18)
        self.encoder = timm.create_model(
            'resnet18',  # resnet34 → resnet18
            pretrained=True, 
            features_only=True
        )
        
        encoder_channels = [64, 64, 128, 256, 512]
        
        self.decoder4 = DecoderBlock(512, 256, 256)
        self.decoder3 = DecoderBlock(256, 128, 128)
        self.decoder2 = DecoderBlock(128, 64, 64)
        self.decoder1 = DecoderBlock(64, 64, 64)
        
        self.coord_conv = CoordConv()
        self.head = nn.Sequential(
            nn.Conv2d(64 + 2, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 4, 1)
        )
    
    def forward(self, batch):
        x = batch['image']
        B, C, H, W = x.shape  # 🔥 원본 크기 기억
        
        features = self.encoder(x)
        
        d4 = self.decoder4(features[4], features[3])
        d3 = self.decoder3(d4, features[2])
        d2 = self.decoder2(d3, features[1])
        d1 = self.decoder1(d2, features[0])
        
        d1_coord = self.coord_conv(d1)
        pixel = self.head(d1_coord)

        # 🔥 원본 크기로 복원
        if pixel.shape[2:] != (H, W):
            pixel = F.interpolate(
                pixel, 
                size=(H, W), 
                mode='bilinear', 
                align_corners=False
            )
        return {'pixel': pixel}

model = Stage2Net().to(DEVICE)
print(f"✅ Model loaded (ResNet18 encoder)")
#===============================================================================
### ============================================================================
### Training
### ============================================================================

optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# Loss with pos_weight for imbalanced data
criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor([10.0]).to(DEVICE)
)

scaler = torch.cuda.amp.GradScaler()

def train_epoch(model, loader, optimizer, criterion, scaler):
    model.train()
    total_loss = 0
    
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(tqdm(loader, desc='Training')):
        imgs = batch['image'].to(DEVICE)
        pixel_gt = batch['pixel_gt'].to(DEVICE)
        
        # 🔥 Mixed Precision Training
        with torch.cuda.amp.autocast():
            output = model({'image': imgs})
            pixel_pred = output['pixel']
            loss = criterion(pixel_pred, pixel_gt)
            loss = loss / GRAD_ACCUM_STEPS  # Gradient accumulation
        
        # Backward
        scaler.scale(loss).backward()
        
        # 🔥 Gradient Accumulation
        if (batch_idx + 1) % GRAD_ACCUM_STEPS == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        total_loss += loss.item() * GRAD_ACCUM_STEPS
        
        # 🔥 메모리 정리
        del imgs, pixel_gt, output, pixel_pred, loss
        torch.cuda.empty_cache()
    
    return total_loss / len(loader)

def validate(model, loader, criterion):
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(loader, desc='Validation'):
            imgs = batch['image'].to(DEVICE)
            pixel_gt = batch['pixel_gt'].to(DEVICE)
            
            # 🔥 Mixed Precision
            with torch.cuda.amp.autocast():
                output = model({'image': imgs})
                pixel_pred = output['pixel']
                loss = criterion(pixel_pred, pixel_gt)
            
            total_loss += loss.item()
            
            # 🔥 메모리 정리
            del imgs, pixel_gt, output, pixel_pred, loss
            torch.cuda.empty_cache()
    
    return total_loss / len(loader)
#===============================================================================
# Training loop
best_loss = float('inf')

print(f"\n{'='*70}")
print(f"🚀 Starting Training (Memory Optimized)")
print(f"{'='*70}\n")

for epoch in range(EPOCHS):
    print(f'\nEpoch {epoch+1}/{EPOCHS}')
    
    train_loss = train_epoch(model, train_loader, optimizer, criterion, scaler)
    val_loss = validate(model, val_loader, criterion)
    
    scheduler.step()
    
    # 🔥 메모리 정리
    gc.collect()
    torch.cuda.empty_cache()
    
    print(f'Train Loss: {train_loss:.4f}')
    print(f'Val Loss: {val_loss:.4f}')
    print(f'LR: {optimizer.param_groups[0]["lr"]:.6f}')
    
    # GPU 메모리 사용량 출력
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f'GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved')
    
    # Save checkpoint
    if val_loss < best_loss:
        best_loss = val_loss
        torch.save({
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'val_loss': val_loss
        }, f'stage2_best.pth')
        print(f'✅ Saved best model (val_loss: {val_loss:.4f})')
    
    if (epoch + 1) % 5 == 0:
        torch.save({
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'val_loss': val_loss
        }, f'stage2_epoch{epoch+1:02d}.pth')

print('\n✅ Training completed!')
print(f'Best val loss: {best_loss:.4f}')