
import sys
sys.path.append('/kaggle/input/physionet-cc3d-package')

!pip install 'connected-components-3d'

import os
import json
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import cv2
import cc3d

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2

import timm
from tqdm import tqdm

from scipy import ndimage    # fro gaussian

IMG_SIZE = (1152, 1440)   # H, W 
BATCH_SIZE = 4    # ✅ OOM: 8→4 (IMG_SIZE large, 1.6M px *3 *B *float32 ~100MB/batch)
EPOCHS = 30
LR = 1e-4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BASE_DIR = '/kaggle/input/physionet-ecg-image-digitization'
TRAIN_DIR = '/kaggle/input/physionet-ecg-image-digitization/train'
GT_DIR ='/kaggle/input/physionet-prior-stage0'
WORKING_DIR = '/kaggle/working/stage0'
os.makedirs(WORKING_DIR, exist_ok=True)

#-----------------------------------------------------------------------------------------------
# %%writefile post_process.py

import cv2
import cc3d
import numpy as np
import pandas as pd
from scipy.interpolate import griddata
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib

# 상수 정의
NUM_H_LINES = 44
NUM_V_LINES = 57

def ROUND(x):
    if isinstance(x, list):
        return [int(round(xx)) for xx in x]
    else:
        return int(round(x))

def RESIZE(image, resize=0.1):
    return cv2.resize(image, None, fx=resize, fy=resize, interpolation=cv2.INTER_AREA)

def show_image(image, name='image', mode=cv2.WINDOW_AUTOSIZE):
    cv2.namedWindow(name, mode)
    if image.ndim == 3:
        cv2.imshow(name, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if image.ndim == 2:
        cv2.imshow(name, image)

# Visualization
CLUT = np.zeros((256, 1, 3), dtype=np.uint8)
pattern = np.array([
    [255, 0, 0],  # Red
    [0, 255, 0],  # Green
    [0, 0, 255],  # Blue
    [0, 255, 255],
    [255, 0, 255],
    [255, 255, 0],
], dtype=np.uint8)
pattern = np.tile(pattern, (255 // len(pattern) + 1, 1))[:255]
CLUT[1:] = pattern.reshape(255, 1, 3)

def color_line(g, cmap='repeat'):
    lut = cv2.COLORMAP_JET
    
    if cmap == 'repeat':
        zeros = g == 0
        g = (g.astype(np.int32) - 1) % 5 + 1
        g = g.astype(np.uint8)
        g[zeros] = 0
        lut = CLUT
    if cmap == 'red':
        lut = np.zeros((256, 1, 3), dtype=np.uint8)
        red = (1 / (g.max() - g.min()) * 254).astype(np.uint8)
        lut[1:, 0, 0] = red
    if cmap == 'green':
        lut = np.zeros((256, 1, 3), dtype=np.uint8)
        green = (1 / (g.max() - g.min()) * 254).astype(np.uint8)
        lut[1:, 0, 1] = green
    if cmap == 'blue':
        lut = np.zeros((256, 1, 3), dtype=np.uint8)
        blue = (1 / (g.max() - g.min()) * 254).astype(np.uint8)
        lut[1:, 0, 2] = blue
    
    gcolor = cv2.applyColorMap(g.astype(np.uint8), lut)
    return gcolor

def draw_probability(probability):
    gp, gh, gv = probability[0], probability[1], probability[2]
    _3_, H, W = probability.shape
    
    zeros = np.zeros((H, W), dtype=np.uint8)
    mline = np.dstack([zeros, gh, gv])
    mpoint = np.dstack([gp, zeros, zeros])
    return mline, mpoint

def rectify_image(image, gridpoint_xy):
    H, W = 1700, 2200  # reference size (output size)
    
    H1, W1 = image.shape[:2]
    sparse_map = gridpoint_xy / [[[W1 - 1, H1 - 1]]] * 2 - 1
    sparse_map = torch.from_numpy(np.ascontiguousarray(sparse_map.transpose(2, 0, 1))).unsqueeze(0).float()
    dense_map = F.interpolate(sparse_map, size=(H, W), mode='bilinear', align_corners=True)
    distort = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0).float()
    rectified = F.grid_sample(
        distort, dense_map.permute(0, 2, 3, 1), mode='bilinear', padding_mode='border', align_corners=False
    )
    rectified = rectified.data.cpu().numpy()
    rectified = rectified[0].transpose(1, 2, 0).astype(np.uint8)
    return rectified

def probability_to_gridpoint(probability, image=None):
    gp, gh, gv = probability[0], probability[1], probability[2]
    _3_, H, W = probability.shape
    
    # Points CCA
    threshed = (gp > 0.7).astype(np.uint8)
    cc = cc3d.connected_components(threshed, connectivity=26)
    num_components = cc.max()
    
    if num_components > 0:
        stats = cc3d.statistics(cc)
        pcenter = stats['centroids'][1:] if len(stats['centroids']) > 1 else np.array([])
    else:
        pcenter = np.array([])
    
    # Horizontal lines
    hcc = np.zeros((H, W), dtype=np.int32)
    cc_h = cc3d.connected_components((gh > 0.5).astype(np.uint8), connectivity=26)
    cc_h = cc3d.dust(cc_h, threshold=1000, connectivity=26, in_place=False)
    num_h_components = cc_h.max()
    
    if num_h_components > 0:
        # 각 컴포넌트의 크기 계산
        h_component_sizes = []
        h_component_centers = []
        
        for label in range(1, num_h_components + 1):
            mask = (cc_h == label)
            size = mask.sum()
            if size > 0:
                coords = np.argwhere(mask)
                center = coords.mean(axis=0)
                h_component_sizes.append(size)
                h_component_centers.append(center)
        
        if len(h_component_sizes) > 0:
            h_component_sizes = np.array(h_component_sizes)
            h_component_centers = np.array(h_component_centers)
            
            # 크기 기준으로 정렬
            h_indices = np.argsort(h_component_sizes)[::-1][:min(NUM_H_LINES, len(h_component_sizes))]
            hcenter = h_component_centers[h_indices]
            
            # y 좌표 기준으로 정렬
            argsort = np.argsort(hcenter[:, 0])
            
            # hcc 레이블링
            for j, idx in enumerate(argsort):
                original_label = h_indices[idx] + 1
                hcc[cc_h == original_label] = j + 1
            
            actual_h = len(hcenter)
        else:
            actual_h = NUM_H_LINES
            hcenter = np.zeros((actual_h, 2))
    else:
        actual_h = NUM_H_LINES
        hcenter = np.zeros((actual_h, 2))
    
    # Vertical lines
    vcc = np.zeros((H, W), dtype=np.int32)
    cc_v = cc3d.connected_components((gv > 0.5).astype(np.uint8), connectivity=26)
    cc_v = cc3d.dust(cc_v, threshold=1000, connectivity=26, in_place=False)
    num_v_components = cc_v.max()
    
    if num_v_components > 0:
        v_component_sizes = []
        v_component_centers = []
        
        for label in range(1, num_v_components + 1):
            mask = (cc_v == label)
            size = mask.sum()
            if size > 0:
                coords = np.argwhere(mask)
                center = coords.mean(axis=0)
                v_component_sizes.append(size)
                v_component_centers.append(center)
        
        if len(v_component_sizes) > 0:
            v_component_sizes = np.array(v_component_sizes)
            v_component_centers = np.array(v_component_centers)
            
            v_indices = np.argsort(v_component_sizes)[::-1][:min(NUM_V_LINES, len(v_component_sizes))]
            vcenter = v_component_centers[v_indices]
            
            # x 좌표 기준으로 정렬
            argsort_v = np.argsort(vcenter[:, 1])
            
            for i, idx in enumerate(argsort_v):
                original_label = v_indices[idx] + 1
                vcc[cc_v == original_label] = i + 1
            
            actual_v = len(vcenter)
        else:
            actual_v = NUM_V_LINES
            vcenter = np.zeros((actual_v, 2))
    else:
        actual_v = NUM_V_LINES
        vcenter = np.zeros((actual_v, 2))
    
    # Meshing
    grid_xy = np.zeros((max(actual_h, NUM_H_LINES), max(actual_v, NUM_V_LINES), 2), np.float32)
    
    num_p = len(pcenter)
    if num_p > 0 and actual_h > 0 and actual_v > 0:
        for y, x in pcenter:
            uy, ux = ROUND(y), ROUND(x)
            if 0 <= uy < H and 0 <= ux < W:
                j = hcc[uy, ux]
                i = vcc[uy, ux]
                if 0 < j <= actual_h and 0 < i <= actual_v:
                    grid_xy[j - 1, i - 1] = [x, y]
    
    return {'gridpoint_xy': grid_xy, 'vcc': vcc, 'hcc': hcc}
#--------------------------------------------------------------------------------------------------
def generate_pseudo_gt(img_path, save_path, viz=False):   # viz 파라미터 가가
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    # Detect horizontal lines (theta ~0)
    h_lines = cv2.HoughLinesP(img, 1, np.pi/180, threshold=100, minLineLength=int(IMG_SIZE[1]*0.8), maxLineGap=10)
    h_centers = []   # y positions
    if h_lines is not None:
        for line in h_lines:
            x1, y1, x2, y2 = line[0]
            if abs(y2 - y1) < 10:   # horizontal
                h_centers.append((y1 + y2) / 2)
    h_centers = sorted(list(set([int(y) for y in h_centers])))[:44]  # top 44

    # Vertical lines (theta ~pi/2)
    v_lines = cv2.HoughLinesP(img, 1, np.pi/180, threshold=100, minLineLength=int(IMG_SIZE[0]*0.8), maxLineGap=10)
    v_centers = []
    if v_lines is not None:
        for line in v_lines:
            x1, y1, x2, y2 = line[0]
            if abs(x2 - x1) < 10:   # vertical
                v_centers.append((x1 + x2) / 2)
    v_centers = sorted(list(set([int(x) for x in v_centers])))[:57]   # top 57

    # Intersect to grid points(44x57)
    grid_xy = np.zeros((max(len(h_centers), 44), max(len(v_centers), 57), 2))
    for j, hy in enumerate(h_centers):
        for i, vx in enumerate(v_centers):
            grid_xy[j, i] = [vx, hy]      # approx intersect
    np.save(save_path, grid_xy)
    return grid_xy

# Run pseudo GT for train IDs (limit to 100 for demo)
train_df = pd.read_csv(f'{BASE_DIR}/train.csv')
train_ids = train_df['id'].unique()[:100]   # small subset
for id_ in tqdm(train_ids, desc='Pseudo GT'):
    img_path = f'{TRAIN_DIR}/{id_}-0001.png'   # sample PNG per ID
    # gt_path = f'{WORKING_DIR}/{id_}.grid_xy.npy'
    gt_path = f'{GT_DIR}/{id_}.grid_xy.npy'
    if not os.path.exists(gt_path):
        generate_pseudo_gt(img_path, gt_path)
        
#----------------------------------------------------------------------------------------------
def points_to_masks(grid_xy, size):
    """
    grid_xy (44, 57, 2) → 3ch masks: points/gh/gv (3,H,W).
    """
    H, W = size
    gp = np.zeros((H, W))  # points
    gh = np.zeros((H, W))  # h lines
    gv = np.zeros((H, W))  # v lines

    # Points: small gaussians at intersects
    for j in range(grid_xy.shape[0]):
        for i in range(grid_xy.shape[1]):
            x, y = int(grid_xy[j, i, 0]), int(grid_xy[j, i, 1])
            if 0 < x < W and 0 < y < H:
                gp[y, x] = 1   # or ndimage.gaussian_filter
                # # Gaussian blob (better than point)
                # yy, xx = np.ogrid[:H, :W]
                # mask = np.exp(-((yy - y)**2 + (xx -x)**2) / (2 * 2**2))
                # gp = np.maximum(gp, mask)  # max for multi

    # H lines: horizontal strips
    for j, hy in enumerate(grid_xy[:, 0, 1]):    # y from first col
        # gh[int(hy)-2:int(hy)+2, :] = 1              # thick line
        y_start = max(0, int(hy) - 2)
        y_end = min(H, int(hy) + 2)
        gh[y_start:y_end, :] = 1.0

    # V lines: vertical
    for i, vx in enumerate(grid_xy[0, :, 0]):    # x from first row
        # gv[:, int(vx)-2:int(vx)+2] = 1              # thick line
        x_start = max(0, int(vx) - 2)
        x_end = min(W, int(vx) + 2)
        gv[:, x_start:x_end] = 1.0

    return np.stack([gp, gh, gv])        # (3, H, W)


class Stage0Dataset(Dataset):
    def __init__(self, ids, transform=None):
        self.ids = ids
        self.transform = transform or A.Compose([
            # A.Resize(*IMG_SIZE),
            A.HorizontalFlip(p=0.5),
            A.GaussNoise(p=0.3),
            ToTensorV2()
        ])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        id_ = self.ids[idx]
        img_path = f'{TRAIN_DIR}/{id_}/{id_}-0001.png'
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # FIXED: Resize img to IMG_SIZE before masks (match gt)
        img = cv2.resize(img, IMG_SIZE[::-1])  # (W, H)
        img = img.astype(np.float32) / 255.0

        # gt_xy = np.load(f'WORKING_DIR/{id_}.grid_xy.npy')
        gt_xy = np.load(f'{GT_DIR}/{id_}.grid_xy.npy')
        gt_masks = points_to_masks(gt_xy, IMG_SIZE)   # (3, H, W) order → (H,W,3) uint8

        # FIXED: masks to list of 2D (albumentations expects this for multi-mask)
        gt_masks_list = [gt_masks[k].astype(np.float32) for k in range(3)]  # [ (H,W), (H,W), (H,W) ]

        augmented = self.transform(image=img, masks=gt_masks_list)
        img_t = augmented['image']   # (3, H, W)

        mask_tensors = []
        for m in augmented['masks']:
            if isinstance(m, np.ndarray):
                mask_tensors.append(torch.from_numpy(m))
            else:
                mask_tensors.append(m)
        masks_t = torch.stack(mask_tensors)

        return {'image': img_t, 'gt': masks_t}

# Split
valid_ids = train_ids[-20:]
train_ids = train_ids[:-20]
train_ds  = Stage0Dataset(train_ids)
valid_ds  = Stage0Dataset(valid_ids)
train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=2)
valid_loader = DataLoader(valid_ds, BATCH_SIZE, num_workers=2)

class ConvNeXtUNet(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.encoder = timm.create_model('convnext_tiny.fb_in22k', pretrained=True, num_classes=0)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(768, 384, 2, stride=2),   # H/32 → H/16
            nn.ReLU(inplace=True), 
            nn.Conv2d(384, 384, 3, padding=1), nn.ReLU(inplace=True),  # residual-like
            nn.ConvTranspose2d(384, 192, 2, stride=2),    # H/16 → H/8
            nn.ReLU(inplace=True),  # block
            nn.Conv2d(192, 192, 3, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(192, 96, 2, stride=2),  # H/8 → H/4
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, 3, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(96, num_classes, 4, stride=4),  # H/4 → H (adjust for x32 total)
        )

    def forward(self, batch):
        x = batch['image']
        feat = self.encoder.forward_features(x)  # ✅ forward_features: (B,768,H/32,W/32) spatial!
        pred = self.decoder(feat)  # now 4D input OK
        torch.cuda.empty_cache()  # ✅ OOM 방지: per forward clear
        return {'pred': pred}

#----------------------------------------------------------------------------------------------
model = ConvNeXtUNet().to(DEVICE)

opt = optim.AdamW(model.parameters(), lr=LR)
criterion = nn.BCEWithLogitsLoss()
scheduler = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', patience=3)
#----------------------------------------------------------------------------------------------
def train_step(model, loader, opt, criterion, device):
    model.train()
    total_loss = 0
    num_batches = 0
    torch.cuda.empty_cache()  # ✅ start clear
    
    for batch in loader:
        imgs = batch['image'].to(device)
        gts = batch['gt'].to(device)
        outs = model({'image':imgs})['pred']
        loss = criterion(outs,gts)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item()
        num_batches += 1
        # if num_batches % 2 == 0:     # debug every 2 batches
        #     print(f"Batch {num_batches}: Loss {loss.item():.4f}, Memory {torch.cuda.memory_allocated()/1e9:.2f}GB")
        torch.cuda.empty_cache()  # per batch clear
   
    return total_loss / num_batches if num_batches >0 else float('inf')

def validate(model, loader):
    model.eval()
    total_iou = 0
    num_batches = 0
    torch.cuda.empty_cache()
    with torch.no_grad():
        for batch in loader:
            imgs = batch['image'].to(DEVICE)
            gts  = batch['gt'].to(DEVICE)
            preds= model({'image':imgs})['pred']
            iou = compute_iou(torch.sigmoid(preds), gts)    # custom IoU fn
            total_iou += iou
            num_batches += 1
    return total_iou / num_batches if num_batches > 0 else 0

def compute_iou(pred, gt, thresh=0.5):
    # pred_bin = (pred > thresh).float()
    # inter = (pred_bin * gt).sum((2, 3))
    # union = pred_bin.sum((2,3)) + gt.sum((2,3)) - inter
    # return (inter / (union + 1e-6)).mean()
    pred_bin = (torch.sigmoid(pred) > thresh).float()  # always sigmoid
    inter = (pred_bin * gt).sum(dim=(2,3))  # (B,3)
    union = pred_bin.sum(dim=(2,3)) + gt.sum(dim=(2,3)) - inter
    iou = (inter / (union + 1e-6)).mean()  # avg over B,C
    return iou
#----------------------------------------------------------------------------------------------
def infer_stage0(model_path,id_, img_path, out_dir=WORKING_DIR, viz=False):
    model = ConvNeXtUNet()
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE).eval()
    
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (IMG_SIZE[1], IMG_SIZE[0]))  # W, H 순서
    img_norm = img_resized.astype(np.float32) / 255.0
    img_t = torch.tensor(img_norm.transpose(2, 0, 1)).unsqueeze(0).float().to(DEVICE)
    
    with torch.no_grad():
        prob = torch.sigmoid(model({'image': img_t})['pred']).squeeze(0).cpu().numpy()

    # Post-process
    # from post_process import probability_to_gridpoint, rectify_image
    result = probability_to_gridpoint(prob)
    grid_xy = result['gridpoint_xy']
    
    rectified = rectify_image(img, grid_xy)
    out_path = f'{out_dir}/{id_}_rect.png'
    cv2.imwrite(out_path, cv2.cvtColor(rectified, cv2.COLOR_RGB2BGR))
    # print(f"Saved rectified: {out_path}")
    
    # grid_xy를 npy로 저장
    npy_path = f'{WORKING_DIR}/{id_}.grid_xy.npy'
    np.save(npy_path, grid_xy)
    
    return npy_path
#----------------------------------------------------------------------------------------------
train_df = pd.read_csv(f'{BASE_DIR}/train.csv')
train_ids = train_df['id'].unique()

print("Generating Pseudo GT...")
# model_path = f'{WORKING_DIR}/stage0_best.pth'
model_path = f'/kaggle/input/physionet-stage0-best-weight/PhysioNet_stage0_best.pth'
for id_ in tqdm(train_ids, desc='Process IDs'):
    img_path = f'{TRAIN_DIR}/{id_}/{id_}-0001.png'
    save_path = f'{WORKING_DIR}/{id_}.grid_xy.npy'
    if not os.path.exists(save_path):
        generate_pseudo_gt(img_path, save_path, viz=(id_ == train_ids[0]))
        infer_stage0(model_path, id_,img_path)