import sys
sys.path.append('/kaggle/input/physionet-cc3d-package')

!pip install 'connected-components-3d'

#------------------------------------------------------------------------------
import os
import json
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
#------------------------------------------------------------------------------
IMG_SIZE = (1152, 1440)
BATCH_SIZE = 8
EPOCHS = 30
LR = 5e-5
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BASE_DIR = '/kaggle/input/physionet-ecg-image-digitization'
STAGE0_DIR = '/kaggle/input/physionet-stage0-stage-by-stage/stage0'
GT_DIR = '/kaggle/input/physionet-stage0-stage-by-stage/stage0'
WORKING_DIR = '/kaggle/working/stage1'
os.makedirs(WORKING_DIR, exist_ok=True)

LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'rhythm']  # 13
NUM_LEADS = len(LEADS)
LEAD_IDX = {lead: i for i, lead in enumerate(LEADS)}
#------------------------------------------------------------------------------
# Pseudo example: assume from stage0 grid_xy, assign leads to regions
def make_pseudo_keypoints(grid_xy, lead_positions):
    """
    grid_xy (44, 57, 2) → 13 keypoints (center of lead regions).
    lead_positions: dict {'I': (row0,col0), ...} manual or fixed.
    """
    keypoints = []
    for lead, (row, col) in lead_positions.items():
        x, y = grid_xy[row, col]  # cneter point
        keypoints.append({'x': float(x), 'y': float(y), 'label': lead})
    return keypoints

# Fixed positions (ECG layout: row0-1 limb, row2-3 precordial; col0-2)
lead_positions = {
    'I': (0, 0), 'II': (0, 1), 'III': (0, 2),
    'aVR': (1, 0), 'aVL': (1, 1), 'aVF': (1, 2),
    'V1': (2, 0), 'V2': (2, 1), 'V3': (2, 2),
    'V4': (3, 0), 'V5': (3, 1), 'V6': (3, 2), 'rhythm': (3, 2)  # rhythm last
}
#------------------------------------------------------------------------------
train_df = pd.read_csv(f'{BASE_DIR}/train.csv')
train_ids = train_df['id'].unique()[:100]
#------------------------------------------------------------------------------
for id_ in tqdm(train_ids, desc='Pseudo Keypoints'):
    gt_xy = np.load(f'{STAGE0_DIR}/{id_}.grid_xy.npy')
    kps = make_pseudo_keypoints(gt_xy, lead_positions)
    json.dump(kps, open(f'{WORKING_DIR}/{id_}.keypoints.json','w'))
#------------------------------------------------------------------------------
def keypoints_to_heatmaps(keypoints, size, sigma=3):
    H, W = size
    heatmaps = np.zeros((NUM_LEADS, H, W), dtype=np.float32)
    
    for kp in keypoints:
        l_idx = LEAD_IDX.get(kp['label'], 0)
        x, y = int(kp['x']), int(kp['y'])
        if 0 <= x < W and 0 <= y < H:
            yy, xx = np.ogrid[:H, :W]  # yy (H,1), xx (1,W)
            dist_sq = (yy - y)**2 + (xx - x)**2
            heatmap = np.exp(-dist_sq / (2 * sigma**2))  # (H,W)

            # FIXED: Safe maximum & Assign (copy to avoid view issue)
            current = heatmaps[l_idx].copy()    # explicit copy
            new_max = np.maximum(current, heatmap)
            heatmaps[l_idx] = new_max           # assign back

    # # Debug print (remove after)
    # print('Heatmaps shape: {heatmaps.shape}, Sample heatmap[0].shape: {heatmaps[0].shape}')
    return heatmaps   #  (13, H, W)

class Stage1Dataset(Dataset):
    def __init__(self, ids, transform=None):
        self.ids = ids
        self.transform = transform or A.Compose([
            A.Resize(*IMG_SIZE),
            A.HorizontalFlip(p=0.5),
            A.GaussNoise(p=0.3),
            ToTensorV2()
        ])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        id_ = self.ids[idx]
        # Load rectified from stage0
        img_path = f'{STAGE0_DIR}/{id_}_rect.png'
        if not os.path.exists(img_path):
            img_path = f'{BASE_DIR}/train/{id_}/{id_}-0001.png'
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f'Missing image {img_path}')
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = cv2.resize(img, IMG_SIZE[::-1])

        # load keypoints json
        kp_path = f'{WORKING_DIR}/{id_}.keypoints.json'
        with open(kp_path, 'r') as f:
            keypoints = json.load(f)

        gt_heat = keypoints_to_heatmaps(keypoints, IMG_SIZE)  # (13, H, W)
        gt_heat_list = [gt_heat[k] for k in range(NUM_LEADS)]  # list for aug

        augmented = self.transform(image=img, masks=gt_heat_list)
        img_t = augmented['image']   # (3, H, W)

        # FIXED: Stack with from_numpy conditional
        mask_tensors = []
        for m in augmented['masks']:
            if isinstance(m, np.ndarray):
                mask_tensors.append(torch.from_nump(m))
            else:
                mask_tensors.append(m)

        heat_t = torch.stack(mask_tensors)
        
        # heat_t = torch.stack([torch.from_numpy(m) if isinstance(m, np.ndarray) else m for m in augmented['masks']])  # (13, H, W)

        # Debug (remove after test)
        # print(f'Batch {idx}: gt shape {heat_t.shape}')

        return {'image': img_t, 'gt': heat_t}    
#------------------------------------------------------------------------------
# Split (stage0 same)
val_ids = train_ids[-20:]
train_ids = train_ids[:-20]
train_ds = Stage1Dataset(train_ids)
val_ds = Stage1Dataset(val_ids)
train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, BATCH_SIZE, num_workers=0)
#------------------------------------------------------------------------------
class Stage1UNet(nn.Module):
    def __init__(self, num_classes=NUM_LEADS):
        super().__init__()
        self.encoder = timm.create_model('resnet34', pretrained=True, num_classes=8,global_pool='')
        # Decoder (x32 upsample: 4x x2 + adjust)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 2, stride=2),   # /32 → /16
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 2, stride=2),   # /16 → /8
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 2, stride=2),    # /8 → /4
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, num_classes, 4, stride=4), # /4 → 1 (x16 total adjust)
        )

    def forward(self, batch):
        x = batch['image']
        feat = self.encoder.forward_features(x)   # (B,512,H/32,W/32)
        pred = self.decoder(feat)                 # (B,13,H,W)
        torch.cuda.empty_cache()
        return {'pred': pred}

model = Stage1UNet().to(DEVICE)
#------------------------------------------------------------------------------
opt = optim.AdamW(model.parameters(), lr=LR)
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(10.).to(DEVICE))  # imbalance
scheduler = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', patience=2)
#------------------------------------------------------------------------------
def compute_keypoint_iou(pred,gt, thresh=0.5):
    pred_bin = (torch.sigmoid(pred) > thresh).float()
    inter = (pred_bin * gt).sum(dim=(2, 3))
    union = pred_bin.sum(dim=(2, 3)) + gt.sum(dim=(2, 3)) - inter
    return (inter / (union + 1e-6)).mean()    
#------------------------------------------------------------------------------
def train_step(model, loader, opt, criterion, device):
    model.train()
    total_loss = 0
    num_batches = 0
    torch.cuda.empty_cache()
    for batch in loader:
        imgs = batch['image'].to(device)
        gts = batch['gt'].to(device)
        outs = model({'image': imgs})['pred']
        loss = criterion(outs, gts)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item()
        num_batches += 1
        torch.cuda.empty_cache()
    return total_loss / num_batches if num_batches > 0 else float('inf')

def validate(model, loader):
    model.eval()
    total_iou = 0
    num_batches = 0
    torch.cuda.empty_cache()
    with torch.no_grad():
        for batch in loader:
            imgs = batch['image'].to(DEVICE)
            gts = batch['gt'].to(DEVICE)
            preds = model({'image': imgs})['pred']
            iou = compute_keypoint_iou(preds, gts)    # heatmap IoU
            total_iou += iou
            num_batches += 1
            torch.cuda.empty_cache()
    return total_iou / num_batches if num_batches > 0 else 0
#------------------------------------------------------------------------------
def infer_stage1(model_path, img_path):
    model = Stage1UNet()
    model.load_state_dict(torch.load(model_path))
    model.to(DEVICE).eval()
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = cv2.resize(img, IMG_SIZE[::-1])
    img_t = torch.tensor(img.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        heat = torch.sigmoid(model({'image': img_t})['pred']).squeeze(0).cpu().numpy()   # (13,H,W)
    keypoints = []
    for l in range(NUM_LEADS):
        y, x = np.unravel_index(np.argmax(heat[l]), heat[l].shape)   # peak
        keypoints.append({'x': float(x), 'y': float(y), 'label': LEADS[l]})
    # out_path = img_path.replace('.png', '.keypoints.json')
    out_path = f'{WORKING_DIR}/{id_}_rect.keypoints.json'
    json.dump(keypoints, open(out_path, 'w'))
    return keypoints
#------------------------------------------------------------------------------
train_df = pd.read_csv(f'{BASE_DIR}/train.csv')
train_ids = train_df['id'].unique()
#------------------------------------------------------------------------------
# Demo (first 5 train IDs)
for id_ in train_ids:
    # infer_stage1(f'{WORKING_DIR}/stage1_best.pth', f'{STAGE0_DIR}/{id_}_rect.png')
    infer_stage1('/kaggle/input/physionet-stage1-best/PhysioNet_stage1_best.pth', f'{STAGE0_DIR}/{id_}_rect.png')

print('Stage1 Complete! Keypoints json in', WORKING_DIR)