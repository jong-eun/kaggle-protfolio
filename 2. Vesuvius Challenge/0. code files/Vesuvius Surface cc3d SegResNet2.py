import sys
sys.path.append('/kaggle/input/cc3d-package-20260112')
!pip install --no-index --find-links="/kaggle/input/cc3d-package-20260112" -q connected-components-3d
#---------------------------------------------------------------------------------------------------------
!pip install --no-index --find-links="/kaggle/input/surface-detect-package-scraper" -q pytorch_lightning monai albumentations imagecodecs --no-deps # "numpy==1.26.4" "scipy==1.15.3"
!pip uninstall -q -y tensorflow  # preventing AttributeError
!pip install connected-components-3d -q 
#---------------------------------------------------------------------------------------------------------
import os, warnings
from pathlib import Path
from typing import Tuple, Optional, Dict, List, Callable

import imagecodecs
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from tqdm.auto import tqdm
import tifffile
import cc3d

# 환경변수로 fragmentation 완화
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

warnings.filterwarnings("ignore")
#---------------------------------------------------------------------------------------------------------
# Paths
DATA_DIR = Path('/kaggle/input/vesuvius-challenge-surface-detection')
CHECKPOINT_DIR = "/kaggle/input/vesuvius-swinunetr-cc3d"
TRAIN_IMAGE_DIR  = DATA_DIR / "train_images"
TRAIN_LABELS_DIR = DATA_DIR / "train_labels"
TEST_IMAGES      = DATA_DIR / "test_images"
OUTPUT_DIR       = Path(".")

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model Architecture
MODEL_INPUT_SIZE = (96, 96, 96)   # (depth, height, width)
IN_CHANNELS  = 1   # grayscale
OUT_CHANNELS = 2   # background + papyrus(ignore class 2)

# ===== GPU 설정 (단일 GPU 또는 멀티 GPU) =====
NUM_GPUS    = 1       # 1 (단일) 또는 2 (듀얼)
BATCH_SIZE  = 2 if NUM_GPUS == 1 else 4
NUM_WORKERS = 2       # Shared memory 문제 방지
MAX_EPOCHS  = 120
LEARNING_RATE = 3e-4
WEIGHT_DECAY  = 1e-4
ACCUMULATE_GRAD_BATCHES = 16 if NUM_GPUS == 1 else 8

# 🔥 SegResNet Architecture Settings
INIT_FILTERS = 32     # Feature extraction capacity
BLOCKS_DOWN = [2, 3, 4, 4]  # Deeper network
DROPOUT_PROB = 0.15   # Regularization


# cc3d Post-processing 설정
CC3D_MIN_SIZE     = 100   # 최소 컴포넌트 크기 (voxels)
CC3D_CONNECTIVITY = 26    # 3D connectivity (6, 18, 26)
CC3D_KEEP_TOP_N   = 5     # 상위 N개 컴포넌트만 유지
#---------------------------------------------------------------------------------------------------------
import random
from monai import transforms as MT

class SurfaceDataset3D(Dataset):
    """ 3D Surface Detection Dataset """
    def __init__(
        self,
        images_dir: Path,
        labels_dir: Optional[Path],
        volume_files: Optional[List[str]] = None,
        volume_shape: Tuple[int, int, int] = (64, 64, 64)
    ):
        super().__init__()
        self.images_dir = images_dir
        self.labels_dir = labels_dir if labels_dir is not None else Path("__no_label__")
        self.volume_files = volume_files
        self.volume_shape = volume_shape
        self._prepare_volume_files()

    def _load_file(self, path:Path) -> np.ndarray:
        if path.suffix == ".npy":
            return np.load(str(path))
        if path.suffix == ".npz":
            data = np.load(str(path))
            return data[list(data.files)[0]]
        return tifffile.imread(str(path))

    def _prepare_volume_files(self):
        if self.volume_files is None:
            print(f"No volume files specified. Scanning {self.images_dir}...")
            extensions = [".npy", ".npz", ".tif"]
            self.volume_files = []
            for ext in extensions:
                files = sorted([p.name for p in self.images_dir.glob(f"*{ext}")])
                self.volume_files.extend(files)

        print(f"Indexing volumes...")
        valid_files = []
        for filename in self.volume_files:
            image_path = self.images_dir /  filename
            if not image_path.exists():
                print(f"Warning: {image_path} not found, skipping.")
                continue
            valid_files.append(filename)

        self.volume_files = valid_files
        print(f"Found {len(self.volume_files)} volumes.")

    def __len__(self) -> int:
        return len(self.volume_files)

    def __getitem__(self, idx: int):
        filename = self.volume_files[idx]
        image_volume = self._load_file(self.images_dir / filename)
        label_volume = None
        label_path = self.labels_dir / filename
        if label_path.exists():
            label_volume = self._load_file(label_path)

        # Shape fix
        if image_volume is not None and image_volume.ndim == 3:
            if image_volume.shape[0] != self.volume_shape[0] and image_volume.shape[-1] == self.volume_shape[0]:
                image_volume = np.transpose(image_volume, (2, 0 , 1))

        if label_volume is not None and label_volume.ndim == 3:
            if image_volume is not None:
                if label_volume.shape[0] != image_volume.shape[0] and label_volume.shape[-1] == image_volume.shape[0]:
                    label_volume = np.transpose(label_volume, (2, 0, 1))
            else:
                if label_volume.shape[-1] == self.volume_shape[0]:
                    label_volume = np.transpose(label_volume, (2, 0, 1))

        # Convert to tensor
        image_t = torch.from_numpy(image_volume).half().div_(255).unsqueeze(0)

        if label_volume is not None:
            mask_t = torch.from_numpy(label_volume).long().unsqueeze(0)
        else:
            mask_t = torch.full_like(image_t, 2, dtype=torch.long)

        frag_id = Path(filename).stem
        return image_t, mask_t, frag_id
    
#---------------------------------------------------------------------------------------------------------    
# cc3d Post-processing Functions

def apply_cc3d_postprocessing(
    prediction: np.ndarray,
    min_size: int = CC3D_MIN_SIZE,
    connectivity: int = CC3D_CONNECTIVITY,
    keep_top_n: int = CC3D_KEEP_TOP_N
) -> np.ndarray:
    """ 
    3D Connected Components로 예측 결과 후 처리 
    Args:
        prediction: (D, H, W) binary prediction
        min_size: 최소 컴포넌트 크기
        connectivity: 3D connectivity (6, 18, 26)
        keep_top_n: 상위 n개 컴포넌트만 유지 (None이면 모두 유지)

    Returns:
        cleaned_prediction: 후처리된 예측
    """
    #  Connected components 찾기
    labels_out = cc3d.connected_components(prediction, connectivity=connectivity)

    # 각 컴포넌트의 크기 계산
    stats = cc3d.statistics(labels_out)

    # 배경(0) 제외
    component_sizes = stats['voxel_counts'][1:]  # Skip background
    component_labels = np.arange(1, len(component_sizes) + 1)

    # 크기 순으로 정렬
    sorted_indices = np.argsort(component_sizes)[::-1]

    # Keep top N or filter by min_size
    cleaned = np.zeros_like(prediction)

    if keep_top_n is not None:
        # 상위 N개만 유지
        for idx in sorted_indices[:keep_top_n]:
            label = component_labels[idx]
            size  = component_sizes[idx]
            if size >= min_size:
                cleaned[labels_out == label] = 1
    else:
        # min_size 이상만 유지
        for idx, label in enumerate(component_labels):
            size = component_sizes[idx]
            if size >= min_size:
                cleaned[labels_out == label] = 1

    return cleaned

def batch_cc3d_postprocessing(
    predictions:  torch.Tensor,
    min_size:     int = CC3D_MIN_SIZE,
    connectivity: int = CC3D_CONNECTIVITY,
    keep_top_n:   int = CC3D_KEEP_TOP_N
) -> torch.Tensor:
    """
    배치 예측에 cc3d 적용

    Args:
        predictions: (B, D, H, W) torch tensor
    Returns:
        cleaned_predictions: (B, D, H, W) torch tensor
    """
    batch_size = predictions.shape[0]
    cleaned_batch = []

    for i in range(batch_size):
        pred_np = predictions[i].cpu().numpy().astype(np.uint8)
        cleaned_np = apply_cc3d_postprocessing(
            pred_np, min_size, connectivity, keep_top_n
        )
        cleaned_batch.append(torch.from_numpy(cleaned_np))
    return torch.stack(cleaned_batch).to(predictions.device)    
#---------------------------------------------------------------------------------------------------------
def custom_collate(batch):
    return batch

class SurfaceDataModule(pl.LightningDataModule):
    """ Lightning DataModule for Surface Detection """
    def __init__(
        self,
        train_images_dir: Path,
        train_labels_dir: Path,
        volume_shape: Tuple[int, int, int] = (64, 64, 64),
        val_split: float = 0.2,
        batch_size: int = BATCH_SIZE,
        num_workers: int = NUM_WORKERS
    ):
        super().__init__()
        self.train_images_dir = train_images_dir
        self.train_labels_dir = train_labels_dir
        self.volume_shape     = volume_shape
        self.val_split        = val_split
        self.batch_size       = batch_size
        self.num_workers      = num_workers

        # Augmentations
        self.train_img_aug = MT.Compose([
            MT.RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
            MT.RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.01),
        ])

        self.train_geo_aug = MT.Compose([
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            MT.RandRotated(
                keys=["image", "label"],
                range_x=0.1, range_y=0.1, range_z=0.1,
                prob=0.5,
                mode=["bilinear", "nearest"],
                padding_mode="zeros",
            ),
        ])

        self.val_aug = None
        self.resize_to_shape = MODEL_INPUT_SIZE

    def setup(self, stage: Optional[str] = None):
        full_dataset = SurfaceDataset3D(
            images_dir=self.train_images_dir,
            labels_dir=self.train_labels_dir,
            volume_shape=self.volume_shape
        )

        num_samples = len(full_dataset)
        num_val     = int(num_samples * self.val_split)
        num_train   = num_samples - num_val

        indices     = list(range(num_samples))
        random.seed(42)
        random.shuffle(indices)
        train_indices = indices[:num_train]
        val_indices   = indices[num_train:]

        self.train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
        self.val_dataset   = torch.utils.data.Subset(full_dataset, val_indices)

        print(f"Train samples: {len(self.train_dataset)}, Val samples: {len(self.val_dataset)}")
    
    def _resize_batch(self, batch:List[Tuple], device=None, is_train=True) -> Tuple:
        images, masks, frag_ids = zip(*batch)

        images_resized = []
        masks_resized  = []

        for img, mask in zip(images, masks):
            if device is None:
                device = img.device if hasattr(img, 'device') else 'cuda'

            img  = img.to(device).float()
            mask = mask.to(device).float()

            if img.shape[1:] != self.resize_to_shape:
                img = F.interpolate(
                    img.unsqueeze(0),
                    size=self.resize_to_shape,
                    mode='trilinear',
                    align_corners=False
                ).squeeze(0)

            if mask.shape[1:] != self.resize_to_shape:
                mask = F.interpolate(
                    mask.unsqueeze(0),
                    size=self.resize_to_shape,
                    mode='nearest'
                ).squeeze(0)

            # 🔥 Augmentation을 여기서 샘플별로 적용
            if is_train:
                data_dict = {"image": img, "label": mask.long()}
                
                # Image augmentation
                if self.train_img_aug:
                    data_dict = self.train_img_aug(data_dict)
                
                # Geometric augmentation
                if self.train_geo_aug:
                    data_dict = self.train_geo_aug(data_dict)
                
                img = data_dict["image"]
                mask = data_dict["label"]
            else:
                mask = mask.long()

            images_resized.append(img)
            masks_resized.append(mask.long())

        images_batch = torch.stack(images_resized)
        masks_batch  = torch.stack(masks_resized)

        return images_batch, masks_batch, frag_ids

    def _apply_transforms(self, batch:Tuple, is_train: bool=True) -> Tuple:
        return batch

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=False,
            collate_fn=custom_collate,
            persistent_workers=False
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=False,
            collate_fn=custom_collate,
            persistent_workers=False
        )
#---------------------------------------------------------------------------------------------------------
# Model with cc3d integration
import torch.optim as optim

class SurfaceSegmentation3D(pl.LightningModule):
    """ 3D Segmentation Model with cc3d post-processing """

    def __init__(
        self,
        net: nn.Module,
        learning_rate: float = 2e-4,
        weight_decay:  float = 1e-4,
        ignore_index:  int = 2,
        use_cc3d: bool = True,        # cc3d 사용여부
        cc3d_min_size: int = CC3D_MIN_SIZE,
        cc3d_connectivity: int = CC3D_CONNECTIVITY,
        cc3d_keep_top_n:  int = CC3D_KEEP_TOP_N
    ):
        super().__init__()
        self.net = net
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.ignore_index_val = ignore_index

        # cc3d 설정
        self.use_cc3d = use_cc3d
        self.cc3d_min_size = cc3d_min_size
        self.cc3d_connectivity = cc3d_connectivity
        self.cc3d_keep_top_n = cc3d_keep_top_n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def _compute_loss(self, preds_logits: torch.Tensor, targets:torch.Tensor) -> torch.Tensor:
        """ Compute combined Dice + Cross-Entropy loss """
        if targets.ndim == 5 and targets.shape[1] == 1:
            targets = targets.squeeze(1)
        elif targets.ndim == 4:
            pass
        else:
            raise ValueError(f"Unexpected target shape: {target.shape}")

        # Cross-Entropy Loss
        ce_loss = F.cross_entropy(
            preds_logits,
            targets,
            ignore_index=self.ignore_index_val,
            reduction='mean'
        )

        # Dice Loss
        probs = torch.softmax(preds_logits, dim=1)
        valid_mask = (targets != self.ignore_index_val).float()

        dice_loss = 0.0
        num_classes = preds_logits.shape[1]

        for i in range(num_classes):
            pred_i = probs[:, i]
            target_i = (targets == i).float()

            pred_i_valid = pred_i * valid_mask
            target_i_valid = target_i * valid_mask

            intersection = (pred_i_valid * target_i_valid).sum()
            union = pred_i_valid.sum() + target_i_valid.sum()

            dice_i = (2 * intersection + 1e-6) / (union + 1e-6)
            dice_loss += (1 - dice_i)

        dice_loss = dice_loss / num_classes

        total_loss = 0.5 * ce_loss + 0.5 * dice_loss
        return total_loss

    def _compute_metrics(self, preds_logits:torch.Tensor, targets_class_indices:torch.Tensor)-> Dict:
        """ Compute Dice and IoU metrics with optional cc3d post-processing. """
        preds_probs = torch.softmax(preds_logits, dim=1)
        preds_hard  = torch.argmax(preds_probs, dim=1, keepdim=True)
    
        # cc3d post-processing 적용(validation 만)
        if self.use_cc3d and not self.training:
            preds_hard_cleaned = batch_cc3d_postprocessing(
                preds_hard.squeeze(1),
                min_size=self.cc3d_min_size,
                connectivity=self.cc3d_connectivity,
                keep_top_n=self.cc3d_keep_top_n
            ).unsqueeze(1)
            preds_hard = preds_hard_cleaned
    
        if targets_class_indices.ndim == 5 and targets_class_indices.shape[1] == 1:
            tgt = targets_class_indices
        elif targets_class_indices.ndim == 4:
            tgt = targets_class_indices.unsqueeze(1)
        else:
            raise ValueError(f"Unexpected targets shape: {targets_class_indices.shape}")
    
        valid_mask = (tgt != self.ignore_index_val).float()
        num_classes = preds_logits.shape[1]
        dice_scores_per_class = []
        iou_scores_per_class = []
    
        for i in range(num_classes):
            pred_class_i = (preds_hard == i).float()
            target_class_i = (tgt ==i).float()
    
            pred_class_i_valid = pred_class_i * valid_mask
            target_class_i_valid = target_class_i * valid_mask
    
            intersection = (pred_class_i_valid * target_class_i_valid).sum()
            union_sum_dice = pred_class_i_valid.sum() + target_class_i_valid.sum()
            union_sum_iou = pred_class_i_valid.sum() + target_class_i_valid.sum() - intersection
            dice = (2 * intersection + 1e-8) / (union_sum_dice + 1e-8)
            iou = (intersection + 1e-8) / (union_sum_iou + 1e-8)
    
            dice_scores_per_class.append(dice)
            iou_scores_per_class.append(iou)
    
        mean_dice = torch.mean(torch.stack(dice_scores_per_class))
        mean_iou  = torch.mean(torch.stack(iou_scores_per_class))
        return {"dice": mean_dice, "iou": mean_iou}

    def training_step(self, batch: List, batch_idx: int) -> torch.Tensor:
        datamodule = self.trainer.datamodule
        batch_processed = datamodule._resize_batch(batch, is_train=True)
        # batch_aug = datamodule._apply_transforms(batch_processed, is_train=True)

        inputs, targets, _ = batch_processed
        logits = self(inputs)
        loss = self._compute_loss(logits, targets)
        metrics = self._compute_metrics(logits, targets)

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("train_dice", metrics["dice"], on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("train_iou", metrics["iou"], on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch:List, batch_idx: int) -> torch.Tensor:
        datamodule = self.trainer.datamodule
        batch_processed = datamodule._resize_batch(batch, is_train=False)
        # batch_aug = datamodule._apply_transforms(batch_processed, is_train=False)

        inputs, targets, _ = batch_processed
        logits = self(inputs)
        loss = self._compute_loss(logits, targets)

        # cc3d 적용된 metrics
        metrics = self._compute_metrics(logits, targets)

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_dice", metrics["dice"], on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_iou", metrics["iou"], on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def configure_optimizers(self):
        optimizer = optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999)
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.max_epochs if self.trainer else MAX_EPOCHES,
            eta_min=1e-6
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler":scheduler,
                "interval": "epoch"
            }
        }

    def predict_step(self, batch:Tuple, batch_idx: int) -> Dict:
        """ cc3d 후처리가 적용된 예측 """
        inputs, _, frag_id = batch
        logits = self(inputs)
        probs = torch.softmax(logits, dim=1)
        pred_class = torch.argmax(probs, dim=1)

        # cc3d post-processing
        if self.use_cc3d:
            pred_class_cleaned = batch_cc3d_postprocessing(
                pred_class,
                min_size=self.cc3d_min_size,
                connectivity=self.cc3d_connectivity,
                keep_top_n=self.cc3d_keep_top_n
            )
            pred_class = pred_class_cleaned
        return {"prediction": pred_class, "fragment_id": frag_id}
#---------------------------------------------------------------------------------------------------------
# Model 초기화
from monai.networks.nets import SegResNet

net = SegResNet(
    spatial_dims=3,
    in_channels=IN_CHANNELS,
    out_channels=OUT_CHANNELS,
    init_filters=INIT_FILTERS,      # 32 features
    blocks_down=BLOCKS_DOWN,        # [2, 3, 4, 4] - deeper
    blocks_up=[1, 1, 1],
    dropout_prob=DROPOUT_PROB       # 0.15
)

net_name = net.__class__.__name__

# cc3d 적용 모델
model = SurfaceSegmentation3D(
    net=net,
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    use_cc3d=True,
    cc3d_min_size=CC3D_MIN_SIZE,
    cc3d_connectivity=CC3D_CONNECTIVITY,
    cc3d_keep_top_n=CC3D_KEEP_TOP_N
)
#---------------------------------------------------------------------------------------------------------
# DataModule 초기화
datamodule = SurfaceDataModule(
    train_images_dir=TRAIN_IMAGE_DIR,
    train_labels_dir=TRAIN_LABELS_DIR,
    volume_shape=MODEL_INPUT_SIZE,
    val_split=0.2,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS
)

datamodule.setup(stage="fit")
#---------------------------------------------------------------------------------------------------------
# Checkpoint 로딩
import re
from pathlib import Path
from typing import List, Union, Tuple, Optional

def get_best_checkpoint(
    checkpoint_dirs: Union[str, Path, List[Union[str, Path]]],
    name: str = "",
) -> Tuple[str, float]:
    if not isinstance(checkpoint_dirs, list):
        checkpoint_dirs = [checkpoint_dirs]
    checkpoint_dirs = [d for d in checkpoint_dirs if Path(d).exists()]
    if not checkpoint_dirs:
        print("No Valid folder provided.")
        return None, None

    checkpoints = []
    pattern = re.compile(r"val_dice=?([0-9]+\.[0-9]+)")

    for path in [f for d in checkpoint_dirs for f in Path(d).glob(f"{name}*.ckpt")]:
        match = pattern.search(path.name)
        if not match:
            continue
        checkpoints.append((float(match.group(1)), str(path)))

    if not checkpoints:
        print("No valid checkpoints found.")
        return None, None

    checkpoints.sort(key=lambda x: x[0], reverse=True)
    best_score, best_path = checkpoints[0]
    print(f"Found {len(checkpoints)} checkpoints.")
    print(f"Best (Score={best_score}): {Path(best_path)}")
    return best_path, best_score

ckpt_path, ckpt_score = get_best_checkpoint(
    [OUTPUT_DIR, CHECKPOINT_DIR], name=net_name
)
#---------------------------------------------------------------------------------------------------------
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.utilities.exceptions import MisconfigurationException
#---------------------------------------------------------------------------------------------------------
checkpoint_callback = ModelCheckpoint(
    dirpath=OUTPUT_DIR,
    filename=net_name + "-cc3d-{epoch:02d}-{val_dice:.4f}",
    monitor="val_dice",
    mode="max",
    save_top_k=3,
    verbose=True,
    save_on_train_epoch_end=False,
)

early_stop_callback = EarlyStopping(
    monitor="val_dice",
    patience=15,
    mode="max",
    verbose=True,
    check_on_train_epoch_end=False,  # 🔥 추가
    strict=False                      # 🔥 추가 (메트릭 없어도 에러 안남)
)

lr_monitor = LearningRateMonitor(logging_interval="epoch")
csv_logger = CSVLogger(save_dir=OUTPUT_DIR)

# Trainer
trainer = pl.Trainer(
    max_epochs=MAX_EPOCHS,
    accelerator="gpu",
    devices=NUM_GPUS,
    strategy="auto" if NUM_GPUS == 1 else "ddp_notebook",
    logger=csv_logger,
    callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
    precision="16-mixed",
    log_every_n_steps=1,
    enable_progress_bar=True,
    accumulate_grad_batches=ACCUMULATE_GRAD_BATCHES,
    gradient_clip_val=1.0,
    sync_batchnorm=True if NUM_GPUS > 1 else False,
)
#---------------------------------------------------------------------------------------------------------
# Train
print(f"🔥 cc3d Post-processing ENABLED")
print(f"  - Min component size: {CC3D_MIN_SIZE} voxels")
print(f"  - Connectivity: {CC3D_CONNECTIVITY}")
print(f"  - Keep top N: {CC3D_KEEP_TOP_N}")
print(f"\nStarting training with {NUM_GPUS} GPU(s)...")
print(f"Batch size per GPU: {BATCH_SIZE // NUM_GPUS if NUM_GPUS > 1 else BATCH_SIZE}")
print(f"Effective batch size: {BATCH_SIZE * ACCUMULATE_GRAD_BATCHES}")

try:
    trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path)
except MisconfigurationException as ex:
    print(ex)