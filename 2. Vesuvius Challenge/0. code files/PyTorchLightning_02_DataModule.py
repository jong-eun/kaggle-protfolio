# PyTorch Lightning - LightningDataModule 완전 가이드

import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader, random_split
import torch
from pathlib import Path
from typing import Optional, List

#=============================================================================
# 1. LightningDataModule 기본 구조
#=============================================================================

class MyDataModule(pl.LightningDataModule):
    """
    LightningDataModule = Dataset + DataLoader + 전처리 관리
    
    필수 구현 메서드:
    - setup(): Dataset 준비 (train/val/test split)
    - train_dataloader(): Training DataLoader 반환
    
    선택 구현 메서드:
    - prepare_data(): 데이터 다운로드 (1번만 실행)
    - val_dataloader(): Validation DataLoader 반환
    - test_dataloader(): Test DataLoader 반환
    - predict_dataloader(): Predict DataLoader 반환
    """
    
    def __init__(
        self,
        data_dir: str = './data',
        batch_size: int = 32,
        num_workers: int = 4
    ):
        super().__init__()
        
        # 🔥 하이퍼파라미터 자동 저장
        self.save_hyperparameters()
        
        # 설정 저장
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        # Dataset placeholder
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
    
    #=========================================================================
    # 선택 메서드 1: prepare_data()
    #=========================================================================
    def prepare_data(self):
        """
        데이터 다운로드/전처리 (1번만 실행)
        
        특징:
        - Multi-GPU 환경에서 1번만 실행 (rank 0에서만)
        - self.x = y 같은 state 할당 금지
        - 다운로드, 압축 해제 등 파일 작업만
        
        실행 시점:
        - trainer.fit() 호출 전
        - 모든 GPU에서 실행되지 않음 (rank 0만)
        """
        # 예: 데이터 다운로드
        # if not (self.data_dir / 'train.csv').exists():
        #     download_dataset(self.data_dir)
        
        # 예: 압축 해제
        # if not (self.data_dir / 'extracted').exists():
        #     extract_archive(self.data_dir / 'data.zip')
        
        print("prepare_data() called - Download/Extract if needed")
    
    #=========================================================================
    # 필수 메서드 1: setup()
    #=========================================================================
    def setup(self, stage: Optional[str] = None):
        """
        Dataset 생성 및 분할
        
        Args:
            stage: 'fit', 'validate', 'test', 'predict' 중 하나
                  - 'fit': train + val dataset 생성
                  - 'test': test dataset 생성
                  - 'predict': predict dataset 생성
        
        특징:
        - 모든 GPU에서 실행됨 (각 GPU가 자신의 dataset 가짐)
        - self.x = y 할당 가능
        - Dataset 생성, split 등
        
        실행 시점:
        - trainer.fit() 시: stage='fit'
        - trainer.test() 시: stage='test'
        - trainer.predict() 시: stage='predict'
        """
        # 🔥 stage에 따라 다른 dataset 준비
        if stage == 'fit' or stage is None:
            # Training + Validation dataset
            full_dataset = MyDataset(self.data_dir / 'train')
            
            # Train/Val split
            n_total = len(full_dataset)
            n_train = int(n_total * 0.8)
            n_val = n_total - n_train
            
            self.train_dataset, self.val_dataset = random_split(
                full_dataset, 
                [n_train, n_val],
                generator=torch.Generator().manual_seed(42)
            )
            
            print(f"Setup fit: Train={len(self.train_dataset)}, Val={len(self.val_dataset)}")
        
        if stage == 'test' or stage is None:
            # Test dataset
            self.test_dataset = MyDataset(self.data_dir / 'test')
            print(f"Setup test: Test={len(self.test_dataset)}")
        
        if stage == 'predict':
            # Predict dataset (label 없음)
            self.predict_dataset = MyDataset(self.data_dir / 'predict', has_labels=False)
            print(f"Setup predict: Predict={len(self.predict_dataset)}")
    
    #=========================================================================
    # 필수 메서드 2: train_dataloader()
    #=========================================================================
    def train_dataloader(self):
        """
        Training DataLoader 반환
        
        Returns:
            DataLoader for training
        """
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,           # 🔥 Training은 shuffle
            num_workers=self.num_workers,
            pin_memory=True,        # GPU 전송 속도 향상
            persistent_workers=True if self.num_workers > 0 else False
        )
    
    #=========================================================================
    # 선택 메서드 2: val_dataloader()
    #=========================================================================
    def val_dataloader(self):
        """
        Validation DataLoader 반환
        """
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,          # 🔥 Validation은 shuffle 안함
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False
        )
    
    #=========================================================================
    # 선택 메서드 3: test_dataloader()
    #=========================================================================
    def test_dataloader(self):
        """
        Test DataLoader 반환
        """
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    #=========================================================================
    # 선택 메서드 4: predict_dataloader()
    #=========================================================================
    def predict_dataloader(self):
        """
        Predict DataLoader 반환
        """
        return DataLoader(
            self.predict_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

#=============================================================================
# 2. 실제 Dataset 정의
#=============================================================================

class MyDataset(Dataset):
    """일반 PyTorch Dataset"""
    def __init__(self, data_dir: Path, has_labels: bool = True):
        self.data_dir = data_dir
        self.has_labels = has_labels
        self.files = list(data_dir.glob('*.pt'))
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        data = torch.load(self.files[idx])
        
        if self.has_labels:
            return data['image'], data['label']
        else:
            return data['image']

#=============================================================================
# 3. 기본 사용법
#=============================================================================

"""
# DataModule 생성
datamodule = MyDataModule(
    data_dir='./data',
    batch_size=32,
    num_workers=4
)

# Model 생성
model = MyModel()

# Trainer 생성
trainer = pl.Trainer(max_epochs=10)

# 🔥 학습 (DataModule 전달)
trainer.fit(model, datamodule=datamodule)

# 실행 순서:
# 1. datamodule.prepare_data()  (1번만, rank 0에서만)
# 2. datamodule.setup(stage='fit')  (모든 GPU에서)
# 3. train_loader = datamodule.train_dataloader()
# 4. val_loader = datamodule.val_dataloader()
# 5. Training loop 시작
"""

#=============================================================================
# 4. Vesuvius Challenge 예제 (실제 코드)
#=============================================================================

from monai import transforms as MT

class SurfaceDataModule(pl.LightningDataModule):
    """
    Vesuvius Surface Detection DataModule
    
    특징:
    - 3D volume data
    - Train/Val split (파일 단위)
    - MONAI transforms (augmentation)
    - Custom collate (batch 후처리)
    """
    def __init__(
        self,
        train_images_dir: Path,
        train_labels_dir: Path,
        volume_shape: tuple = (96, 96, 96),
        val_split: float = 0.2,
        batch_size: int = 2,
        num_workers: int = 2
    ):
        super().__init__()
        self.save_hyperparameters()
        
        self.train_images_dir = train_images_dir
        self.train_labels_dir = train_labels_dir
        self.volume_shape = volume_shape
        self.val_split = val_split
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        # 🔥 Augmentation 정의 (MONAI)
        self.train_img_aug = MT.Compose([
            MT.RandShiftIntensityd(keys=["image"], offsets=0.05, prob=0.3),
            MT.RandGaussianNoised(keys=["image"], prob=0.2, mean=0.0, std=0.01),
        ])
        
        self.train_geo_aug = MT.Compose([
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            MT.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        ])
        
        self.resize_to_shape = volume_shape
    
    def setup(self, stage: Optional[str] = None):
        """
        Dataset 준비 및 Train/Val split
        """
        # 전체 dataset 생성
        full_dataset = SurfaceDataset3D(
            images_dir=self.train_images_dir,
            labels_dir=self.train_labels_dir,
            volume_shape=self.volume_shape
        )
        
        # 🔥 파일 단위로 train/val split
        n_total = len(full_dataset)
        n_val = int(n_total * self.val_split)
        n_train = n_total - n_val
        
        # 파일 리스트 shuffle
        import random
        indices = list(range(n_total))
        random.seed(42)
        random.shuffle(indices)
        
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]
        
        # 파일 리스트 분할
        self.train_files = [full_dataset.volume_files[i] for i in train_indices]
        self.val_files = [full_dataset.volume_files[i] for i in val_indices]
        
        # 개별 dataset 생성
        self.train_dataset = SurfaceDataset3D(
            images_dir=self.train_images_dir,
            labels_dir=self.train_labels_dir,
            volume_files=self.train_files,
            volume_shape=self.volume_shape
        )
        
        self.val_dataset = SurfaceDataset3D(
            images_dir=self.train_images_dir,
            labels_dir=self.train_labels_dir,
            volume_files=self.val_files,
            volume_shape=self.volume_shape
        )
        
        print(f"Setup: Train={len(self.train_dataset)}, Val={len(self.val_dataset)}")
    
    def _resize_batch(self, batch: List, is_train: bool = False):
        """
        🔥 Custom batch processing
        
        - Resize to target shape
        - Apply augmentation (training만)
        - Stack into batched tensors
        """
        images, masks, ids = [], [], []
        
        for img_t, mask_t, frag_id in batch:
            # Resize
            if img_t.shape[1:] != self.resize_to_shape:
                img_resized = F.interpolate(
                    img_t.unsqueeze(0).float(),
                    size=self.resize_to_shape,
                    mode='trilinear',
                    align_corners=False
                ).squeeze(0).half()
            else:
                img_resized = img_t.float()
            
            if mask_t.shape[1:] != self.resize_to_shape:
                mask_resized = F.interpolate(
                    mask_t.unsqueeze(0).float(),
                    size=self.resize_to_shape,
                    mode='nearest'
                ).squeeze(0).long()
            else:
                mask_resized = mask_t
            
            # 🔥 Augmentation (training만)
            if is_train:
                data_dict = {
                    "image": img_resized.float().cpu().numpy(),
                    "label": mask_resized.cpu().numpy()
                }
                
                # Image augmentation
                if self.train_img_aug is not None:
                    data_dict = self.train_img_aug(data_dict)
                
                # Geometric augmentation
                if self.train_geo_aug is not None:
                    data_dict = self.train_geo_aug(data_dict)
                
                img_resized = torch.from_numpy(data_dict["image"]).half()
                mask_resized = torch.from_numpy(data_dict["label"]).long()
            
            images.append(img_resized)
            masks.append(mask_resized)
            ids.append(frag_id)
        
        # Stack into batch
        images_batch = torch.stack(images)
        masks_batch = torch.stack(masks)
        
        return images_batch, masks_batch, ids
    
    def train_dataloader(self):
        """
        🔥 Custom collate function 사용
        """
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=custom_collate,  # 🔥 Custom collate
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=custom_collate,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False
        )

def custom_collate(batch):
    """
    🔥 Custom collate function
    
    기본 collate은 자동으로 stack하지만,
    여기서는 나중에 _resize_batch에서 처리
    """
    return batch

#=============================================================================
# 5. prepare_data() vs setup() 차이
#=============================================================================

"""
┌─────────────────────────────────────────────────────────────────────┐
│                    prepare_data() vs setup()                         │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  prepare_data():                                                     │
│  - 실행: 1번만 (rank 0에서만)                                         │
│  - 용도: 데이터 다운로드, 압축 해제                                     │
│  - State 할당: ❌ 금지 (self.x = y 안됨)                             │
│  - Multi-GPU: Rank 0만 실행                                          │
│                                                                      │
│  setup():                                                            │
│  - 실행: 매번 (모든 GPU에서)                                          │
│  - 용도: Dataset 생성, train/val split                               │
│  - State 할당: ✅ 가능 (self.train_dataset = ...)                   │
│  - Multi-GPU: 모든 rank에서 실행                                      │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘

예제:

class MyDataModule(pl.LightningDataModule):
    def prepare_data(self):
        # ✅ 다운로드
        download_dataset('http://...')
        
        # ✅ 압축 해제
        extract_zip('data.zip')
        
        # ❌ State 할당 금지
        # self.train_dataset = ...  # 안됨!
    
    def setup(self, stage):
        # ✅ Dataset 생성
        self.train_dataset = MyDataset('train')
        
        # ✅ Split
        self.train_dataset, self.val_dataset = random_split(...)
        
        # ✅ 변수 할당
        self.num_train = len(self.train_dataset)
"""

#=============================================================================
# 6. DataModule의 장점
#=============================================================================

"""
✅ 장점:

1. 재사용성
   - 같은 DataModule을 여러 모델에서 사용
   - 데이터 처리 로직 캡슐화

2. 코드 구조화
   - Model과 Data 완전 분리
   - prepare_data / setup / dataloaders 명확히 구분

3. Multi-GPU 자동 처리
   - prepare_data는 1번만 실행
   - setup은 각 GPU에서 실행
   - DataLoader는 자동으로 각 GPU에 분배

4. 편의성
   - trainer.fit(model, datamodule)로 간단히 사용
   - Hyperparameter 자동 저장

5. 테스트 용이
   - DataModule만 따로 테스트 가능
   - Dataset, DataLoader 검증 쉬움

예제:

# DataModule 테스트
datamodule = MyDataModule()
datamodule.setup('fit')

train_loader = datamodule.train_dataloader()
batch = next(iter(train_loader))
print(batch[0].shape)  # 확인
"""

#=============================================================================
# 7. 실행 순서 (전체)
#=============================================================================

"""
trainer.fit(model, datamodule) 실행 시:

Step 1: prepare_data()
├─ Rank 0에서만 실행
├─ 데이터 다운로드/압축 해제
└─ State 할당 금지

Step 2: setup(stage='fit')
├─ 모든 GPU에서 실행
├─ Dataset 생성
├─ Train/Val split
└─ State 할당 가능

Step 3: train_dataloader()
├─ Training DataLoader 생성
└─ 반환

Step 4: val_dataloader()
├─ Validation DataLoader 생성
└─ 반환

Step 5: Training Loop
├─ for epoch in range(max_epochs):
│  ├─ for batch in train_loader:
│  │  └─ model.training_step(batch, batch_idx)
│  └─ for batch in val_loader:
│     └─ model.validation_step(batch, batch_idx)
└─ Repeat
"""

#=============================================================================
# 8. 주의사항
#=============================================================================

"""
⚠️ 주의사항:

1. prepare_data에서 state 할당 금지
   ❌ def prepare_data(self):
        self.train_dataset = MyDataset()  # 금지!
   
   ✅ def setup(self, stage):
        self.train_dataset = MyDataset()  # OK!

2. setup은 stage 확인
   ✅ def setup(self, stage):
        if stage == 'fit':
            # train/val dataset
        if stage == 'test':
            # test dataset

3. num_workers > 0 시 persistent_workers 권장
   ✅ DataLoader(..., num_workers=4, persistent_workers=True)
   
4. Training은 shuffle=True, Validation은 False
   ✅ train_dataloader: shuffle=True
   ✅ val_dataloader: shuffle=False

5. Multi-GPU 시 batch_size는 per-GPU
   예: batch_size=32, devices=2
   → Effective batch size = 64
"""
