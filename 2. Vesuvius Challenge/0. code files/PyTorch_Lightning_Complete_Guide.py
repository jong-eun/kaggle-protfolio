# PyTorch Lightning 완벽 가이드
# Vesuvius Challenge 코드 기반 설명

"""
PyTorch Lightning은 PyTorch 코드를 구조화하여
boilerplate 코드를 줄이고, best practices를 자동으로 적용해주는 프레임워크입니다.

핵심 개념:
1. LightningModule: 모델 정의 (forward, loss, metrics, optimizer)
2. LightningDataModule: 데이터 관리 (dataset, dataloader)
3. Trainer: 학습 실행 (epoch loop, validation, logging, checkpointing)
4. Callbacks: 학습 중 이벤트 처리 (checkpoint, early stopping)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from typing import Dict, List, Tuple, Optional

#==============================================================================
# 1. LightningModule - 모델 정의
#==============================================================================

class SurfaceSegmentation3D(pl.LightningModule):
    """
    PyTorch Lightning 모델 클래스
    
    일반 PyTorch vs Lightning:
    - PyTorch: model = MyModel(); optimizer = ...; for epoch in ...: train_loop()
    - Lightning: class MyModel(pl.LightningModule) + trainer.fit()
    
    Lightning이 자동으로 처리:
    - GPU/CPU 이동
    - Distributed training
    - Mixed precision
    - Gradient accumulation
    - Logging
    - Checkpointing
    """
    
    def __init__(
        self,
        net: nn.Module,           # 실제 모델 (SegResNet 등)
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
    ):
        super().__init__()
        
        # 모델 저장
        self.net = net
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        
        # 🔥 Hyperparameters 저장 (checkpoint에 포함됨)
        # save_hyperparameters()는 __init__ 파라미터를 self.hparams에 저장
        self.save_hyperparameters(ignore=['net'])  # net은 너무 크니 제외
        
        # Lightning이 자동으로 제공하는 속성들:
        # - self.device: 현재 device (cuda/cpu)
        # - self.global_step: 총 step 수
        # - self.current_epoch: 현재 epoch
        # - self.trainer: Trainer 객체
    
    #--------------------------------------------------------------------------
    # 필수 메서드 1: forward()
    #--------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass (추론)
        
        일반 PyTorch와 동일:
        - model(x) 호출 시 실행
        - 단순히 net에 전달
        
        Lightning 특징:
        - device 이동 자동 처리됨
        - self.net(x)만 호출하면 됨
        """
        return self.net(x)
    
    #--------------------------------------------------------------------------
    # 필수 메서드 2: training_step()
    #--------------------------------------------------------------------------
    def training_step(self, batch: Tuple, batch_idx: int) -> torch.Tensor:
        """
        Training loop의 한 step
        
        PyTorch 대응:
        for batch in train_loader:
            optimizer.zero_grad()
            loss = ...              # ← 이 부분을 여기서 정의
            loss.backward()
            optimizer.step()
        
        Lightning이 자동 처리:
        - optimizer.zero_grad()
        - loss.backward()
        - optimizer.step()
        - GPU 이동
        
        우리가 할 일:
        - batch에서 데이터 추출
        - forward pass
        - loss 계산
        - metrics 계산
        - logging
        """
        # 1. Batch 추출
        inputs, targets, ids = batch
        
        # 2. Forward pass
        logits = self(inputs)  # = self.forward(inputs)
        
        # 3. Loss 계산
        loss = self._compute_loss(logits, targets)
        
        # 4. Metrics 계산
        metrics = self._compute_metrics(logits, targets)
        
        # 5. Logging (TensorBoard, CSV 등에 자동 기록)
        self.log("train_loss", loss, 
                 on_step=True,      # 매 step마다 로그
                 on_epoch=True,     # epoch 끝에도 평균 로그
                 prog_bar=True,     # Progress bar에 표시
                 sync_dist=True)    # Multi-GPU 시 동기화
        
        self.log("train_dice", metrics["dice"],
                 on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        
        # 6. Loss 반환 (Lightning이 backward() 실행)
        return loss
    
    #--------------------------------------------------------------------------
    # 필수 메서드 3: validation_step()
    #--------------------------------------------------------------------------
    def validation_step(self, batch: Tuple, batch_idx: int) -> torch.Tensor:
        """
        Validation loop의 한 step
        
        PyTorch 대응:
        with torch.no_grad():
            for batch in val_loader:
                loss = ...        # ← 이 부분
        
        Lightning이 자동 처리:
        - torch.no_grad()
        - model.eval()
        - GPU 이동
        
        training_step과 거의 동일하지만:
        - on_step=False (step마다 로그 안 함)
        - on_epoch=True (epoch 끝에만 로그)
        """
        inputs, targets, ids = batch
        logits = self(inputs)
        loss = self._compute_loss(logits, targets)
        metrics = self._compute_metrics(logits, targets)
        
        # Validation은 epoch 평균만 로그
        self.log("val_loss", loss, 
                 on_step=False,     # Step마다 로그 안 함
                 on_epoch=True,     # Epoch 평균만
                 prog_bar=True, sync_dist=True)
        
        self.log("val_dice", metrics["dice"],
                 on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        
        return loss
    
    #--------------------------------------------------------------------------
    # 필수 메서드 4: configure_optimizers()
    #--------------------------------------------------------------------------
    def configure_optimizers(self):
        """
        Optimizer와 Scheduler 정의
        
        PyTorch 대응:
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(...)
        
        Lightning 특징:
        - 여기서 정의하면 Lightning이 자동으로 step() 호출
        - Multiple optimizers 지원 (GAN 등)
        """
        # Optimizer
        optimizer = optim.AdamW(
            self.parameters(),          # self.parameters() = net.parameters()
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999)
        )
        
        # Scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',                 # val_dice를 maximize
            factor=0.5,                 # LR = LR * 0.5
            patience=5,                 # 5 epoch 동안 개선 없으면
            min_lr=1e-7
        )
        
        # 🔥 반환 형식 중요!
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",    # epoch마다 step
                "monitor": "val_dice"   # 이 metric 보고 결정
            }
        }
        
        # 🔥 단순 버전 (scheduler 없으면):
        # return optimizer
    
    #--------------------------------------------------------------------------
    # Helper 메서드들
    #--------------------------------------------------------------------------
    def _compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Loss 계산 (Focal + Dice)"""
        if targets.ndim == 5 and targets.shape[1] == 1:
            targets = targets.squeeze(1)
        
        # Focal Loss
        focal_alpha = 0.25
        focal_gamma = 1.0
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = focal_alpha * (1 - pt) ** focal_gamma * ce_loss
        focal_loss = focal_loss.mean()
        
        # Dice Loss
        probs = torch.softmax(logits, dim=1)
        dice_loss = 0.0
        num_classes = logits.shape[1]
        
        for c in range(num_classes):
            pred_c = probs[:, c]
            target_c = (targets == c).float()
            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()
            dice = (2 * intersection + 1e-8) / (union + 1e-8)
            dice_loss += (1 - dice)
        
        dice_loss = dice_loss / num_classes
        
        return 0.4 * focal_loss + 0.6 * dice_loss
    
    def _compute_metrics(self, logits: torch.Tensor, targets: torch.Tensor) -> Dict:
        """Dice & IoU 계산"""
        if targets.ndim == 5 and targets.shape[1] == 1:
            targets = targets.squeeze(1)
        
        probs = torch.softmax(logits, dim=1)
        pred_class = torch.argmax(probs, dim=1)
        
        dice_scores = []
        iou_scores = []
        num_classes = logits.shape[1]
        
        for c in range(num_classes):
            pred_c = (pred_class == c).float()
            target_c = (targets == c).float()
            
            intersection = (pred_c * target_c).sum()
            union_dice = pred_c.sum() + target_c.sum()
            union_iou = union_dice - intersection
            
            dice = (2 * intersection + 1e-8) / (union_dice + 1e-8)
            iou = (intersection + 1e-8) / (union_iou + 1e-8)
            
            dice_scores.append(dice)
            iou_scores.append(iou)
        
        return {
            "dice": torch.mean(torch.stack(dice_scores)),
            "iou": torch.mean(torch.stack(iou_scores))
        }
    
    #--------------------------------------------------------------------------
    # 선택적 메서드: predict_step() (Inference용)
    #--------------------------------------------------------------------------
    def predict_step(self, batch: Tuple, batch_idx: int) -> Dict:
        """
        Inference/Prediction
        
        사용:
        predictions = trainer.predict(model, dataloader)
        """
        inputs, _, ids = batch
        logits = self(inputs)
        probs = torch.softmax(logits, dim=1)
        pred_class = torch.argmax(probs, dim=1)
        
        return {"prediction": pred_class, "ids": ids}

#==============================================================================
# 2. LightningDataModule - 데이터 관리
#==============================================================================

class SurfaceDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning 데이터 모듈
    
    일반 PyTorch vs Lightning:
    - PyTorch: train_loader = DataLoader(...); val_loader = DataLoader(...)
    - Lightning: class MyDataModule(pl.LightningDataModule)
    
    장점:
    - 데이터 관련 코드를 한 곳에 모음
    - train/val/test/predict 모두 관리
    - 재사용 가능
    """
    
    def __init__(
        self,
        train_images_dir: str,
        train_labels_dir: str,
        batch_size: int = 2,
        num_workers: int = 2,
        val_split: float = 0.2
    ):
        super().__init__()
        self.train_images_dir = train_images_dir
        self.train_labels_dir = train_labels_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_split = val_split
    
    #--------------------------------------------------------------------------
    # 필수 메서드 1: setup()
    #--------------------------------------------------------------------------
    def setup(self, stage: Optional[str] = None):
        """
        데이터셋 준비
        
        stage:
        - 'fit': train + validation
        - 'test': test
        - 'predict': prediction
        - None: 모두
        
        호출 시점:
        - trainer.fit() 전에 자동 호출
        - 각 GPU마다 호출됨 (multi-GPU 시)
        """
        if stage == 'fit' or stage is None:
            # Full dataset 로드
            full_dataset = MyDataset(
                self.train_images_dir,
                self.train_labels_dir
            )
            
            # Train/Val split
            n_total = len(full_dataset)
            n_val = int(n_total * self.val_split)
            n_train = n_total - n_val
            
            # Random split
            import random
            indices = list(range(n_total))
            random.seed(42)
            random.shuffle(indices)
            
            train_indices = indices[:n_train]
            val_indices = indices[n_train:]
            
            # Subset datasets
            self.train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
            self.val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
            
            print(f"Train: {len(self.train_dataset)}, Val: {len(self.val_dataset)}")
    
    #--------------------------------------------------------------------------
    # 필수 메서드 2: train_dataloader()
    #--------------------------------------------------------------------------
    def train_dataloader(self):
        """
        Training DataLoader 반환
        
        호출 시점:
        - trainer.fit() 시 자동 호출
        - 매 epoch마다 새로 생성되지 않음 (persistent_workers=True 시)
        """
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,              # Training은 shuffle
            num_workers=self.num_workers,
            pin_memory=True,           # GPU 전송 속도 향상
            persistent_workers=True,   # Workers 재사용
            drop_last=True             # 마지막 불완전 batch 버림
        )
    
    #--------------------------------------------------------------------------
    # 필수 메서드 3: val_dataloader()
    #--------------------------------------------------------------------------
    def val_dataloader(self):
        """
        Validation DataLoader 반환
        """
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,             # Validation은 shuffle 안 함
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True
        )
    
    #--------------------------------------------------------------------------
    # 선택적: test_dataloader(), predict_dataloader()
    #--------------------------------------------------------------------------
    def test_dataloader(self):
        """Test DataLoader"""
        return DataLoader(self.test_dataset, ...)
    
    def predict_dataloader(self):
        """Prediction DataLoader"""
        return DataLoader(self.predict_dataset, ...)

#==============================================================================
# 3. Callbacks - 학습 이벤트 처리
#==============================================================================

from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor
)

# 3-1. ModelCheckpoint - 모델 저장
checkpoint_callback = ModelCheckpoint(
    dirpath='./checkpoints',                    # 저장 경로
    filename='model-{epoch:02d}-{val_dice:.4f}',  # 파일명 패턴
    monitor='val_dice',                         # 모니터링할 metric
    mode='max',                                 # max: 높을수록 좋음
    save_top_k=3,                              # 상위 3개만 저장
    save_last=True,                            # 마지막 epoch도 저장
    verbose=True,                              # 저장 시 메시지 출력
    save_on_train_epoch_end=False             # Validation 후 저장
)

"""
저장되는 파일:
- model-epoch=00-val_dice=0.4500.ckpt
- model-epoch=05-val_dice=0.4800.ckpt
- model-epoch=10-val_dice=0.5100.ckpt
- last.ckpt

각 checkpoint 내용:
- model weights (state_dict)
- optimizer state
- epoch number
- hyperparameters
- callbacks state
"""

# 3-2. EarlyStopping - 조기 종료
early_stop_callback = EarlyStopping(
    monitor='val_dice',        # 모니터링할 metric
    patience=15,               # 15 epoch 동안 개선 없으면 종료
    mode='max',                # maximize
    verbose=True,              # 종료 시 메시지
    min_delta=0.0001,         # 최소 개선폭 (optional)
    check_on_train_epoch_end=False  # Validation 후 체크
)

"""
동작:
Epoch 10: val_dice=0.50 (best)
Epoch 11: val_dice=0.49 (patience 1/15)
Epoch 12: val_dice=0.48 (patience 2/15)
...
Epoch 25: val_dice=0.49 (patience 15/15) → STOP!
"""

# 3-3. LearningRateMonitor - LR 로깅
lr_monitor = LearningRateMonitor(
    logging_interval='epoch'   # 매 epoch마다 LR 기록
)

"""
효과:
- TensorBoard/CSV에 LR 자동 기록
- ReduceLROnPlateau 등 scheduler 사용 시 유용
"""

#==============================================================================
# 4. Trainer - 학습 실행
#==============================================================================

from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger

# Logger 설정
csv_logger = CSVLogger(
    save_dir='./logs',
    name='my_experiment'
)

tensorboard_logger = TensorBoardLogger(
    save_dir='./logs',
    name='my_experiment'
)

# Trainer 생성
trainer = pl.Trainer(
    # ===== 기본 설정 =====
    max_epochs=100,                    # 최대 epoch 수
    accelerator='gpu',                 # 'gpu', 'cpu', 'tpu'
    devices=1,                         # GPU 개수 (1, 2, ...)
    
    # ===== Multi-GPU 설정 =====
    strategy='ddp',                    # 'ddp', 'ddp_notebook', 'deepspeed'
    sync_batchnorm=True,              # Batch norm 동기화
    
    # ===== Mixed Precision =====
    precision='16-mixed',              # FP16 (메모리 50% 절약, 속도 2배)
    # precision=32,                    # FP32 (기본)
    
    # ===== Gradient Accumulation =====
    accumulate_grad_batches=8,        # 8 batch마다 optimizer step
                                       # Effective batch = batch_size * 8
    
    # ===== Gradient Clipping =====
    gradient_clip_val=1.0,            # Gradient norm을 1.0으로 clip
    gradient_clip_algorithm='norm',   # 'norm' or 'value'
    
    # ===== Logging =====
    logger=[csv_logger, tensorboard_logger],  # 여러 logger 사용 가능
    log_every_n_steps=10,             # 10 step마다 로그
    
    # ===== Callbacks =====
    callbacks=[
        checkpoint_callback,
        early_stop_callback,
        lr_monitor
    ],
    
    # ===== Progress Bar =====
    enable_progress_bar=True,         # tqdm progress bar
    
    # ===== Debugging =====
    fast_dev_run=False,               # True: 1 batch만 실행 (디버깅용)
    overfit_batches=0,                # N batches로 overfitting 테스트
    
    # ===== Validation =====
    val_check_interval=1.0,           # 1.0 = 매 epoch마다
                                       # 0.5 = epoch 중간에도 validation
    check_val_every_n_epoch=1,        # N epoch마다 validation
    
    # ===== Deterministic =====
    deterministic=False,              # True: 재현 가능 (느림)
)

#==============================================================================
# 5. 전체 워크플로우
#==============================================================================

# Step 1: 데이터 준비
datamodule = SurfaceDataModule(
    train_images_dir='/path/to/images',
    train_labels_dir='/path/to/labels',
    batch_size=2,
    num_workers=2,
    val_split=0.2
)

# Step 2: 모델 생성
from monai.networks.nets import SegResNet

net = SegResNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=2,
    init_filters=32
)

model = SurfaceSegmentation3D(
    net=net,
    learning_rate=1e-4,
    weight_decay=1e-4
)

# Step 3: Trainer 생성
trainer = pl.Trainer(
    max_epochs=100,
    accelerator='gpu',
    devices=1,
    precision='16-mixed',
    callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
    logger=csv_logger
)

# Step 4: 학습 실행
trainer.fit(
    model,
    datamodule=datamodule
)

"""
자동 실행되는 것:
1. datamodule.setup('fit') 호출
2. train_dataloader(), val_dataloader() 가져옴
3. 매 epoch마다:
   - Training:
     for batch in train_loader:
         loss = model.training_step(batch, batch_idx)
         loss.backward()
         optimizer.step()
   
   - Validation:
     with torch.no_grad():
         for batch in val_loader:
             model.validation_step(batch, batch_idx)
   
   - Callbacks:
     checkpoint_callback: 모델 저장
     early_stop_callback: 조기 종료 체크
     lr_monitor: LR 로깅
   
   - Scheduler:
     scheduler.step() (ReduceLROnPlateau 등)

4. 학습 종료 후:
   - Best checkpoint 저장
   - 로그 파일 닫기
"""

# Step 5: Checkpoint에서 재개 (선택)
trainer.fit(
    model,
    datamodule=datamodule,
    ckpt_path='checkpoints/best.ckpt'  # 이어서 학습
)

# Step 6: Inference
predictions = trainer.predict(
    model,
    datamodule=datamodule
)

#==============================================================================
# 6. Checkpoint 로딩
#==============================================================================

# 6-1. Training 재개
model = SurfaceSegmentation3D.load_from_checkpoint(
    'checkpoints/best.ckpt',
    net=net  # net은 다시 전달해야 함 (save_hyperparameters에서 제외했으므로)
)
trainer.fit(model, datamodule=datamodule)

# 6-2. Inference만
model = SurfaceSegmentation3D.load_from_checkpoint('checkpoints/best.ckpt', net=net)
model.eval()
model.freeze()  # Gradient 계산 안 함

predictions = trainer.predict(model, datamodule=datamodule)

# 6-3. State dict만 로드 (일반 PyTorch 방식)
checkpoint = torch.load('checkpoints/best.ckpt')
model.load_state_dict(checkpoint['state_dict'])

#==============================================================================
# 7. Logging 확인
#==============================================================================

# 7-1. CSV 로그
import pandas as pd
logs = pd.read_csv('logs/my_experiment/version_0/metrics.csv')
print(logs[['epoch', 'train_loss', 'val_loss', 'val_dice']])

# 7-2. TensorBoard
"""
터미널에서:
tensorboard --logdir=logs/my_experiment

브라우저에서:
http://localhost:6006
"""

#==============================================================================
# 8. 고급 기능
#==============================================================================

# 8-1. Multiple Optimizers (GAN 등)
def configure_optimizers(self):
    opt_g = optim.Adam(self.generator.parameters(), lr=0.0002)
    opt_d = optim.Adam(self.discriminator.parameters(), lr=0.0002)
    return [opt_g, opt_d]

# 8-2. Manual Optimization (강화학습 등)
class MyModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.automatic_optimization = False  # 자동 최적화 끄기
    
    def training_step(self, batch, batch_idx):
        opt = self.optimizers()
        
        # Forward
        loss = self.compute_loss(batch)
        
        # Manual backward
        opt.zero_grad()
        self.manual_backward(loss)
        opt.step()
        
        return loss

# 8-3. Distributed Training (Multi-GPU)
trainer = pl.Trainer(
    accelerator='gpu',
    devices=4,                    # 4개 GPU 사용
    strategy='ddp',               # DistributedDataParallel
    sync_batchnorm=True
)

# 각 GPU가 batch_size만큼 처리
# Total batch = batch_size * num_gpus

# 8-4. Mixed Precision (FP16)
trainer = pl.Trainer(
    precision='16-mixed'          # Automatic Mixed Precision
)

"""
효과:
- 메모리 50% 절약
- 속도 2-3배 향상
- 정확도 거의 동일
"""

#==============================================================================
# 9. 디버깅 팁
#==============================================================================

# 9-1. Fast Dev Run (빠른 테스트)
trainer = pl.Trainer(fast_dev_run=True)
# 각 데이터셋에서 1 batch만 실행 → 코드 오류 빠르게 찾기

# 9-2. Overfit Test
trainer = pl.Trainer(overfit_batches=10)
# 10개 batch로만 학습 → loss 0으로 수렴하는지 확인

# 9-3. Limit Batches (일부만 실행)
trainer = pl.Trainer(
    limit_train_batches=100,      # Training 100 batch만
    limit_val_batches=20          # Validation 20 batch만
)

# 9-4. Profiler (성능 분석)
from pytorch_lightning.profilers import SimpleProfiler

trainer = pl.Trainer(
    profiler=SimpleProfiler()
)

"""
출력 예:
Action                  | Mean duration (s) | Total time (s)
----------------------------------------------------------------
model.forward           |     0.010        |    10.5
model.backward          |     0.015        |    15.2
...
"""

print("\n✅ PyTorch Lightning 완벽 가이드 완료!")
print("핵심 요약:")
print("1. LightningModule: forward, training_step, validation_step, configure_optimizers")
print("2. LightningDataModule: setup, train_dataloader, val_dataloader")
print("3. Trainer: fit(model, datamodule)")
print("4. Callbacks: ModelCheckpoint, EarlyStopping, LearningRateMonitor")
