# PyTorch Lightning 핵심 스니펫 모음
# 자주 사용하는 패턴들

"""
이 파일은 PyTorch Lightning에서 자주 사용하는
코드 패턴들을 정리한 참고 자료입니다.
"""

#==============================================================================
# 스니펫 1: 기본 모델 템플릿
#==============================================================================

import pytorch_lightning as pl
import torch.nn as nn
import torch.optim as optim

class MyModel(pl.LightningModule):
    def __init__(self, input_dim, hidden_dim, output_dim, lr=1e-3):
        super().__init__()
        self.save_hyperparameters()  # ← 이거 필수!
        
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        self.lr = lr
    
    def forward(self, x):
        return self.model(x)
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = nn.functional.mse_loss(y_hat, y)
        self.log('train_loss', loss)
        return loss  # ← loss만 반환!
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = nn.functional.mse_loss(y_hat, y)
        self.log('val_loss', loss)
        return loss
    
    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)

#==============================================================================
# 스니펫 2: Optimizer + Scheduler
#==============================================================================

def configure_optimizers(self):
    # Optimizer
    optimizer = optim.AdamW(
        self.parameters(),
        lr=1e-4,
        weight_decay=1e-4
    )
    
    # Scheduler (선택 1: CosineAnnealing)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=self.trainer.max_epochs,
        eta_min=1e-7
    )
    
    # Scheduler (선택 2: ReduceLROnPlateau)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',        # 'max' for accuracy, 'min' for loss
        factor=0.5,        # new_lr = lr * factor
        patience=5,        # epochs to wait
        min_lr=1e-7
    )
    
    # 반환
    return {
        "optimizer": optimizer,
        "lr_scheduler": {
            "scheduler": scheduler,
            "interval": "epoch",     # 'epoch' or 'step'
            "monitor": "val_dice",   # metric to monitor (ReduceLROnPlateau용)
            "frequency": 1           # step every N epochs
        }
    }

#==============================================================================
# 스니펫 3: self.log() 사용법
#==============================================================================

def training_step(self, batch, batch_idx):
    loss = ...
    
    # 기본 로깅
    self.log('train_loss', loss)
    
    # 옵션 지정
    self.log('train_loss', loss,
             on_step=True,      # 매 step마다 로그 (default: True in training)
             on_epoch=True,     # epoch 평균도 로그 (default: False)
             prog_bar=True,     # Progress bar에 표시
             logger=True,       # Logger에 기록 (TensorBoard, CSV)
             sync_dist=True,    # Multi-GPU 동기화 (필수!)
             batch_size=32)     # Batch size (averaging용)
    
    # Validation에서는 on_step=False가 기본
    def validation_step(self, batch, batch_idx):
        loss = ...
        self.log('val_loss', loss,
                 on_step=False,   # Step마다 로그 안 함
                 on_epoch=True,   # Epoch 평균만
                 prog_bar=True,
                 sync_dist=True)

#==============================================================================
# 스니펫 4: Callbacks 설정
#==============================================================================

from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor
)

# Best model 저장
checkpoint_callback = ModelCheckpoint(
    dirpath='./checkpoints',
    filename='model-{epoch:02d}-{val_acc:.4f}',
    monitor='val_acc',
    mode='max',
    save_top_k=3,
    save_last=True
)

# Early stopping
early_stop = EarlyStopping(
    monitor='val_acc',
    patience=10,
    mode='max',
    verbose=True
)

# LR 모니터링
lr_monitor = LearningRateMonitor(logging_interval='epoch')

# Trainer에 전달
trainer = pl.Trainer(
    callbacks=[checkpoint_callback, early_stop, lr_monitor]
)

#==============================================================================
# 스니펫 5: Trainer 설정 (단일 GPU)
#==============================================================================

trainer = pl.Trainer(
    max_epochs=100,
    accelerator='gpu',
    devices=1,
    precision='16-mixed',              # FP16 (메모리 50% 절약)
    accumulate_grad_batches=8,         # Gradient accumulation
    gradient_clip_val=1.0,             # Gradient clipping
    log_every_n_steps=10,
    callbacks=[...],
    logger=CSVLogger('.')
)

#==============================================================================
# 스니펫 6: Trainer 설정 (Multi-GPU)
#==============================================================================

trainer = pl.Trainer(
    max_epochs=100,
    accelerator='gpu',
    devices=4,                         # 4 GPUs
    strategy='ddp',                    # DistributedDataParallel
    precision='16-mixed',
    sync_batchnorm=True,              # BatchNorm 동기화
    accumulate_grad_batches=8,
    gradient_clip_val=1.0,
    callbacks=[...],
    logger=CSVLogger('.')
)

# 주의: 
# - 각 GPU가 batch_size만큼 처리
# - Effective batch = batch_size * num_gpus * accumulate_grad_batches
# - self.log(..., sync_dist=True) 필수!

#==============================================================================
# 스니펫 7: DataModule 템플릿
#==============================================================================

from torch.utils.data import Dataset, DataLoader, random_split

class MyDataModule(pl.LightningDataModule):
    def __init__(self, data_dir, batch_size=32, num_workers=4):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
    
    def prepare_data(self):
        # 다운로드 (1번만, rank 0에서만)
        # self.x = y 할당 금지!
        pass
    
    def setup(self, stage=None):
        # Dataset 생성 (매번, 모든 GPU에서)
        if stage == 'fit' or stage is None:
            full_dataset = MyDataset(self.data_dir)
            self.train_ds, self.val_ds = random_split(
                full_dataset, [0.8, 0.2]
            )
    
    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True
        )

#==============================================================================
# 스니펫 8: 학습 실행
#==============================================================================

# 1. 모델과 데이터 준비
model = MyModel(input_dim=784, hidden_dim=128, output_dim=10)
datamodule = MyDataModule(data_dir='./data', batch_size=32)

# 2. Trainer 생성
trainer = pl.Trainer(max_epochs=10, accelerator='gpu', devices=1)

# 3. 학습
trainer.fit(model, datamodule)

# 4. 테스트
trainer.test(model, datamodule, ckpt_path='best')

# 5. 예측
predictions = trainer.predict(model, datamodule)

#==============================================================================
# 스니펫 9: Checkpoint 로딩
#==============================================================================

# 방법 1: 학습 재개
model = MyModel.load_from_checkpoint('checkpoints/best.ckpt')
trainer.fit(model, datamodule)

# 방법 2: Inference만
model = MyModel.load_from_checkpoint('checkpoints/best.ckpt')
model.eval()
model.freeze()

# 방법 3: State dict만 (일반 PyTorch)
checkpoint = torch.load('checkpoints/best.ckpt')
model.load_state_dict(checkpoint['state_dict'])

#==============================================================================
# 스니펫 10: 로그 확인
#==============================================================================

import pandas as pd

# CSV 로그 읽기
logs = pd.read_csv('lightning_logs/version_0/metrics.csv')
print(logs[['epoch', 'train_loss', 'val_loss']].dropna())

# 특정 metric 확인
val_dice = logs['val_dice'].dropna().values
print(f"Best val_dice: {val_dice.max():.4f}")

#==============================================================================
# 스니펫 11: Custom Callback
#==============================================================================

from pytorch_lightning.callbacks import Callback

class MyCallback(Callback):
    def on_train_start(self, trainer, pl_module):
        print("🔥 Training started!")
    
    def on_train_epoch_end(self, trainer, pl_module):
        print(f"Epoch {trainer.current_epoch} finished")
        
        # Current metrics
        metrics = trainer.callback_metrics
        if 'val_dice' in metrics:
            print(f"  Val Dice: {metrics['val_dice']:.4f}")
        
        # Current LR
        lr = trainer.optimizers[0].param_groups[0]['lr']
        print(f"  LR: {lr:.2e}")
    
    def on_train_end(self, trainer, pl_module):
        print("✅ Training completed!")

# 사용
trainer = pl.Trainer(callbacks=[MyCallback()])

#==============================================================================
# 스니펫 12: Multiple Metrics
#==============================================================================

def training_step(self, batch, batch_idx):
    x, y = batch
    y_hat = self(x)
    
    # Loss
    loss = F.mse_loss(y_hat, y)
    
    # Accuracy
    preds = y_hat.argmax(dim=1)
    acc = (preds == y).float().mean()
    
    # 여러 metric 로깅
    self.log('train_loss', loss, prog_bar=True)
    self.log('train_acc', acc, prog_bar=True)
    
    # Dict로 한번에 (선택)
    self.log_dict({
        'train_loss': loss,
        'train_acc': acc
    }, prog_bar=True)
    
    return loss

#==============================================================================
# 스니펫 13: Manual Backward (고급)
#==============================================================================

class MyModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.automatic_optimization = False  # 자동 최적화 끄기
    
    def training_step(self, batch, batch_idx):
        opt = self.optimizers()
        
        # Forward
        x, y = batch
        y_hat = self(x)
        loss = F.mse_loss(y_hat, y)
        
        # Manual backward
        opt.zero_grad()
        self.manual_backward(loss)  # Lightning의 backward
        opt.step()
        
        self.log('train_loss', loss)
        return loss

#==============================================================================
# 스니펫 14: Gradient Accumulation 수동 제어
#==============================================================================

def training_step(self, batch, batch_idx):
    loss = self.compute_loss(batch)
    
    # Gradient accumulation 확인
    is_accumulating = (batch_idx + 1) % self.trainer.accumulate_grad_batches != 0
    
    if not is_accumulating:
        # 이번 step에서 optimizer.step() 실행됨
        print(f"Step {self.global_step}: optimizer.step()")
    
    return loss

#==============================================================================
# 스니펫 15: Debugging
#==============================================================================

# 빠른 테스트 (1 batch만)
trainer = pl.Trainer(fast_dev_run=True)

# Overfitting 테스트 (10 batches)
trainer = pl.Trainer(overfit_batches=10)

# 일부만 사용
trainer = pl.Trainer(
    limit_train_batches=100,  # Training 100 batches
    limit_val_batches=20      # Validation 20 batches
)

# Profiling
from pytorch_lightning.profilers import SimpleProfiler
trainer = pl.Trainer(profiler=SimpleProfiler())

#==============================================================================
# 스니펫 16: Custom Metric
#==============================================================================

from torchmetrics import Metric

class DiceScore(Metric):
    def __init__(self):
        super().__init__()
        self.add_state("dice_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")
    
    def update(self, preds, target):
        dice = compute_dice(preds, target)
        self.dice_sum += dice
        self.total += 1
    
    def compute(self):
        return self.dice_sum / self.total

# 사용
class MyModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.dice_metric = DiceScore()
    
    def validation_step(self, batch, batch_idx):
        preds = self(batch[0])
        target = batch[1]
        
        # Update metric
        self.dice_metric.update(preds, target)
        
        # Log at epoch end
        self.log('val_dice', self.dice_metric, on_epoch=True)

#==============================================================================
# 스니펫 17: 유용한 속성들
#==============================================================================

class MyModel(pl.LightningModule):
    def training_step(self, batch, batch_idx):
        # 현재 epoch
        current_epoch = self.current_epoch
        
        # 전체 step 수
        global_step = self.global_step
        
        # Device
        device = self.device
        
        # Trainer 접근
        trainer = self.trainer
        max_epochs = trainer.max_epochs
        
        # Logger 접근
        logger = self.logger
        
        # DataModule 접근
        datamodule = trainer.datamodule
        
        # 조건부 실행
        if batch_idx == 0:
            print(f"Epoch {current_epoch}/{max_epochs}")
        
        return loss

#==============================================================================
# 스니펫 18: 주요 에러 & 해결법
#==============================================================================

"""
에러 1: training_step에서 Dict 반환
❌ return {'loss': loss, 'acc': acc}
✅ return loss

에러 2: optimizer.zero_grad() 호출
❌ optimizer.zero_grad()  # Lightning이 자동 처리
✅ (호출하지 않음)

에러 3: model.eval() 호출
❌ self.eval()  # Lightning이 자동 처리
✅ (호출하지 않음)

에러 4: prepare_data에서 state 할당
❌ def prepare_data(self):
      self.train_ds = MyDataset()
✅ def setup(self, stage):
      self.train_ds = MyDataset()

에러 5: Multi-GPU인데 sync_dist=True 안 함
❌ self.log('loss', loss)
✅ self.log('loss', loss, sync_dist=True)

에러 6: Checkpoint 경로 오류
❌ trainer.test(model, ckpt_path='checkpoints/best.ckpt')
✅ trainer.test(model, ckpt_path='best')  # 자동으로 best 찾음
"""

#==============================================================================
# 스니펫 19: 일반 PyTorch → Lightning 변환
#==============================================================================

"""
일반 PyTorch:
"""
model = MyModel()
optimizer = optim.Adam(model.parameters())
criterion = nn.CrossEntropyLoss()

for epoch in range(100):
    # Training
    model.train()
    for batch in train_loader:
        x, y = batch
        optimizer.zero_grad()
        y_hat = model(x)
        loss = criterion(y_hat, y)
        loss.backward()
        optimizer.step()
    
    # Validation
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            x, y = batch
            y_hat = model(x)
            loss = criterion(y_hat, y)

"""
Lightning:
"""
class MyModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = ...
        self.criterion = nn.CrossEntropyLoss()
    
    def forward(self, x):
        return self.model(x)
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        self.log('train_loss', loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        self.log('val_loss', loss)
    
    def configure_optimizers(self):
        return optim.Adam(self.parameters())

trainer = pl.Trainer(max_epochs=100)
trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

#==============================================================================
# 스니펫 20: Best Practices 요약
#==============================================================================

"""
✅ 항상 할 것:

1. save_hyperparameters() 사용
   def __init__(self, lr=1e-3):
       super().__init__()
       self.save_hyperparameters()

2. self.log()로 모든 metric 기록
   self.log('train_loss', loss, on_step=True, on_epoch=True)

3. Multi-GPU면 sync_dist=True
   self.log('val_dice', dice, sync_dist=True)

4. training_step에서 loss만 return
   return loss  # Dict 반환 금지

5. DataLoader에서 persistent_workers=True
   DataLoader(..., num_workers=4, persistent_workers=True)

6. precision='16-mixed' 사용 (메모리, 속도)
   trainer = pl.Trainer(precision='16-mixed')

7. gradient_clip_val 사용 (학습 안정화)
   trainer = pl.Trainer(gradient_clip_val=1.0)

8. Callbacks 활용
   - ModelCheckpoint: Best model 저장
   - EarlyStopping: 조기 종료
   - LearningRateMonitor: LR 추적

9. CSVLogger 사용 (간단, 분석 쉬움)
   logger = CSVLogger(save_dir='.')

10. accumulate_grad_batches로 큰 batch 시뮬레이션
    trainer = pl.Trainer(accumulate_grad_batches=8)

❌ 하지 말 것:

1. training_step에서 optimizer.zero_grad()
2. validation_step에서 model.eval()
3. prepare_data()에서 self.x = y 할당
4. Multi-GPU인데 sync_dist=True 안 함
5. training_step에서 Dict 반환
"""

print("✅ PyTorch Lightning 핵심 스니펫 모음 완료!")
