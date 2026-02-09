# PyTorch Lightning - 빠른 참조 가이드

## 📚 목차
1. [기본 구조](#기본-구조)
2. [LightningModule 필수 메서드](#lightningmodule-필수-메서드)
3. [LightningDataModule 필수 메서드](#lightningdatamodule-필수-메서드)
4. [Trainer 주요 파라미터](#trainer-주요-파라미터)
5. [Callbacks](#callbacks)
6. [빠른 시작 템플릿](#빠른-시작-템플릿)

---

## 기본 구조

```python
# 1. Model 정의
class MyModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.save_hyperparameters()
        # 모델 정의
    
    def forward(self, x):
        # 순전파
        return output
    
    def training_step(self, batch, batch_idx):
        # 1 batch 학습
        return loss
    
    def configure_optimizers(self):
        # Optimizer
        return optimizer

# 2. DataModule 정의
class MyDataModule(pl.LightningDataModule):
    def setup(self, stage):
        # Dataset 생성
        pass
    
    def train_dataloader(self):
        # DataLoader
        return dataloader

# 3. 학습
trainer = pl.Trainer(max_epochs=10)
trainer.fit(model, datamodule)
```

---

## LightningModule 필수 메서드

### `__init__()`
```python
def __init__(self, lr=1e-3):
    super().__init__()
    self.save_hyperparameters()  # 필수!
    self.model = nn.Linear(10, 1)
```

### `forward()`
```python
def forward(self, x):
    return self.model(x)
```

### `training_step()`
```python
def training_step(self, batch, batch_idx):
    x, y = batch
    y_hat = self(x)
    loss = F.mse_loss(y_hat, y)
    self.log('train_loss', loss)
    return loss  # 필수!
```

### `validation_step()`
```python
def validation_step(self, batch, batch_idx):
    x, y = batch
    y_hat = self(x)
    loss = F.mse_loss(y_hat, y)
    self.log('val_loss', loss)
    return loss
```

### `configure_optimizers()`
```python
# 방법 1: Optimizer만
def configure_optimizers(self):
    return torch.optim.Adam(self.parameters(), lr=1e-3)

# 방법 2: Optimizer + Scheduler
def configure_optimizers(self):
    optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    return {
        "optimizer": optimizer,
        "lr_scheduler": {
            "scheduler": scheduler,
            "interval": "epoch",
            "monitor": "val_loss"
        }
    }
```

---

## LightningDataModule 필수 메서드

### `prepare_data()`
```python
def prepare_data(self):
    # 다운로드 (1번만, rank 0에서만)
    # self.x = y 할당 금지!
    download_dataset()
```

### `setup(stage)`
```python
def setup(self, stage):
    if stage == 'fit':
        # Train/Val dataset
        self.train_ds = MyDataset('train')
        self.val_ds = MyDataset('val')
    
    if stage == 'test':
        # Test dataset
        self.test_ds = MyDataset('test')
```

### `train_dataloader()`
```python
def train_dataloader(self):
    return DataLoader(
        self.train_ds,
        batch_size=32,
        shuffle=True,
        num_workers=4
    )
```

### `val_dataloader()`
```python
def val_dataloader(self):
    return DataLoader(
        self.val_ds,
        batch_size=32,
        shuffle=False,
        num_workers=4
    )
```

---

## Trainer 주요 파라미터

### 기본 설정
```python
trainer = pl.Trainer(
    max_epochs=100,              # 최대 epoch
    accelerator='gpu',           # 'gpu', 'cpu', 'tpu'
    devices=1,                   # GPU 개수
    precision='16-mixed',        # Mixed precision
    logger=CSVLogger('.'),       # Logger
    callbacks=[...]              # Callbacks
)
```

### GPU/분산 학습
```python
# 단일 GPU
trainer = pl.Trainer(accelerator='gpu', devices=1)

# Multi-GPU (DDP)
trainer = pl.Trainer(
    accelerator='gpu',
    devices=2,
    strategy='ddp',              # 'ddp' or 'ddp_notebook'
    sync_batchnorm=True
)
```

### 메모리 최적화
```python
trainer = pl.Trainer(
    precision='16-mixed',        # FP16 mixed precision
    accumulate_grad_batches=8,   # Gradient accumulation
    gradient_clip_val=1.0        # Gradient clipping
)
```

### 디버깅
```python
trainer = pl.Trainer(
    fast_dev_run=True,           # 1 batch만 실행
    overfit_batches=10,          # 10 batch로 overfitting 테스트
    limit_train_batches=0.1,     # 10%만 사용
    log_every_n_steps=1          # 매 step마다 log
)
```

---

## Callbacks

### ModelCheckpoint
```python
from pytorch_lightning.callbacks import ModelCheckpoint

checkpoint = ModelCheckpoint(
    dirpath='./checkpoints',
    filename='model-{epoch:02d}-{val_loss:.4f}',
    monitor='val_loss',
    mode='min',
    save_top_k=3
)
```

### EarlyStopping
```python
from pytorch_lightning.callbacks import EarlyStopping

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    mode='min'
)
```

### LearningRateMonitor
```python
from pytorch_lightning.callbacks import LearningRateMonitor

lr_monitor = LearningRateMonitor(logging_interval='epoch')
```

### Custom Callback
```python
from pytorch_lightning.callbacks import Callback

class MyCallback(Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        print(f"Epoch {trainer.current_epoch} finished!")
```

---

## 빠른 시작 템플릿

### 최소 템플릿
```python
import pytorch_lightning as pl
import torch.nn as nn
import torch.optim as optim

# Model
class MyModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.save_hyperparameters()
        self.layer = nn.Linear(10, 1)
    
    def forward(self, x):
        return self.layer(x)
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = nn.functional.mse_loss(self(x), y)
        self.log('train_loss', loss)
        return loss
    
    def configure_optimizers(self):
        return optim.Adam(self.parameters())

# DataModule
class MyDataModule(pl.LightningDataModule):
    def setup(self, stage):
        self.train_ds = MyDataset()
    
    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=32)

# 학습
model = MyModel()
datamodule = MyDataModule()
trainer = pl.Trainer(max_epochs=10)
trainer.fit(model, datamodule)
```

### 프로덕션 템플릿
```python
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger

# Model (위와 동일)

# DataModule (위와 동일)

# Callbacks
checkpoint = ModelCheckpoint(
    monitor='val_loss',
    mode='min',
    save_top_k=3
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10
)

# Trainer
trainer = pl.Trainer(
    max_epochs=100,
    accelerator='gpu',
    devices=1,
    precision='16-mixed',
    callbacks=[checkpoint, early_stop],
    logger=CSVLogger('.'),
    gradient_clip_val=1.0,
    accumulate_grad_batches=8
)

# 학습
trainer.fit(model, datamodule)

# 테스트
trainer.test(model, datamodule, ckpt_path='best')
```

---

## self.log() 옵션

```python
self.log(
    'metric_name',      # Metric 이름
    value,              # 값
    on_step=True,       # Step마다 log
    on_epoch=True,      # Epoch 평균 log
    prog_bar=True,      # Progress bar 표시
    logger=True,        # Logger에 기록
    sync_dist=True,     # Multi-GPU 동기화 (필수!)
    rank_zero_only=False
)
```

---

## Checkpoint 로딩

```python
# 방법 1: 학습 재개
trainer.fit(model, datamodule, ckpt_path='./checkpoints/best.ckpt')

# 방법 2: Model만 로드
model = MyModel.load_from_checkpoint('./checkpoints/best.ckpt')

# 방법 3: State dict 로드
checkpoint = torch.load('./checkpoints/best.ckpt')
model.load_state_dict(checkpoint['state_dict'])
```

---

## 자주 사용하는 속성

### LightningModule 내부에서
```python
self.current_epoch        # 현재 epoch 번호
self.global_step          # 전체 step 수
self.device               # 현재 device
self.trainer              # Trainer 객체
self.logger               # Logger 객체
```

### Trainer 객체에서
```python
trainer.current_epoch     # 현재 epoch
trainer.max_epochs        # 최대 epoch
trainer.callback_metrics  # 현재 metrics (dict)
trainer.optimizers        # Optimizers (list)
```

---

## 주의사항

### ✅ 해야 할 것
- `self.save_hyperparameters()` 항상 사용
- `training_step`에서 loss만 return
- Multi-GPU면 `sync_dist=True`
- `val_dataloader`는 `shuffle=False`

### ❌ 하지 말아야 할 것
- `training_step`에서 `optimizer.zero_grad()` 호출
- `validation_step`에서 `model.eval()` 호출
- `prepare_data()`에서 `self.x = y` 할당
- `training_step`에서 dict return

---

## 디버깅 팁

### 빠른 테스트
```python
# 1 batch만 실행
trainer = pl.Trainer(fast_dev_run=True)

# 10 batch로 overfitting 테스트
trainer = pl.Trainer(overfit_batches=10)

# 10%만 사용
trainer = pl.Trainer(limit_train_batches=0.1, limit_val_batches=0.1)
```

### 로그 확인
```python
# CSV 로그 읽기
import pandas as pd
logs = pd.read_csv('./lightning_logs/version_0/metrics.csv')
print(logs.head())
```

### GPU 메모리 확인
```python
import torch
print(f"Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print(f"Reserved: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
```

---

## 유용한 링크

- 공식 문서: https://lightning.ai/docs/pytorch/stable/
- GitHub: https://github.com/Lightning-AI/pytorch-lightning
- 예제: https://lightning.ai/docs/pytorch/stable/tutorials.html
- Forum: https://github.com/Lightning-AI/pytorch-lightning/discussions

---

## 버전별 차이

### PyTorch Lightning 1.x vs 2.x
```python
# 1.x (구버전)
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ...

# 2.x (신버전, 권장)
import lightning as L
trainer = L.Trainer()
```

이 가이드는 PyTorch Lightning 2.x 기준입니다.
