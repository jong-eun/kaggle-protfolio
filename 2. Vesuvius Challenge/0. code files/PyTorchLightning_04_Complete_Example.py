# PyTorch Lightning - 완전 가이드 요약

"""
┌──────────────────────────────────────────────────────────────────────┐
│                  PyTorch Lightning 전체 구조                          │
├──────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  1. LightningModule (모델 + 학습 로직)                                │
│     ├─ __init__(): 모델 초기화                                        │
│     ├─ forward(): 순전파                                             │
│     ├─ training_step(): 1 batch 학습                                │
│     ├─ validation_step(): 1 batch 검증                              │
│     └─ configure_optimizers(): Optimizer + Scheduler                │
│                                                                       │
│  2. LightningDataModule (데이터 관리)                                │
│     ├─ prepare_data(): 다운로드 (1번만)                              │
│     ├─ setup(): Dataset 생성 (매번)                                  │
│     ├─ train_dataloader(): Training DataLoader                      │
│     └─ val_dataloader(): Validation DataLoader                      │
│                                                                       │
│  3. Trainer (학습 실행)                                               │
│     ├─ fit(): 학습 실행                                              │
│     ├─ Callbacks: ModelCheckpoint, EarlyStopping, ...               │
│     └─ Logger: TensorBoard, CSV, ...                                │
│                                                                       │
└──────────────────────────────────────────────────────────────────────┘
"""

#=============================================================================
# 완전한 실전 예제: MNIST 분류
#=============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from torchvision import datasets, transforms
from typing import Optional

#-----------------------------------------------------------------------------
# Step 1: LightningModule 정의
#-----------------------------------------------------------------------------

class MNISTModel(pl.LightningModule):
    """MNIST 분류 모델"""
    
    def __init__(
        self,
        input_dim: int = 784,
        hidden_dim: int = 256,
        output_dim: int = 10,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4
    ):
        super().__init__()
        
        # 🔥 하이퍼파라미터 저장
        self.save_hyperparameters()
        
        # 모델 정의
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Hyperparameters
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
    
    def forward(self, x):
        """순전파"""
        return self.network(x)
    
    def training_step(self, batch, batch_idx):
        """1 batch 학습"""
        x, y = batch
        
        # Forward
        logits = self(x)
        loss = self.criterion(logits, y)
        
        # Accuracy
        preds = logits.argmax(dim=1)
        acc = (preds == y).float().mean()
        
        # Logging
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train_acc', acc, on_step=True, on_epoch=True, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        """1 batch 검증"""
        x, y = batch
        
        # Forward
        logits = self(x)
        loss = self.criterion(logits, y)
        
        # Accuracy
        preds = logits.argmax(dim=1)
        acc = (preds == y).float().mean()
        
        # Logging
        self.log('val_loss', loss, on_epoch=True, prog_bar=True)
        self.log('val_acc', acc, on_epoch=True, prog_bar=True)
        
        return loss
    
    def test_step(self, batch, batch_idx):
        """1 batch 테스트"""
        x, y = batch
        
        logits = self(x)
        loss = self.criterion(logits, y)
        
        preds = logits.argmax(dim=1)
        acc = (preds == y).float().mean()
        
        self.log('test_loss', loss, on_epoch=True)
        self.log('test_acc', acc, on_epoch=True)
        
        return loss
    
    def configure_optimizers(self):
        """Optimizer + Scheduler"""
        optimizer = optim.Adam(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.max_epochs,
            eta_min=1e-6
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch"
            }
        }

#-----------------------------------------------------------------------------
# Step 2: LightningDataModule 정의
#-----------------------------------------------------------------------------

class MNISTDataModule(pl.LightningDataModule):
    """MNIST 데이터 관리"""
    
    def __init__(
        self,
        data_dir: str = './data',
        batch_size: int = 32,
        num_workers: int = 4
    ):
        super().__init__()
        self.save_hyperparameters()
        
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        # Transform
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
            transforms.Lambda(lambda x: x.view(-1))  # Flatten to 784
        ])
    
    def prepare_data(self):
        """데이터 다운로드 (1번만)"""
        # Download MNIST
        datasets.MNIST(self.data_dir, train=True, download=True)
        datasets.MNIST(self.data_dir, train=False, download=True)
    
    def setup(self, stage: Optional[str] = None):
        """Dataset 생성"""
        if stage == 'fit' or stage is None:
            # Full training set
            mnist_full = datasets.MNIST(
                self.data_dir,
                train=True,
                transform=self.transform
            )
            
            # Train/Val split
            self.train_dataset, self.val_dataset = random_split(
                mnist_full,
                [55000, 5000],
                generator=torch.Generator().manual_seed(42)
            )
        
        if stage == 'test' or stage is None:
            # Test set
            self.test_dataset = datasets.MNIST(
                self.data_dir,
                train=False,
                transform=self.transform
            )
    
    def train_dataloader(self):
        """Training DataLoader"""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def val_dataloader(self):
        """Validation DataLoader"""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def test_dataloader(self):
        """Test DataLoader"""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

#-----------------------------------------------------------------------------
# Step 3: 학습 실행
#-----------------------------------------------------------------------------

def main():
    # 1. Model 생성
    model = MNISTModel(
        input_dim=784,
        hidden_dim=256,
        output_dim=10,
        learning_rate=1e-3,
        weight_decay=1e-4
    )
    
    # 2. DataModule 생성
    datamodule = MNISTDataModule(
        data_dir='./data',
        batch_size=32,
        num_workers=4
    )
    
    # 3. Callbacks 설정
    checkpoint_callback = ModelCheckpoint(
        dirpath='./checkpoints',
        filename='mnist-{epoch:02d}-{val_acc:.4f}',
        monitor='val_acc',
        mode='max',
        save_top_k=3,
        verbose=True
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val_acc',
        patience=5,
        mode='max',
        verbose=True
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    
    # 4. Logger 설정
    csv_logger = CSVLogger(save_dir='./logs', name='mnist')
    
    # 5. Trainer 생성
    trainer = pl.Trainer(
        max_epochs=20,
        accelerator='gpu',
        devices=1,
        precision='16-mixed',
        callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
        logger=csv_logger,
        log_every_n_steps=10
    )
    
    # 🔥 6. 학습 실행
    trainer.fit(model, datamodule)
    
    # 🔥 7. 테스트
    trainer.test(model, datamodule, ckpt_path='best')
    
    # 8. 결과 확인
    import pandas as pd
    logs = pd.read_csv('./logs/mnist/version_0/metrics.csv')
    print("\n=== Training Results ===")
    print(logs[['epoch', 'train_loss', 'val_loss', 'val_acc']].dropna())

if __name__ == '__main__':
    main()

#=============================================================================
# 실행 결과 예시
#=============================================================================

"""
🔥 Memory Optimized Settings:
   IMG_SIZE: (832, 1088) (32의 배수)
   BATCH_SIZE: 2
   GRAD_ACCUM: 8
   Effective Batch: 16

GPU available: True, used: True
TPU available: False, using: 0 TPU cores
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]

  | Name      | Type       | Params
-----------------------------------------
0 | network   | Sequential | 235 K
-----------------------------------------
235 K     Trainable params
0         Non-trainable params
235 K     Total params
0.941     Total estimated model params size (MB)

Epoch 0: 100%|██████████| 1719/1719 [00:20<00:00, 83.96it/s, 
    train_loss=0.245, train_acc=0.927, val_loss=0.112, val_acc=0.967]

Metric val_acc improved. New best score: 0.967
Epoch 0, global step 1719: 'val_acc' reached 0.96700, 
    saving model to './checkpoints/mnist-epoch=00-val_acc=0.9670.ckpt'

Epoch 1: 100%|██████████| 1719/1719 [00:19<00:00, 87.12it/s, 
    train_loss=0.108, train_acc=0.969, val_loss=0.089, val_acc=0.974]

Metric val_acc improved. New best score: 0.974
...

Epoch 15: 100%|██████████| 1719/1719 [00:19<00:00, 87.45it/s, 
    train_loss=0.021, train_acc=0.994, val_loss=0.064, val_acc=0.983]

Early stopping triggered. Best val_acc=0.983

Testing: 100%|██████████| 313/313 [00:03<00:00, 99.87it/s]

=== Test Results ===
test_loss: 0.0623
test_acc: 0.9821

=== Training Results ===
   epoch  train_loss  val_loss  val_acc
0    0.0    0.245123  0.112456  0.9670
1    1.0    0.108234  0.089123  0.9740
2    2.0    0.087456  0.078234  0.9775
...
15  15.0    0.021234  0.064123  0.9830
"""

#=============================================================================
# 일반 PyTorch vs PyTorch Lightning 비교
#=============================================================================

"""
┌─────────────────────────────────────────────────────────────────────┐
│              일반 PyTorch vs PyTorch Lightning                       │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  일반 PyTorch (복잡):                                                 │
│  ├─ Training loop 직접 작성 (~100줄)                                 │
│  ├─ Validation loop 직접 작성                                        │
│  ├─ Logging 직접 구현                                                │
│  ├─ Checkpointing 직접 구현                                          │
│  ├─ Early stopping 직접 구현                                         │
│  ├─ Multi-GPU 직접 구현                                              │
│  ├─ Mixed precision 직접 구현                                        │
│  └─ 디버깅 어려움                                                     │
│                                                                      │
│  PyTorch Lightning (간단):                                           │
│  ├─ training_step() 구현만 (~10줄)                                  │
│  ├─ trainer.fit() 호출                                              │
│  ├─ Logging 자동                                                     │
│  ├─ Checkpointing 자동                                               │
│  ├─ Callbacks로 Early stopping                                      │
│  ├─ devices=2로 Multi-GPU                                           │
│  ├─ precision='16-mixed'로 Mixed precision                          │
│  └─ 디버깅 쉬움                                                       │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
"""

#=============================================================================
# 핵심 개념 요약
#=============================================================================

"""
🔥 LightningModule의 핵심:
1. forward(): 순전파 정의
2. training_step(): 1 batch 학습 로직
3. validation_step(): 1 batch 검증 로직
4. configure_optimizers(): Optimizer + Scheduler

🔥 LightningDataModule의 핵심:
1. prepare_data(): 다운로드 (1번만)
2. setup(): Dataset 생성 (매번)
3. train_dataloader(): Training DataLoader
4. val_dataloader(): Validation DataLoader

🔥 Trainer의 핵심:
1. max_epochs: 최대 epoch
2. accelerator: 'gpu' or 'cpu'
3. devices: GPU 개수
4. precision: '16-mixed' for mixed precision
5. callbacks: ModelCheckpoint, EarlyStopping, etc.
6. logger: CSVLogger, TensorBoardLogger, etc.

🔥 학습 흐름:
trainer.fit(model, datamodule)
→ prepare_data()
→ setup('fit')
→ train_dataloader()
→ val_dataloader()
→ Training loop (자동)
→ Validation loop (자동)
→ Callbacks (자동)
→ Logging (자동)
"""

#=============================================================================
# Best Practices
#=============================================================================

"""
✅ Best Practices:

1. save_hyperparameters() 항상 사용
   def __init__(self, lr=1e-3):
       super().__init__()
       self.save_hyperparameters()  # lr 자동 저장

2. self.log()로 모든 metric 기록
   self.log('train_loss', loss, on_step=True, on_epoch=True)

3. Multi-GPU면 sync_dist=True
   self.log('val_dice', dice, sync_dist=True)

4. training_step에서 loss만 return
   return loss  # Dict 반환 금지

5. Callbacks 활용
   - ModelCheckpoint: Best model 저장
   - EarlyStopping: 조기 종료
   - LearningRateMonitor: LR 추적

6. CSVLogger 사용 (간단, 분석 쉬움)
   logger = CSVLogger(save_dir='./logs')

7. precision='16-mixed' 사용 (메모리 절약, 속도 향상)
   trainer = pl.Trainer(precision='16-mixed')

8. gradient_clip_val 사용 (학습 안정화)
   trainer = pl.Trainer(gradient_clip_val=1.0)

9. accumulate_grad_batches로 큰 batch size 시뮬레이션
   trainer = pl.Trainer(accumulate_grad_batches=8)

10. fast_dev_run으로 빠른 디버깅
    trainer = pl.Trainer(fast_dev_run=True)
"""

#=============================================================================
# 자주 하는 실수
#=============================================================================

"""
❌ 자주 하는 실수:

1. training_step에서 optimizer.zero_grad() 호출
   → Lightning이 자동으로 처리

2. validation_step에서 model.eval() 호출
   → Lightning이 자동으로 처리

3. prepare_data()에서 self.x = y 할당
   → setup()에서 해야 함

4. Multi-GPU인데 sync_dist=True 안함
   → Metrics 값이 부정확해짐

5. training_step에서 Dict 반환
   → loss만 반환해야 함

6. Checkpoint 경로 잘못 지정
   → ckpt_path='best' 또는 정확한 경로

7. num_workers > 0인데 persistent_workers=False
   → 매 epoch마다 worker 재시작 (느림)

8. LightningModule에서 직접 device 관리
   → self.device 사용하거나 Lightning이 자동 처리
"""
