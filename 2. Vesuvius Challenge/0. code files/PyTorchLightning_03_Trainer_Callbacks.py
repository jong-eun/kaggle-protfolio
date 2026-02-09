# PyTorch Lightning - Trainer & Callbacks 완전 가이드

import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint, 
    EarlyStopping, 
    LearningRateMonitor,
    Callback
)
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger
import torch

#=============================================================================
# 1. Trainer - 학습 실행 엔진
#=============================================================================

"""
Trainer = Training Loop + Validation + Logging + Checkpointing

역할:
- Training loop 자동화
- GPU/CPU 전환
- Multi-GPU 분산 학습
- Mixed precision training
- Gradient accumulation
- Logging
- Checkpointing
- Early stopping
"""

#-----------------------------------------------------------------------------
# 기본 사용법
#-----------------------------------------------------------------------------

# 🔥 최소 설정
trainer = pl.Trainer(
    max_epochs=10  # 필수: 최대 epoch 수
)

# Model과 DataModule
model = MyModel()
datamodule = MyDataModule()

# 학습 실행
trainer.fit(model, datamodule)

#-----------------------------------------------------------------------------
# 자주 사용하는 Trainer 파라미터
#-----------------------------------------------------------------------------

trainer = pl.Trainer(
    # ========== 기본 설정 ==========
    max_epochs=100,                    # 최대 epoch 수
    min_epochs=10,                     # 최소 epoch 수 (early stopping 전)
    max_steps=10000,                   # 최대 step 수 (epoch 대신)
    
    # ========== GPU 설정 ==========
    accelerator='gpu',                 # 'gpu', 'cpu', 'tpu'
    devices=1,                         # GPU 개수 (1, 2, 4, 'auto')
    strategy='auto',                   # 'auto', 'ddp', 'ddp_notebook'
    
    # ========== 정밀도 설정 ==========
    precision='16-mixed',              # '32', '16-mixed', 'bf16-mixed'
    
    # ========== Gradient 설정 ==========
    accumulate_grad_batches=8,         # Gradient accumulation
    gradient_clip_val=1.0,             # Gradient clipping
    gradient_clip_algorithm='norm',    # 'norm' or 'value'
    
    # ========== Validation 설정 ==========
    val_check_interval=1.0,            # Validation 빈도 (1.0 = epoch마다)
    check_val_every_n_epoch=1,         # N epoch마다 validation
    limit_val_batches=1.0,             # Validation batch 제한 (1.0 = 전체)
    
    # ========== Logging 설정 ==========
    log_every_n_steps=50,              # N step마다 log
    logger=True,                       # Logger 사용 여부
    
    # ========== Checkpointing 설정 ==========
    enable_checkpointing=True,         # Checkpoint 저장 여부
    default_root_dir='./logs',         # Checkpoint/Log 저장 경로
    
    # ========== Progress Bar 설정 ==========
    enable_progress_bar=True,          # Progress bar 표시
    
    # ========== 디버깅 설정 ==========
    fast_dev_run=False,                # True면 1 batch만 실행 (디버깅용)
    overfit_batches=0,                 # N batch로 overfitting 테스트
    limit_train_batches=1.0,           # Training batch 제한
    
    # ========== 기타 ==========
    deterministic=False,               # 재현성 (느림)
    benchmark=True,                    # CuDNN benchmark (빠름)
    sync_batchnorm=True,               # Multi-GPU시 BatchNorm 동기화
)

#-----------------------------------------------------------------------------
# Vesuvius Challenge 실제 설정
#-----------------------------------------------------------------------------

trainer = pl.Trainer(
    max_epochs=120,
    accelerator="gpu",
    devices=1,                         # 단일 GPU
    strategy="auto",                   # Multi-GPU면 'ddp_notebook'
    precision="16-mixed",              # Mixed precision (메모리 절약)
    
    log_every_n_steps=1,               # 매 step마다 log
    enable_progress_bar=True,
    
    accumulate_grad_batches=8,         # Effective batch size = 2 * 8 = 16
    gradient_clip_val=1.0,             # Gradient clipping
    
    sync_batchnorm=True,               # Multi-GPU시 필수
    
    # Callbacks (뒤에서 설명)
    callbacks=[...],
    
    # Logger
    logger=CSVLogger(save_dir='./logs')
)

#=============================================================================
# 2. Callbacks - 학습 제어 및 확장
#=============================================================================

"""
Callbacks = 학습 중 특정 시점에 실행되는 함수

종류:
1. ModelCheckpoint: Best model 저장
2. EarlyStopping: 학습 조기 종료
3. LearningRateMonitor: LR 변화 기록
4. Custom Callback: 사용자 정의
"""

#-----------------------------------------------------------------------------
# 2-1. ModelCheckpoint - Best Model 저장
#-----------------------------------------------------------------------------

from pytorch_lightning.callbacks import ModelCheckpoint

checkpoint_callback = ModelCheckpoint(
    # ========== 저장 경로 ==========
    dirpath='./checkpoints',           # 저장 디렉토리
    filename='model-{epoch:02d}-{val_dice:.4f}',  # 파일명 형식
    
    # ========== 저장 기준 ==========
    monitor='val_dice',                # 모니터링할 metric
    mode='max',                        # 'max' or 'min'
    save_top_k=3,                      # 상위 K개 저장
    
    # ========== 저장 시점 ==========
    save_last=True,                    # 마지막 epoch도 저장
    save_on_train_epoch_end=False,    # Training epoch 끝에 저장 (False 권장)
    
    # ========== 기타 ==========
    verbose=True,                      # 저장 메시지 출력
    auto_insert_metric_name=False      # Metric 이름 자동 추가
)

"""
동작 예시:

Epoch 0: val_dice=0.45 → model-epoch=00-val_dice=0.4500.ckpt 저장
Epoch 1: val_dice=0.47 → model-epoch=01-val_dice=0.4700.ckpt 저장
Epoch 2: val_dice=0.46 → 저장 안함 (상위 3개 아님)
Epoch 3: val_dice=0.50 → model-epoch=03-val_dice=0.5000.ckpt 저장
...

최종:
./checkpoints/
├── model-epoch=01-val_dice=0.4700.ckpt  (3번째)
├── model-epoch=03-val_dice=0.5000.ckpt  (1번째, best)
├── model-epoch=07-val_dice=0.4900.ckpt  (2번째)
└── last.ckpt                             (마지막 epoch)
"""

#-----------------------------------------------------------------------------
# 2-2. EarlyStopping - 조기 종료
#-----------------------------------------------------------------------------

from pytorch_lightning.callbacks import EarlyStopping

early_stop_callback = EarlyStopping(
    # ========== 모니터링 ==========
    monitor='val_dice',                # 모니터링할 metric
    mode='max',                        # 'max' or 'min'
    
    # ========== 종료 조건 ==========
    patience=15,                       # N epoch 동안 개선 없으면 종료
    min_delta=0.001,                   # 최소 개선량
    
    # ========== 기타 ==========
    verbose=True,                      # 종료 메시지 출력
    strict=False,                      # Metric 없어도 에러 안남
    check_on_train_epoch_end=False     # Validation epoch end에 체크
)

"""
동작 예시:

Epoch 0: val_dice=0.45 (best=0.45, patience=0/15)
Epoch 1: val_dice=0.47 (best=0.47, patience=0/15) ← 개선됨
Epoch 2: val_dice=0.46 (best=0.47, patience=1/15)
Epoch 3: val_dice=0.48 (best=0.48, patience=0/15) ← 개선됨
...
Epoch 18: val_dice=0.47 (best=0.50, patience=15/15) ← 종료!

→ "Early stopping triggered. Best val_dice=0.50"
"""

#-----------------------------------------------------------------------------
# 2-3. LearningRateMonitor - LR 변화 기록
#-----------------------------------------------------------------------------

from pytorch_lightning.callbacks import LearningRateMonitor

lr_monitor = LearningRateMonitor(
    logging_interval='epoch',          # 'step' or 'epoch'
    log_momentum=False                 # Momentum도 기록할지
)

"""
동작:
- Optimizer의 LR을 자동으로 logging
- TensorBoard에서 LR 변화 확인 가능

Logger에 기록:
lr-AdamW: 0.001 (epoch 0)
lr-AdamW: 0.0008 (epoch 1)
lr-AdamW: 0.0006 (epoch 2)
...
"""

#-----------------------------------------------------------------------------
# 2-4. Custom Callback - 사용자 정의
#-----------------------------------------------------------------------------

from pytorch_lightning.callbacks import Callback

class MyCustomCallback(Callback):
    """
    사용자 정의 Callback
    
    사용 가능한 hooks (일부):
    - on_train_start
    - on_train_epoch_start
    - on_train_batch_start
    - on_train_batch_end
    - on_train_epoch_end
    - on_validation_start
    - on_validation_epoch_start
    - on_validation_batch_start
    - on_validation_batch_end
    - on_validation_epoch_end
    - on_train_end
    """
    
    def on_train_start(self, trainer, pl_module):
        """학습 시작 시"""
        print("🔥 Training started!")
    
    def on_train_epoch_start(self, trainer, pl_module):
        """각 epoch 시작 시"""
        print(f"Epoch {trainer.current_epoch} started")
    
    def on_train_epoch_end(self, trainer, pl_module):
        """각 epoch 종료 시"""
        print(f"Epoch {trainer.current_epoch} finished")
        
        # 현재 metrics 확인
        metrics = trainer.callback_metrics
        if 'val_dice' in metrics:
            val_dice = metrics['val_dice'].item()
            print(f"  Val Dice: {val_dice:.4f}")
    
    def on_validation_epoch_end(self, trainer, pl_module):
        """Validation epoch 종료 시"""
        # 현재 LR 확인
        current_lr = trainer.optimizers[0].param_groups[0]['lr']
        print(f"  Current LR: {current_lr:.2e}")
    
    def on_train_end(self, trainer, pl_module):
        """학습 종료 시"""
        print("✅ Training finished!")

# 사용
custom_callback = MyCustomCallback()

trainer = pl.Trainer(
    callbacks=[custom_callback]
)

#-----------------------------------------------------------------------------
# Vesuvius Challenge 실제 Callback 설정
#-----------------------------------------------------------------------------

# 1. Checkpoint
checkpoint_callback = ModelCheckpoint(
    dirpath='./checkpoints',
    filename='SegResNet-{epoch:02d}-{val_dice:.4f}',
    monitor='val_dice',
    mode='max',
    save_top_k=3,
    verbose=True,
    save_on_train_epoch_end=False
)

# 2. Early Stopping
early_stop_callback = EarlyStopping(
    monitor='val_dice',
    patience=15,
    mode='max',
    verbose=True,
    check_on_train_epoch_end=False,
    strict=False
)

# 3. LR Monitor
lr_monitor = LearningRateMonitor(logging_interval='epoch')

# 4. Custom Callback
class DebugCallback(Callback):
    def on_validation_epoch_end(self, trainer, pl_module):
        """Validation epoch 끝날 때 정보 출력"""
        current_lr = trainer.optimizers[0].param_groups[0]['lr']
        print(f"\nEpoch {trainer.current_epoch} finished:")
        print(f"  Learning Rate: {current_lr:.2e}")
        
        metrics = trainer.callback_metrics
        if 'val_dice' in metrics:
            print(f"  Val Dice: {metrics['val_dice']:.4f}")
        if 'val_loss' in metrics:
            print(f"  Val Loss: {metrics['val_loss']:.4f}")

debug_callback = DebugCallback()

# Trainer에 모든 callback 전달
trainer = pl.Trainer(
    max_epochs=120,
    callbacks=[
        checkpoint_callback,
        early_stop_callback,
        lr_monitor,
        debug_callback
    ]
)

#=============================================================================
# 3. Logger - 학습 기록
#=============================================================================

"""
Logger = Training metrics을 기록하고 시각화

종류:
1. TensorBoardLogger: TensorBoard
2. CSVLogger: CSV 파일
3. WandbLogger: Weights & Biases
4. MLFlowLogger: MLFlow
"""

#-----------------------------------------------------------------------------
# 3-1. TensorBoardLogger
#-----------------------------------------------------------------------------

from pytorch_lightning.loggers import TensorBoardLogger

tb_logger = TensorBoardLogger(
    save_dir='./logs',                 # 저장 경로
    name='my_experiment',              # 실험 이름
    version='v1',                      # 버전
    log_graph=True,                    # Computation graph 기록
    default_hp_metric=True             # Hyperparameter metric
)

trainer = pl.Trainer(logger=tb_logger)

# TensorBoard 실행
# $ tensorboard --logdir=./logs

#-----------------------------------------------------------------------------
# 3-2. CSVLogger (간단, 추천!)
#-----------------------------------------------------------------------------

from pytorch_lightning.loggers import CSVLogger

csv_logger = CSVLogger(
    save_dir='./logs',                 # 저장 경로
    name='my_experiment'               # 실험 이름
)

trainer = pl.Trainer(logger=csv_logger)

"""
생성 파일:
./logs/my_experiment/version_0/
├── metrics.csv                        # Metrics 기록
├── hparams.yaml                       # Hyperparameters
└── events.out.tfevents...            # TensorBoard용

metrics.csv:
epoch,step,train_loss,val_loss,val_dice
0,20,0.65,0.62,0.47
1,40,0.60,0.59,0.48
2,60,0.55,0.56,0.50
...
"""

# CSV 파일 읽기
import pandas as pd
logs = pd.read_csv('./logs/my_experiment/version_0/metrics.csv')
print(logs.head())

#=============================================================================
# 4. 전체 실행 흐름
#=============================================================================

"""
Trainer.fit() 실행 순서:

1. Initialization
   ├─ logger.log_hyperparameters()
   └─ on_train_start() callbacks

2. For each epoch:
   ├─ on_train_epoch_start()
   │
   ├─ Training:
   │  ├─ model.train()
   │  ├─ on_train_batch_start()
   │  ├─ training_step()
   │  ├─ optimizer.zero_grad()
   │  ├─ loss.backward()
   │  ├─ optimizer.step()
   │  ├─ on_train_batch_end()
   │  └─ logger.log_metrics()
   │
   ├─ on_train_epoch_end()
   │
   ├─ Validation:
   │  ├─ model.eval()
   │  ├─ on_validation_epoch_start()
   │  ├─ on_validation_batch_start()
   │  ├─ validation_step()
   │  ├─ on_validation_batch_end()
   │  ├─ on_validation_epoch_end()
   │  └─ logger.log_metrics()
   │
   ├─ Callbacks:
   │  ├─ ModelCheckpoint.on_validation_end()
   │  ├─ EarlyStopping.on_validation_end()
   │  └─ LearningRateMonitor.on_epoch_end()
   │
   └─ scheduler.step()

3. Finalization
   ├─ on_train_end()
   └─ Save final checkpoint
"""

#=============================================================================
# 5. Checkpoint 로딩
#=============================================================================

"""
저장된 checkpoint 불러오기
"""

# 방법 1: Trainer.fit() 재개
model = MyModel()
trainer = pl.Trainer()
trainer.fit(model, datamodule, ckpt_path='./checkpoints/best.ckpt')

# 방법 2: Model만 로드
model = MyModel.load_from_checkpoint(
    './checkpoints/best.ckpt',
    # 필요시 새로운 파라미터 전달
    learning_rate=1e-5
)

# 방법 3: State dict만 로드 (일반 PyTorch)
checkpoint = torch.load('./checkpoints/best.ckpt')
model.load_state_dict(checkpoint['state_dict'])

#=============================================================================
# 6. 완전한 예제
#=============================================================================

# Model
model = MyModel(input_dim=784, hidden_dim=128, output_dim=10)

# DataModule
datamodule = MyDataModule(batch_size=32)

# Callbacks
checkpoint_callback = ModelCheckpoint(
    dirpath='./checkpoints',
    filename='best-{epoch:02d}-{val_acc:.4f}',
    monitor='val_acc',
    mode='max',
    save_top_k=1
)

early_stop_callback = EarlyStopping(
    monitor='val_acc',
    patience=10,
    mode='max'
)

lr_monitor = LearningRateMonitor(logging_interval='epoch')

# Logger
csv_logger = CSVLogger(save_dir='./logs', name='my_model')

# Trainer
trainer = pl.Trainer(
    max_epochs=100,
    accelerator='gpu',
    devices=1,
    precision='16-mixed',
    callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
    logger=csv_logger,
    log_every_n_steps=10,
    gradient_clip_val=1.0
)

# 🔥 학습 실행
trainer.fit(model, datamodule)

# 🔥 테스트
trainer.test(model, datamodule, ckpt_path='best')

# 🔥 예측
predictions = trainer.predict(model, datamodule)

#=============================================================================
# 7. 주요 장점 요약
#=============================================================================

"""
✅ PyTorch Lightning의 장점:

1. 코드 간결화
   - Training loop 자동화
   - Boilerplate 코드 제거
   - 100줄 → 10줄

2. 재현성
   - save_hyperparameters() 자동 저장
   - Checkpoint에 모든 정보 포함
   - deterministic=True 옵션

3. 확장성
   - Callbacks로 기능 추가
   - Custom callback 쉬움
   - Plugin 시스템

4. Multi-GPU 자동
   - devices=2면 자동으로 DDP
   - sync_batchnorm 자동
   - gradient 자동 동기화

5. 디버깅 편리
   - fast_dev_run=True로 빠른 테스트
   - overfit_batches로 overfitting 체크
   - 명확한 에러 메시지

6. 프로덕션 준비
   - 검증된 best practices
   - 안정적인 학습
   - 상용 서비스에 사용 가능
"""
