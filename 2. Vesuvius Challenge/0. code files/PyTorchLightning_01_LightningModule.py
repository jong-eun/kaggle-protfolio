# PyTorch Lightning - LightningModule 완전 가이드

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pytorch_lightning as pl
from typing import Dict, Any

#=============================================================================
# 1. LightningModule 기본 구조
#=============================================================================

class MyModel(pl.LightningModule):
    """
    LightningModule = PyTorch nn.Module + Training Logic
    
    필수 구현 메서드:
    - __init__(): 모델 초기화
    - forward(): 순전파
    - training_step(): 1 batch 학습
    - configure_optimizers(): Optimizer 설정
    
    선택 구현 메서드:
    - validation_step(): 1 batch 검증
    - test_step(): 1 batch 테스트
    - predict_step(): 1 batch 예측
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, lr: float = 1e-3):
        super().__init__()
        
        # 🔥 하이퍼파라미터 자동 저장 (checkpoint에 포함됨)
        self.save_hyperparameters()
        
        # 모델 정의 (일반 PyTorch와 동일)
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # 학습 설정
        self.lr = lr
        self.criterion = nn.CrossEntropyLoss()
    
    #=========================================================================
    # 필수 메서드 1: forward()
    #=========================================================================
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        순전파 정의 (일반 PyTorch와 동일)
        
        Args:
            x: Input tensor
        
        Returns:
            Output tensor
        """
        return self.network(x)
    
    #=========================================================================
    # 필수 메서드 2: training_step()
    #=========================================================================
    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """
        1개 batch의 학습 로직
        
        Args:
            batch: DataLoader가 반환한 batch
            batch_idx: Batch index
        
        Returns:
            loss: 이 값으로 backward() 자동 실행됨
        
        실행 순서:
        1. forward pass
        2. loss 계산
        3. logging (선택)
        4. return loss
        5. 🔥 Lightning이 자동으로:
           - optimizer.zero_grad()
           - loss.backward()
           - optimizer.step()
        """
        # Batch unpacking
        x, y = batch
        
        # Forward pass
        logits = self(x)
        
        # Loss 계산
        loss = self.criterion(logits, y)
        
        # 🔥 Logging (TensorBoard, CSV 등에 자동 기록)
        self.log('train_loss', loss, 
                 on_step=True,      # 매 step마다 log
                 on_epoch=True,     # epoch 평균도 log
                 prog_bar=True,     # Progress bar에 표시
                 sync_dist=True)    # Multi-GPU 동기화
        
        # 추가 metric 계산 (선택)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log('train_acc', acc, on_step=True, on_epoch=True)
        
        # 🔥 이 loss로 backward 자동 실행
        return loss
    
    #=========================================================================
    # 선택 메서드 1: validation_step()
    #=========================================================================
    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """
        1개 batch의 검증 로직
        
        차이점:
        - Gradient 계산 안함 (자동으로 no_grad())
        - Optimizer step 없음
        - Model은 eval() mode (자동)
        """
        x, y = batch
        
        # Forward pass
        logits = self(x)
        
        # Loss 계산
        loss = self.criterion(logits, y)
        
        # Logging
        self.log('val_loss', loss, 
                 on_step=False,     # Step별 log 안함
                 on_epoch=True,     # Epoch 평균만 log
                 prog_bar=True)
        
        # Accuracy
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log('val_acc', acc, on_epoch=True)
        
        return loss
    
    #=========================================================================
    # 필수 메서드 3: configure_optimizers()
    #=========================================================================
    def configure_optimizers(self):
        """
        Optimizer와 Scheduler 정의
        
        Returns:
            1. optimizer만: optimizer
            2. optimizer + scheduler: dict
        """
        # Optimizer 정의
        optimizer = optim.Adam(self.parameters(), lr=self.lr)
        
        # 🔥 방법 1: Optimizer만 반환
        # return optimizer
        
        # 🔥 방법 2: Optimizer + Scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=100,
            eta_min=1e-6
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",    # 'epoch' or 'step'
                "frequency": 1,         # 매 epoch마다
                "monitor": "val_loss"   # 이 metric 기준 (ReduceLROnPlateau용)
            }
        }
    
    #=========================================================================
    # 선택 메서드 2: test_step()
    #=========================================================================
    def test_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """
        Test dataset 평가
        validation_step과 거의 동일
        """
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        
        self.log('test_loss', loss, on_epoch=True)
        
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log('test_acc', acc, on_epoch=True)
        
        return loss
    
    #=========================================================================
    # 선택 메서드 3: predict_step()
    #=========================================================================
    def predict_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """
        Inference용 (label 없음)
        
        Returns:
            예측 결과 (loss 계산 없음)
        """
        x = batch  # Label 없음
        logits = self(x)
        predictions = logits.argmax(dim=1)
        return predictions

#=============================================================================
# 2. 실제 사용 예제
#=============================================================================

"""
기본 사용법:
"""
# 모델 생성
model = MyModel(input_dim=784, hidden_dim=128, output_dim=10, lr=1e-3)

# Trainer 생성 (뒤에서 설명)
trainer = pl.Trainer(max_epochs=10, accelerator='gpu', devices=1)

# 학습 (자동으로 training_step, validation_step 실행)
trainer.fit(model, train_dataloader, val_dataloader)

# 테스트
trainer.test(model, test_dataloader)

# 예측
predictions = trainer.predict(model, predict_dataloader)

#=============================================================================
# 3. LightningModule의 유용한 속성/메서드
#=============================================================================

class AdvancedModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.save_hyperparameters()  # 🔥 모든 __init__ 인자 저장
        
        self.network = nn.Linear(10, 1)
    
    def training_step(self, batch, batch_idx):
        # 🔥 유용한 속성들
        
        # 현재 epoch 번호
        current_epoch = self.current_epoch  # 0, 1, 2, ...
        
        # 전체 step 수
        global_step = self.global_step
        
        # Trainer 접근
        trainer = self.trainer
        max_epochs = trainer.max_epochs
        
        # Device 접근
        device = self.device  # 'cuda:0' or 'cpu'
        
        # Logger 접근
        logger = self.logger
        
        # DataModule 접근 (뒤에서 설명)
        datamodule = self.trainer.datamodule
        
        # 조건부 실행
        if batch_idx == 0:
            print(f"Epoch {current_epoch}/{max_epochs}")
        
        x, y = batch
        loss = F.mse_loss(self(x), y)
        
        # 🔥 다양한 logging 옵션
        self.log('loss', loss,
                 on_step=True,          # Step별 log
                 on_epoch=True,         # Epoch 평균 log
                 prog_bar=True,         # Progress bar 표시
                 logger=True,           # Logger에 기록
                 sync_dist=True,        # Multi-GPU 동기화
                 rank_zero_only=False)  # 모든 rank에서 log
        
        return loss
    
    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=1e-3)
        return optimizer

#=============================================================================
# 4. Vesuvius Challenge 예제 (실제 코드)
#=============================================================================

class SurfaceSegmentation3D(pl.LightningModule):
    """
    Vesuvius Surface Detection 모델
    """
    def __init__(
        self,
        net: nn.Module,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['net'])  # net은 저장 안함 (크기 때문)
        
        self.net = net
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """순전파"""
        return self.net(x)
    
    def training_step(self, batch, batch_idx):
        """1 batch 학습"""
        # 🔥 DataModule의 메서드 사용
        datamodule = self.trainer.datamodule
        batch_processed = datamodule._resize_batch(batch, is_train=True)
        
        inputs, targets, _ = batch_processed
        
        # Forward
        logits = self(inputs)
        
        # Loss 계산 (별도 메서드)
        loss = self._compute_loss(logits, targets)
        
        # Metrics 계산 (별도 메서드)
        metrics = self._compute_metrics(logits, targets)
        
        # Logging
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train_dice', metrics['dice'], on_step=True, on_epoch=True, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        """1 batch 검증"""
        datamodule = self.trainer.datamodule
        batch_processed = datamodule._resize_batch(batch, is_train=False)
        
        inputs, targets, _ = batch_processed
        logits = self(inputs)
        
        loss = self._compute_loss(logits, targets)
        metrics = self._compute_metrics(logits, targets)
        
        self.log('val_loss', loss, on_epoch=True, prog_bar=True)
        self.log('val_dice', metrics['dice'], on_epoch=True, prog_bar=True)
        
        return loss
    
    def _compute_loss(self, logits, targets):
        """Loss 계산 (helper method)"""
        # Focal Loss + Dice Loss
        # ... (구현)
        return loss
    
    def _compute_metrics(self, logits, targets):
        """Metrics 계산 (helper method)"""
        # Dice, IoU
        # ... (구현)
        return {"dice": dice, "iou": iou}
    
    def configure_optimizers(self):
        """Optimizer + Scheduler"""
        optimizer = optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=5
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "monitor": "val_dice"  # 🔥 이 metric 기준
            }
        }

#=============================================================================
# 5. 실행 흐름
#=============================================================================

"""
trainer.fit(model, datamodule) 실행 시:

Epoch 0:
├─ Training:
│  ├─ model.train() (자동)
│  ├─ for batch in train_dataloader:
│  │  ├─ optimizer.zero_grad() (자동)
│  │  ├─ loss = model.training_step(batch, batch_idx)
│  │  ├─ loss.backward() (자동)
│  │  ├─ optimizer.step() (자동)
│  │  └─ logging (자동)
│  └─ Training epoch end
│
├─ Validation:
│  ├─ model.eval() (자동)
│  ├─ with torch.no_grad(): (자동)
│  │  └─ for batch in val_dataloader:
│  │     ├─ loss = model.validation_step(batch, batch_idx)
│  │     └─ logging (자동)
│  └─ Validation epoch end
│
└─ Epoch end:
   ├─ scheduler.step() (자동)
   ├─ Callbacks 실행 (자동)
   └─ Checkpointing (자동)

Epoch 1:
...
"""

#=============================================================================
# 6. LightningModule의 장점
#=============================================================================

"""
✅ 장점:

1. 코드 구조화
   - 모델 정의와 학습 로직 분리
   - 재사용 가능한 컴포넌트

2. Boilerplate 제거
   - Training loop 자동화
   - optimizer.zero_grad(), backward(), step() 자동
   - GPU/CPU 전환 자동

3. 편리한 기능
   - Automatic logging
   - Automatic checkpointing
   - Multi-GPU 자동 지원
   - Mixed precision 자동

4. 디버깅 쉬움
   - 각 메서드가 명확히 분리
   - 에러 발생 위치 파악 쉬움

5. 확장성
   - Callbacks로 기능 추가
   - Plugins로 커스터마이징
"""

#=============================================================================
# 7. 주의사항
#=============================================================================

"""
⚠️ 주의사항:

1. training_step에서 loss만 return
   ❌ return {'loss': loss, 'acc': acc}  # Dict 반환 금지
   ✅ return loss                         # Loss만 반환

2. validation_step에서 model.eval() 직접 호출 금지
   ❌ self.eval()  # Lightning이 자동 처리
   ✅ (아무것도 안함)

3. optimizer.zero_grad() 호출 금지
   ❌ optimizer.zero_grad()  # Lightning이 자동 처리
   ✅ (아무것도 안함)

4. self.log()의 sync_dist=True 필수 (Multi-GPU)
   ❌ self.log('loss', loss)
   ✅ self.log('loss', loss, sync_dist=True)

5. save_hyperparameters() 위치
   ✅ def __init__(self):
        super().__init__()
        self.save_hyperparameters()  # super().__init__() 바로 다음
"""
