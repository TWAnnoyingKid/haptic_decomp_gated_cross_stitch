"""Utility Functions for PBR Decomposition Training"""

import os
import random
import math
import numpy as np
import torch
import torch.distributed as dist
from typing import Optional, Dict, Any, List
from pathlib import Path
import json
import yaml
from datetime import datetime

# Matplotlib for plotting (optional)
try:
    import matplotlib
    matplotlib.use('Agg')  # 使用非交互式後端
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def get_rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def is_main_process() -> bool:
    return get_rank() == 0


# 全局 logger 實例，用於 print_main 寫入 log
_global_logger = None

def set_global_logger(logger):
    """設置全局 logger，讓 print_main 可以寫入 log"""
    global _global_logger
    _global_logger = logger

def print_main(*args, **kwargs):
    """打印並寫入 log 文件（如果 logger 已設置）
    
    為了減少控制台輸出，只打印關鍵信息，詳細信息只寫入 log
    """
    if is_main_process():
        # 將所有參數轉換為字符串
        msg = ' '.join(str(arg) for arg in args)
        if kwargs:
            msg += ' ' + ' '.join(f'{k}={v}' for k, v in kwargs.items())
        
        # 總是寫入 log 文件（如果有 logger）
        if _global_logger is not None:
            _global_logger._write_log(msg)
        
        # 只打印關鍵信息到控制台（減少輸出）
        # 判斷是否為關鍵信息（包含關鍵字）
        is_key_info = any(keyword in msg.lower() for keyword in [
            'loading', 'loaded', 'starting', 'completed', 'saved', 'checkpoint',
            'error', 'warning', 'failed', 'success', 'step', 'epoch',
            'training', 'validation', 'enabled', 'disabled', 'creating',
            'resumed', 'crossstitch 已啟用', 'configuring', 'optimizer'
        ])
        
        # 排除詳細統計和配置信息
        is_detail = any(keyword in msg.lower() for keyword in [
            'statistics', 'distribution', '倍率', '還原前', '還原後', 'mean=', 'std=',
            'configuration', 'scheduler type', 'warmup steps', 'min lr',
            'betas:', 'epsilon:', 'weight decay', '類別分佈', '重複倍率',
            'vae scale factor', 'uploaded images', 'saved: prompt', 'loaded text encoder',
            'method 2 failed', 'failed to load from local'
        ])
        
        # 排除驗證過程中的詳細信息
        is_validation_detail = any(keyword in msg.lower() for keyword in [
            '[validation] loaded text encoder', '[validation] vae scale factor',
            '[validation] uploaded images', '[validation] saved: prompt'
        ])
        
        # 如果是關鍵信息且不是詳細信息，才打印到控制台
        # 排除分隔線（太長）
        if is_key_info and not is_detail and not is_validation_detail and not (msg.strip().startswith('=') and len(msg.strip()) > 20):
            print(*args, **kwargs)


def save_yaml(data: Dict, path: str):
    with open(path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)


def load_yaml(path: str) -> Dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rms = x.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    return x / rms


class AverageMeter:
    def __init__(self, name: str = ""):
        self.name = name
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0


class MetricTracker:
    def __init__(self, names: List[str]):
        self.meters = {name: AverageMeter(name) for name in names}
    
    def update(self, metrics: Dict[str, float], n: int = 1):
        for name, val in metrics.items():
            if name in self.meters:
                self.meters[name].update(val, n)
    
    def reset(self):
        for meter in self.meters.values():
            meter.reset()
    
    def get_averages(self) -> Dict[str, float]:
        return {name: meter.avg for name, meter in self.meters.items()}


class Logger:
    def __init__(
        self, 
        output_dir: str, 
        name: str = "train",
        use_wandb: bool = False,
        wandb_project: str = None,
        wandb_run_name: str = None,
        config: Dict = None,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.output_dir / f"{name}.log"
        self.json_file = self.output_dir / f"{name}_metrics.jsonl"
        self.val_json_file = self.output_dir / "val_log.jsonl"
        self.plot_file = self.output_dir / "train.jpg"
        self.val_plot_file = self.output_dir / "val.jpg"
        
        # log 檔案：append 模式（保留 resume 前的紀錄）
        if is_main_process():
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(f"\nTraining started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 80 + "\n")
            # 如果 val.jpg 不存在但 val_log.jsonl 存在，先產生 val.jpg
            if not self.val_plot_file.exists() and self.val_json_file.exists():
                self._plot_val_metrics()
        
        self.use_wandb = False
        self.wandb_run = None
        
        if use_wandb and is_main_process():
            try:
                import wandb
                if wandb_run_name is None:
                    wandb_run_name = f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                
                self.wandb_run = wandb.init(
                    project=wandb_project or "pbr_decomp",
                    name=wandb_run_name,
                    config=config,
                    dir=str(self.output_dir),
                    resume="allow",
                )
                self.use_wandb = True
            except Exception as e:
                print_main(f"[WandB] Failed to initialize: {e}")
    
    def _write_log(self, msg: str, append: bool = True):
        if is_main_process():
            mode = 'a' if append else 'w'
            with open(self.log_file, mode, encoding='utf-8') as f:
                f.write(msg + "\n")
    
    def info(self, msg: str):
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{timestamp}] {msg}"
        print_main(formatted)
        self._write_log(formatted)
    
    def _plot_metrics(self):
        """從 JSONL 文件讀取所有指標並繪製圖表"""
        if not HAS_MATPLOTLIB:
            return
        
        if not self.json_file.exists():
            return
        
        try:
            # 讀取所有記錄 — 每個 metric 各自追蹤 (steps, values)
            metrics_steps = {}   # key → [step, ...]
            metrics_data  = {}   # key → [value, ...]
            has_any = False

            with open(self.json_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        record = json.loads(line)
                        step = record.get('step', 0)
                        for key, value in record.items():
                            if key not in ['step', 'timestamp']:
                                if key not in metrics_data:
                                    metrics_steps[key] = []
                                    metrics_data[key] = []
                                metrics_steps[key].append(step)
                                metrics_data[key].append(value)
                                has_any = True

            if not has_any:
                return

            def _get(key):
                """回傳 (steps, values)，保證長度一致"""
                return metrics_steps.get(key, []), metrics_data.get(key, [])

            # 繪製圖表
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle('Training Metrics', fontsize=16, fontweight='bold')

            # Loss 圖表（左上）
            ax1 = axes[0, 0]
            s, v = _get('loss')
            if v: ax1.plot(s, v, 'b-', linewidth=1.5, label='Total Loss')
            s, v = _get('loss_albedo')
            if v: ax1.plot(s, v, 'r--', linewidth=1, alpha=0.7, label='Albedo')
            s, v = _get('loss_normal')
            if v: ax1.plot(s, v, 'g--', linewidth=1, alpha=0.7, label='Normal')
            s, v = _get('loss_scalar')
            if v: ax1.plot(s, v, 'm--', linewidth=1, alpha=0.7, label='Scalar')
            ax1.set_xlabel('Step')
            ax1.set_ylabel('Loss')
            ax1.set_title('Loss')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # Learning Rate 圖表（右上）
            ax2 = axes[0, 1]
            s, v = _get('lr')
            if v: ax2.plot(s, v, 'g-', linewidth=1.5)
            ax2.set_xlabel('Step')
            ax2.set_ylabel('Learning Rate')
            ax2.set_title('Learning Rate')
            ax2.set_yscale('log')
            ax2.grid(True, alpha=0.3)

            # Gradient Norm 圖表（左下）
            ax3 = axes[1, 0]
            s, v = _get('grad_norm')
            if v: ax3.plot(s, v, 'orange', linewidth=1.5)
            ax3.set_xlabel('Step')
            ax3.set_ylabel('Gradient Norm')
            ax3.set_title('Gradient Norm')
            ax3.grid(True, alpha=0.3)

            # 各 Loss 組件對比（右下）
            ax4 = axes[1, 1]
            s, v = _get('loss_albedo')
            if v: ax4.plot(s, v, 'r-', linewidth=1.5, label='Albedo', alpha=0.8)
            s, v = _get('loss_normal')
            if v: ax4.plot(s, v, 'g-', linewidth=1.5, label='Normal', alpha=0.8)
            s, v = _get('loss_scalar')
            if v: ax4.plot(s, v, 'm-', linewidth=1.5, label='Scalar', alpha=0.8)
            ax4.set_xlabel('Step')
            ax4.set_ylabel('Loss')
            ax4.set_title('Loss Components')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            fig.tight_layout()
            fig.savefig(self.plot_file, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
        except Exception as e:
            # 繪圖失敗不影響訓練，只記錄錯誤
            error_msg = f"[Plot] Failed to update train.jpg: {e}"
            self._write_log(error_msg)
    
    def _plot_val_metrics(self):
        """從 val_log.jsonl 讀取 validation 指標，畫完整的 val.jpg"""
        if not HAS_MATPLOTLIB or not self.val_json_file.exists():
            return
        try:
            records = {}
            with open(self.val_json_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    d = json.loads(line)
                    records[d['step']] = d
            if not records:
                return

            vals = [records[s] for s in sorted(records)]
            steps = [v['step'] for v in vals]

            # 4 行 × 3 列：albedo / normal / scalar / relight  ×  PSNR / SSIM / LPIPS
            fig, axes = plt.subplots(4, 3, figsize=(18, 16))
            fig.suptitle('Validation Metrics', fontsize=16, fontweight='bold')

            row_labels = [
                ('albedo',  'val/psnr/albedo',  'val/ssim/albedo',  'val/lpips/albedo'),
                ('normal',  'val/psnr/normal',  'val/ssim/normal',  'val/lpips/normal'),
                ('scalar',  'val/psnr/scalar',  'val/ssim/scalar',  'val/lpips/scalar'),
                ('relight', 'val/relight/psnr', 'val/relight/ssim', 'val/relight/lpips'),
            ]
            col_titles = ['PSNR ↑ (dB)', 'SSIM ↑', 'LPIPS ↓']
            col_colors = ['#e74c3c', '#3498db', '#2ecc71']
            col_fmts   = ['.1f', '.3f', '.3f']

            for ri, (label, k_psnr, k_ssim, k_lpips) in enumerate(row_labels):
                for ci, (key, fmt) in enumerate([
                    (k_psnr, col_fmts[0]),
                    (k_ssim, col_fmts[1]),
                    (k_lpips, col_fmts[2]),
                ]):
                    ax = axes[ri][ci]
                    y = [v.get(key, float('nan')) for v in vals]
                    y_valid = [(s, yy) for s, yy in zip(steps, y) if not (yy != yy)]  # filter nan
                    if y_valid:
                        xs, ys = zip(*y_valid)
                        ax.plot(xs, ys, 'o-', color=col_colors[ci], markersize=4, linewidth=1.5)
                        ax.annotate(f'{ys[-1]:{fmt}}', xy=(xs[-1], ys[-1]),
                                    fontsize=9, fontweight='bold')
                    ax.set_title(f'{label} — {col_titles[ci]}')
                    ax.set_xlabel('Step')
                    ax.grid(True, alpha=0.3)

            plt.tight_layout()
            fig.savefig(self.val_plot_file, dpi=150, bbox_inches='tight')
            plt.close(fig)
        except Exception as e:
            self._write_log(f"[Plot] Failed to update val.jpg: {e}")
    
    def log_metrics(
        self,
        step: int,
        metrics: Dict[str, float],
        wandb_media: Optional[Dict[str, Any]] = None,
    ):
        """Log scalars to JSONL / plots / W&B. Optional ``wandb_media``: values may be
        ``wandb.Image`` or a ``list[wandb.Image]`` (multi-image per step). Merged into the same
        ``wandb.log(..., step=step)`` as scalars. Media is never written to JSONL.
        """
        if is_main_process():
            record = {"step": step, "timestamp": datetime.now().isoformat(), **metrics}
            with open(self.json_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(record) + "\n")
            
            # val 指標額外寫入 val_log.jsonl
            has_val = any(k.startswith('val/') for k in metrics)
            if has_val:
                val_record = {"step": step, "timestamp": datetime.now().isoformat()}
                val_record.update({k: v for k, v in metrics.items() if k.startswith('val/')})
                with open(self.val_json_file, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(val_record) + "\n")
            
            # 更新圖表
            self._plot_metrics()
            if has_val:
                self._plot_val_metrics()
            
            if self.use_wandb and self.wandb_run is not None:
                try:
                    import wandb
                    payload = dict(metrics)
                    if wandb_media:
                        payload.update(wandb_media)
                    wandb.log(payload, step=step)
                except Exception as e:
                    # WANDB 上傳失敗時記錄到 log，但不中斷訓練
                    error_msg = f"[WandB] Failed to log metrics at step {step}: {e}"
                    self._write_log(error_msg)
                    # 只在第一次失敗時打印警告，避免刷屏
                    if not hasattr(self, '_wandb_failed'):
                        print_main(f"[WandB] Warning: Failed to upload metrics. Metrics are still saved locally to {self.json_file}")
                        self._wandb_failed = True
    
    def finish(self):
        if self.use_wandb and self.wandb_run is not None:
            try:
                import wandb
                wandb.finish()
            except:
                pass


def get_constant_schedule(optimizer):
    """Constant learning rate (no warmup)."""
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)


def get_constant_schedule_with_warmup(optimizer, num_warmup_steps):
    """Constant learning rate with linear warmup."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return 1.0
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    """Linear decay with warmup."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(0.0, float(num_training_steps - current_step) / 
                   float(max(1, num_training_steps - num_warmup_steps)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, 
                                     num_cycles=0.5, min_lr_ratio=0.0):
    """Cosine decay with warmup."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_cosine_with_hard_restarts_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, 
                                                        num_cycles=1, min_lr_ratio=0.0):
    """Cosine with hard restarts."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * ((float(num_cycles) * progress) % 1.0))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_polynomial_decay_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, 
                                               lr_end=0.0, power=1.0):
    """Polynomial decay with warmup."""
    lr_init = optimizer.defaults["lr"]
    if lr_end > lr_init:
        raise ValueError(f"lr_end ({lr_end}) must be <= lr_init ({lr_init})")
    
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        lr_range = lr_init - lr_end
        decay_steps = num_training_steps - num_warmup_steps
        pct_remaining = 1 - (current_step - num_warmup_steps) / decay_steps
        decay = lr_range * pct_remaining ** power + lr_end
        return decay / lr_init
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_inverse_sqrt_schedule(optimizer, num_warmup_steps, timescale=None):
    """Inverse square root decay with warmup."""
    if timescale is None:
        timescale = num_warmup_steps
    
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        shift = timescale - num_warmup_steps
        decay = 1.0 / math.sqrt((current_step + shift) / timescale)
        return decay
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def create_scheduler(
    optimizer, 
    scheduler_type: str, 
    num_warmup_steps: int, 
    num_training_steps: int,
    min_lr_ratio: float = 0.0,
    num_cycles: int = 1,
    power: float = 1.0,
    **kwargs
):
    """
    創建學習率調度器
    
    Args:
        optimizer: 優化器
        scheduler_type: 調度器類型
            - "constant": 恆定學習率
            - "constant_with_warmup": 恆定學習率 + warmup
            - "linear": 線性衰減 + warmup
            - "cosine": 餘弦衰減 + warmup
            - "cosine_with_restarts": 餘弦衰減 + 重啟 + warmup
            - "polynomial": 多項式衰減 + warmup
            - "inverse_sqrt": 反平方根衰減 + warmup
        num_warmup_steps: warmup 步數
        num_training_steps: 總訓練步數
        min_lr_ratio: 最小學習率比例 (用於 cosine)
        num_cycles: 週期數 (用於 cosine_with_restarts)
        power: 冪次 (用於 polynomial)
    """
    scheduler_type = scheduler_type.lower()
    
    if scheduler_type == "constant":
        return get_constant_schedule(optimizer)
    
    elif scheduler_type == "constant_with_warmup":
        return get_constant_schedule_with_warmup(optimizer, num_warmup_steps)
    
    elif scheduler_type == "linear":
        return get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    
    elif scheduler_type == "cosine":
        return get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps, num_training_steps,
            num_cycles=0.5, min_lr_ratio=min_lr_ratio
        )
    
    elif scheduler_type == "cosine_with_restarts":
        return get_cosine_with_hard_restarts_schedule_with_warmup(
            optimizer, num_warmup_steps, num_training_steps,
            num_cycles=num_cycles, min_lr_ratio=min_lr_ratio
        )
    
    elif scheduler_type == "polynomial":
        lr_end = optimizer.defaults["lr"] * min_lr_ratio
        return get_polynomial_decay_schedule_with_warmup(
            optimizer, num_warmup_steps, num_training_steps,
            lr_end=lr_end, power=power
        )
    
    elif scheduler_type == "inverse_sqrt":
        return get_inverse_sqrt_schedule(optimizer, num_warmup_steps)
    
    else:
        print_main(f"Unknown scheduler type: {scheduler_type}, using constant_with_warmup")
        return get_constant_schedule_with_warmup(optimizer, num_warmup_steps)


