#!/usr/bin/env python3
"""
crash_tutorial.py — 汽车碰撞ML代理模型：最小化独立复现算例
=============================================================

本脚本是 physicsnemo/examples/structural_mechanics/crash/ 的精简提炼版，
无需真实LS-DYNA数据，使用合成数据即可在单张GPU上完整运行训练-验证流程。

物理场景：矩形杆受到x方向端部冲击（类似保险杠梁碰撞）
模型方案：Transolver one-shot（单次前向传播预测全时序轨迹）

整体结构：
  第1节  合成碰撞数据生成
  第2节  数据集类 & 位置归一化
  第3节  模型封装（Transolver one-shot）
  第4节  训练 & 验证循环
  第5节  主程序入口

依赖安装：
    pip install nvidia-physicsnemo torch numpy matplotlib

用法：
    python crash_tutorial.py
    python crash_tutorial.py --epochs 300 --device cuda --n_train 40
"""

import argparse
import os
import time
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# PhysicsNeMo 中的 Transolver 模型
# 对应原项目 rollout.py 中的 TransolverOneShot
from physicsnemo.models.transolver import Transolver

EPS = 1e-8   # 数值稳定性，防止除以0


# =============================================================================
# 第1节：合成碰撞数据生成
#
# 对应原项目中：
#   - PhysicsNeMo-Curator 对 LS-DYNA d3plot 的预处理
#   - vtp_reader.py 或 zarr_reader.py 的读取结果
# =============================================================================

def generate_bar_mesh(nx: int = 20, ny: int = 5, nz: int = 2) -> np.ndarray:
    """
    生成矩形杆均匀网格节点坐标（t=0时刻参考构型）。

    杆尺寸：长1.0 m × 宽0.2 m × 高0.08 m
    节点总数：N = nx × ny × nz

    Parameters
    ----------
    nx, ny, nz : 各方向节点数

    Returns
    -------
    coords : [N, 3] float32，初始节点坐标
    """
    x = np.linspace(0.0, 1.0,  nx)   # 长度方向（冲击方向）
    y = np.linspace(0.0, 0.2,  ny)   # 宽度方向
    z = np.linspace(0.0, 0.08, nz)   # 高度方向
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    coords = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
    return coords.astype(np.float32)


def generate_crash_trajectory(
    coords0: np.ndarray,
    num_steps: int,
    impact_velocity: float,
    dt: float = 0.005,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    生成一条合成碰撞位移时序。

    物理场景：
      - x=0 端固定（夹持边界）
      - x=1 端受冲击，速度 impact_velocity (m/s)
      - 压缩波从撞击端向固定端传播
      - 叠加一阶横向弯曲模态

    Parameters
    ----------
    coords0        : [N, 3] 初始节点坐标
    num_steps      : 时间步总数 T（含 t=0）
    impact_velocity: 冲击速度 (m/s)，决定变形幅度
    dt             : 时间步长 (s)
    rng            : 随机数生成器（用于加入小量噪声）

    Returns
    -------
    traj : [T, N, 3] 各时刻节点绝对坐标（物理单位，未归一化）
    """
    if rng is None:
        rng = np.random.default_rng(42)

    N = coords0.shape[0]
    x0 = coords0[:, 0]   # 初始x坐标 ∈ [0, 1]
    y0 = coords0[:, 1]   # 初始y坐标
    z0 = coords0[:, 2]   # 初始z坐标

    L   = 1.0    # 杆长 (m)
    tau = 0.025  # 压缩波传播时间常数 (s)

    traj = np.zeros((num_steps, N, 3), dtype=np.float32)
    traj[0] = coords0   # t=0 为参考构型

    for t_idx in range(1, num_steps):
        t = t_idx * dt

        # 波前传播因子：从撞击端(x=L)出发
        wave_front = 1.0 - np.exp(-(t / tau) * (x0 / L + 0.05))

        # x方向压缩位移：撞击端最大，固定端归零
        crush_scale = 0.25  # 最大压缩量占杆长比例
        ux = -impact_velocity * t * crush_scale * (x0 / L) * wave_front

        # y方向横向弯曲（一阶正弦模态）
        bending_scale = 0.08
        uy = bending_scale * impact_velocity * np.sin(np.pi * x0 / L) * t * (y0 - 0.1)

        # z方向横向扰动
        uz = 0.03 * impact_velocity * np.sin(np.pi * x0 / L) * t * (z0 - 0.04)

        traj[t_idx, :, 0] = x0 + ux
        traj[t_idx, :, 1] = y0 + uy
        traj[t_idx, :, 2] = z0 + uz

    # 小量随机噪声（模拟仿真误差或材料不均匀性）
    traj[1:] += rng.normal(0.0, 5e-5, traj[1:].shape).astype(np.float32)
    return traj


def create_synthetic_dataset(
    n_train: int   = 30,
    n_val: int     = 10,
    nx: int        = 20,
    ny: int        = 5,
    nz: int        = 2,
    num_steps: int = 11,
    v_min: float   = 0.5,
    v_max: float   = 2.5,
    dt: float      = 0.005,
    seed: int      = 0,
) -> dict:
    """
    生成合成碰撞数据集（训练集 + 验证集）。

    每个样本对应一次独立仿真，冲击速度从 [v_min, v_max] 均匀采样。
    这模拟了真实项目中用不同工况参数跑出的 LS-DYNA 仿真集合。

    Returns
    -------
    dict 包含：
      'coords0'         : [N, 3] 公共参考坐标（所有样本相同网格）
      'train_trajs'     : list of [T, N, 3]，训练样本
      'val_trajs'       : list of [T, N, 3]，验证样本
      'train_velocities': [n_train] 各训练样本的冲击速度
      'val_velocities'  : [n_val]   各验证样本的冲击速度
    """
    rng = np.random.default_rng(seed)
    coords0 = generate_bar_mesh(nx, ny, nz)
    N = coords0.shape[0]
    print(f"网格信息: {nx}×{ny}×{nz} = {N} 节点，{num_steps} 时间步")

    total = n_train + n_val
    velocities = np.linspace(v_min, v_max, total)
    rng.shuffle(velocities)

    all_trajs = [
        generate_crash_trajectory(coords0, num_steps, v, dt, rng)
        for v in velocities
    ]
    print(f"数据集生成完毕: {n_train} 训练样本 + {n_val} 验证样本")
    return {
        "coords0"          : coords0,
        "train_trajs"      : all_trajs[:n_train],
        "val_trajs"        : all_trajs[n_train:],
        "train_velocities" : velocities[:n_train],
        "val_velocities"   : velocities[n_train:],
    }


# =============================================================================
# 第2节：数据集类 & 位置归一化
#
# 对应原项目中：
#   - datapipe.py 的 CrashPointCloudDataset
#   - CrashBaseDataset._compute_autoreg_node_stats() 中的归一化统计
#   - SimSample 中的 node_features / node_target 字段
# =============================================================================

def compute_pos_stats(trajs: list) -> dict:
    """
    从训练集轨迹中计算位置归一化统计量（mean & std）。

    对应原项目：CrashBaseDataset._compute_autoreg_node_stats()
    统计量保存到 stats/node_stats.json 后，验证集复用。

    Parameters
    ----------
    trajs : list of [T, N, 3] ndarray

    Returns
    -------
    stats : dict with keys 'pos_mean' [3], 'pos_std' [3]（numpy array）
    """
    all_pos = np.concatenate([t.reshape(-1, 3) for t in trajs], axis=0)
    pos_mean = all_pos.mean(axis=0)                              # [3]
    pos_std  = all_pos.std(axis=0).clip(min=EPS)                 # [3]
    return {"pos_mean": pos_mean, "pos_std": pos_std}


class CrashDataset(Dataset):
    """
    碰撞轨迹数据集（点云版，对应原项目 CrashPointCloudDataset）。

    每个样本返回：
      x : [N, 3] 归一化后的 t=0 坐标（模型输入）
      y : [N, T-1, 3] 归一化后的 t=1..T-1 绝对位置（监督目标）

    one-shot 方案：一个样本 = 一次完整仿真的全时序轨迹。

    Parameters
    ----------
    trajs     : list of [T, N, 3] 原始（未归一化）轨迹
    pos_stats : dict with 'pos_mean', 'pos_std'（由训练集计算）
    device    : 预先移入的计算设备
    """

    def __init__(self, trajs: list, pos_stats: dict, device: torch.device):
        self.device = device
        pos_mean = torch.tensor(pos_stats["pos_mean"], dtype=torch.float32)
        pos_std  = torch.tensor(pos_stats["pos_std"],  dtype=torch.float32)

        self.samples = []
        for traj_np in trajs:
            traj = torch.tensor(traj_np, dtype=torch.float32)   # [T, N, 3]
            # 归一化：(pos - mean) / std
            traj_norm = (traj - pos_mean.view(1, 1, 3)) / pos_std.view(1, 1, 3)
            x = traj_norm[0]        # [N, 3]  t=0 参考坐标
            y = traj_norm[1:].permute(1, 0, 2)  # [N, T-1, 3]  rollout目标
            self.samples.append((x.to(device), y.to(device)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]   # (x [N,3], y [N,T-1,3])


# =============================================================================
# 第3节：模型封装
#
# 对应原项目中：
#   - rollout.py 的 TransolverOneShot
#   - physicsnemo.models.transolver.Transolver
# =============================================================================

class CrashTransolverOneShot(nn.Module):
    """
    基于 Transolver 的 one-shot 碰撞预测模型。

    对应原项目 rollout.TransolverOneShot，但去掉了 SimSample/Hydra 依赖，
    直接接收 (coords, target) 张量。

    前向传播逻辑（与原项目完全相同）：
      1. 输入：归一化的 t=0 坐标 x [N, 3]
      2. Transolver 输出：位移场 delta [N, out_dim]，out_dim = rollout_steps × 3
      3. reshape 成 [N, T-1, 3]
      4. 加上 t=0 坐标（残差连接）→ 预测的归一化绝对位置 [N, T-1, 3]

    Parameters
    ----------
    rollout_steps : 预测的时间步数（= T - 1）
    slice_num     : Transolver 的物理状态槽数（减小可省显存）
    n_layers      : Transformer 层数
    n_hidden      : 隐层维度
    """

    def __init__(
        self,
        rollout_steps: int,
        slice_num:     int = 32,
        n_layers:      int = 4,
        n_hidden:      int = 128,
    ):
        super().__init__()
        self.rollout_steps = rollout_steps
        out_dim = rollout_steps * 3   # 预测所有时间步的x,y,z位移

        # Transolver 核心模型
        # functional_dim = embedding_dim = 3（输入/嵌入均为坐标）
        self.transolver = Transolver(
            functional_dim  = 3,        # 输入特征维度（此处仅用坐标）
            embedding_dim   = 3,        # 位置嵌入维度
            out_dim         = out_dim,  # 输出维度 = rollout_steps × 3
            n_layers        = n_layers,
            n_hidden        = n_hidden,
            slice_num       = slice_num,
            unified_pos     = False,    # 非结构化网格不用统一位置
            use_te          = False,    # 不依赖 TransformerEngine
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : [N, 3] 归一化的 t=0 坐标

        Returns
        -------
        pred : [N, T-1, 3] 预测的归一化绝对位置（各时刻）
        """
        N = x.shape[0]
        # Transolver 期望 batch 维度：[1, N, C]
        fx        = x.unsqueeze(0)   # [1, N, 3]  功能输入
        embedding = x.unsqueeze(0)   # [1, N, 3]  位置嵌入（同输入坐标）

        # 前向传播 → [1, N, rollout_steps×3]
        raw = self.transolver(fx=fx, embedding=embedding).squeeze(0)  # [N, T*3]

        # reshape → [N, T-1, 3]
        delta = raw[:, : self.rollout_steps * 3].view(N, self.rollout_steps, 3)

        # 残差连接：预测位移 + t=0坐标 = 预测绝对位置
        pred = delta + x.unsqueeze(1)   # [N, T-1, 3]
        return pred


# =============================================================================
# 第4节：训练 & 验证循环
#
# 对应原项目中：
#   - train.py 的 Trainer.train() / Trainer.validate()
#   - 去掉了分布式训练(DDP)、Hydra配置、TensorBoard等依赖
#   - 保留了 AMP 混合精度（节省4090显存）
# =============================================================================

def train_one_epoch(
    model:     CrashTransolverOneShot,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler:    torch.cuda.amp.GradScaler,
    device:    torch.device,
    use_amp:   bool = True,
) -> float:
    """
    单个 epoch 的训练循环。

    损失函数：MSE（归一化位置空间）
    对应原项目：Trainer.train() 中的 loss = F.mse_loss(pred, target)
    """
    model.train()
    total_loss = 0.0
    for x, y in loader:                      # x:[N,3], y:[N,T-1,3]
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=use_amp):
            pred = model(x)                  # [N, T-1, 3]
            loss = nn.functional.mse_loss(pred, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def validate(
    model:   CrashTransolverOneShot,
    loader:  DataLoader,
    device:  torch.device,
    use_amp: bool = True,
) -> tuple[float, float]:
    """
    验证集评估。

    返回：
      mse      : MSE（归一化空间），与训练损失可比
      rel_l2   : 相对L2误差（%），与原项目 compute_l2_error.py 等价

    对应原项目：Trainer.validate() & post_processing/compute_l2_error.py
    """
    model.eval()
    total_mse = 0.0
    total_rel_l2 = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.cuda.amp.autocast(enabled=use_amp):
            pred = model(x)                  # [N, T-1, 3]
        total_mse += nn.functional.mse_loss(pred, y).item()
        # 相对L2误差：‖pred - y‖₂ / ‖y‖₂
        rel = (pred - y).norm() / (y.norm() + EPS)
        total_rel_l2 += rel.item()
    n = len(loader)
    return total_mse / n, total_rel_l2 / n * 100.0


# =============================================================================
# 第5节：主程序
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="碰撞ML代理模型最小算例")
    # 数据参数
    p.add_argument("--n_train",    type=int,   default=30,    help="训练样本数")
    p.add_argument("--n_val",      type=int,   default=10,    help="验证样本数")
    p.add_argument("--nx",         type=int,   default=20,    help="x方向节点数")
    p.add_argument("--ny",         type=int,   default=5,     help="y方向节点数")
    p.add_argument("--nz",         type=int,   default=2,     help="z方向节点数")
    p.add_argument("--num_steps",  type=int,   default=11,    help="时间步数 T（含t=0）")
    p.add_argument("--v_min",      type=float, default=0.5,   help="最小冲击速度 (m/s)")
    p.add_argument("--v_max",      type=float, default=2.5,   help="最大冲击速度 (m/s)")
    p.add_argument("--dt",         type=float, default=0.005, help="时间步长 (s)")
    # 模型参数（对应原项目 conf/model/transolver_one_shot.yaml）
    p.add_argument("--slice_num",  type=int,   default=32,    help="Transolver物理槽数")
    p.add_argument("--n_layers",   type=int,   default=4,     help="Transformer层数")
    p.add_argument("--n_hidden",   type=int,   default=128,   help="隐层维度")
    # 训练参数（对应原项目 conf/training/default.yaml）
    p.add_argument("--epochs",     type=int,   default=200,   help="训练轮数")
    p.add_argument("--lr",         type=float, default=1e-3,  help="初始学习率")
    p.add_argument("--val_freq",   type=int,   default=10,    help="验证频率（每N个epoch）")
    p.add_argument("--use_amp",    action="store_true", default=True, help="使用AMP混合精度")
    p.add_argument("--no_amp",     action="store_true", help="禁用AMP")
    # 运行参数
    p.add_argument("--device",     type=str,   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed",       type=int,   default=42,    help="随机种子")
    p.add_argument("--output_dir", type=str,   default="tutorial_outputs", help="输出目录")
    return p.parse_args()


def main():
    args = parse_args()
    use_amp = args.use_amp and not args.no_amp

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("  碰撞ML代理模型 — 最小化复现算例")
    print("=" * 60)
    print(f"  设备: {device}  |  AMP: {use_amp}  |  Epochs: {args.epochs}")

    # ── 1. 生成合成数据 ──────────────────────────────────────────────────────
    print("\n[1/4] 生成合成碰撞数据集...")
    data = create_synthetic_dataset(
        n_train   = args.n_train,
        n_val     = args.n_val,
        nx        = args.nx,
        ny        = args.ny,
        nz        = args.nz,
        num_steps = args.num_steps,
        v_min     = args.v_min,
        v_max     = args.v_max,
        dt        = args.dt,
        seed      = args.seed,
    )

    # ── 2. 归一化 & 构建数据集 ───────────────────────────────────────────────
    print("\n[2/4] 计算归一化统计量 & 构建数据集...")
    # 仅用训练集计算统计量（对应原项目 split='train' 时计算stats并缓存到 stats/）
    pos_stats = compute_pos_stats(data["train_trajs"])
    print(f"  位置均值: {pos_stats['pos_mean'].round(4)}")
    print(f"  位置标准差: {pos_stats['pos_std'].round(4)}")

    train_dataset = CrashDataset(data["train_trajs"], pos_stats, device)
    val_dataset   = CrashDataset(data["val_trajs"],   pos_stats, device)

    # batch_size=1：每个样本节点数可能不同（原项目硬编码 batch_size=1）
    # 本教程节点数固定，但保持与原项目一致
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=1, shuffle=False)

    # ── 3. 构建模型 ──────────────────────────────────────────────────────────
    print("\n[3/4] 构建 Transolver one-shot 模型...")
    rollout_steps = args.num_steps - 1
    model = CrashTransolverOneShot(
        rollout_steps = rollout_steps,
        slice_num     = args.slice_num,
        n_layers      = args.n_layers,
        n_hidden      = args.n_hidden,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  可训练参数量: {n_params:,}")
    print(f"  预测时间步数: {rollout_steps}  |  输出维度: {rollout_steps * 3}")
    print(f"  模型规格: slice_num={args.slice_num}, n_layers={args.n_layers}, "
          f"n_hidden={args.n_hidden}")

    # 优化器：Adam + 余弦退火（原项目也支持 Muon，需 PyTorch>=2.9）
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 1e-3
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # ── 4. 训练循环 ──────────────────────────────────────────────────────────
    print("\n[4/4] 开始训练...")
    print(f"  {'Epoch':>6}  {'Train MSE':>12}  {'Val MSE':>12}  "
          f"{'Rel L2 (%)':>12}  {'Time/epoch':>12}")
    print("  " + "-" * 62)

    train_losses, val_losses, val_rel_l2s, val_epochs = [], [], [], []
    t0_total = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device, use_amp)
        scheduler.step()
        train_losses.append(train_loss)

        if epoch % args.val_freq == 0 or epoch == 1:
            val_mse, rel_l2 = validate(model, val_loader, device, use_amp)
            val_losses.append(val_mse)
            val_rel_l2s.append(rel_l2)
            val_epochs.append(epoch)
            elapsed = time.time() - t0
            print(f"  {epoch:>6}  {train_loss:>12.4e}  {val_mse:>12.4e}  "
                  f"{rel_l2:>11.2f}%  {elapsed:>10.2f}s")

    total_time = time.time() - t0_total
    print(f"\n  训练完成，总耗时: {total_time:.1f}s")

    # ── 5. 保存结果 & 绘图 ──────────────────────────────────────────────────
    # 保存模型权重
    ckpt_path = os.path.join(args.output_dir, "model_checkpoint.pt")
    torch.save({
        "epoch"       : args.epochs,
        "model_state" : model.state_dict(),
        "pos_stats"   : pos_stats,
        "args"        : vars(args),
    }, ckpt_path)
    print(f"  模型已保存: {ckpt_path}")

    # 绘制训练曲线
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 左图：MSE损失曲线
    ax = axes[0]
    ax.semilogy(range(1, args.epochs + 1), train_losses, "b-", linewidth=1.2, label="Train MSE")
    ax.semilogy(val_epochs, val_losses, "r-o", linewidth=1.5, markersize=4, label="Val MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss（归一化空间）")
    ax.set_title("训练 & 验证损失曲线")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 右图：验证集相对L2误差
    ax = axes[1]
    ax.plot(val_epochs, val_rel_l2s, "g-o", linewidth=1.5, markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("相对L2误差 (%)")
    ax.set_title("验证集相对L2误差")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    plot_path = os.path.join(args.output_dir, "training_curves.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"  损失曲线已保存: {plot_path}")

    # ── 6. 推理示例：可视化预测 vs 真实轨迹 ──────────────────────────────
    _visualize_prediction(model, val_dataset, pos_stats, args, device)


@torch.no_grad()
def _visualize_prediction(
    model:      CrashTransolverOneShot,
    val_dataset: CrashDataset,
    pos_stats:  dict,
    args:       argparse.Namespace,
    device:     torch.device,
):
    """
    对验证集第一个样本做预测，可视化x方向位移的时序曲线。

    对应原项目：inference.py + post_processing/compute_probe_kinematics.py
    """
    model.eval()
    x, y_true = val_dataset[0]               # [N,3], [N,T-1,3]
    y_pred = model(x.to(device))             # [N,T-1,3]

    # 反归一化到物理空间（mm / m）
    pos_std  = torch.tensor(pos_stats["pos_std"],  dtype=torch.float32, device=device)
    pos_mean = torch.tensor(pos_stats["pos_mean"], dtype=torch.float32, device=device)
    x_phys      = x * pos_std + pos_mean                    # [N,3]
    y_true_phys = y_true * pos_std.unsqueeze(0) + pos_mean  # [N,T-1,3]
    y_pred_phys = y_pred * pos_std.unsqueeze(0) + pos_mean  # [N,T-1,3]

    # 选取冲击端附近节点（x坐标最大的节点）
    x_coords = x_phys[:, 0].cpu().numpy()
    probe_idx = int(np.argmax(x_coords))  # x最大的节点（撞击端）

    t_steps = np.arange(1, args.num_steps) * args.dt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    dim_names = ["x（冲击方向）", "y（横向）", "z（竖向）"]
    colors_true = "steelblue"
    colors_pred = "tomato"

    for dim_i, ax in enumerate(axes):
        true_disp = y_true_phys[probe_idx, :, dim_i].cpu().numpy()
        pred_disp = y_pred_phys[probe_idx, :, dim_i].cpu().numpy()
        ref_pos   = x_phys[probe_idx, dim_i].item()

        ax.plot(t_steps, true_disp, "o-",  color=colors_true, label="FE仿真（真实）",
                linewidth=1.5, markersize=4)
        ax.plot(t_steps, pred_disp, "s--", color=colors_pred, label="ML预测",
                linewidth=1.5, markersize=4)
        ax.axhline(ref_pos, color="gray", linestyle=":", linewidth=1, label="初始位置")
        ax.set_xlabel("时间 (s)")
        ax.set_ylabel(f"坐标 {dim_names[dim_i]} (m)")
        ax.set_title(f"撞击端探针节点 — {dim_names[dim_i]}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f"预测 vs 真实位置时序（验证集样本1，节点#{probe_idx}）",
                 fontsize=11, y=1.02)
    plt.tight_layout()
    pred_path = os.path.join(args.output_dir, "prediction_vs_truth.png")
    plt.savefig(pred_path, dpi=150, bbox_inches="tight")
    print(f"  预测对比图已保存: {pred_path}")
    plt.close("all")


if __name__ == "__main__":
    main()
