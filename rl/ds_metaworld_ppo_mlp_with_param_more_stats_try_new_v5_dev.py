import os
# os.environ["MUJOCO_GL"] = "osmesa"           # 强制软件渲染
# os.environ["PYOPENGL_PLATFORM"] = "osmesa"   # 保险起见，给 PyOpenGL 也指明
# 设置临时文件目录，避免磁盘I/O瓶颈
os.environ["TMPDIR"] = "/2025233147/zzq/ray_tmp"
# 防止 transformers 库的 tokenizer 并行化警告
# os.environ["TOKENIZERS_PARALLELISM"] = "false"
# 为了让 Ray 能看到所有可用的 GPU，我们在脚本开头设置（可被命令行参数覆盖）。
# os.environ.setdefault("CUDA_VISIBLE_DEVICES", "6,7")
# NCCL/编译相关的兜底设置，尽量避免初始化卡死
os.environ["NCCL_SOCKET_IFNAME"] = os.environ.get("NCCL_SOCKET_IFNAME", "eth0")
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/2025233147/zzq/ray_tmp/torch_ext")
os.environ.setdefault("DS_BUILD_FUSED_ADAM", "0")
import time
import random
import asyncio
import argparse
from collections import deque, defaultdict
from typing import Dict, Optional, Tuple, List, Any
from dataclasses import dataclass
import math
import json

import numpy as np

import ray
import torch
import torch.distributions
from torch.distributions import kl
import deepspeed
import torch.distributed as distributed
from torch.utils.tensorboard import SummaryWriter
import swanlab

try:
    import yaml  # PyYAML 解析配置
except ImportError:
    yaml = None

# MetaWorld 和 MLP Actor-Critic 组件
from rl.metaworld_env import MetaWorldWrapperDiscrete
from rl.policies.mlp_actor_critic import MLPActorCriticDiscrete
# 训练/推理通信（保持接口不变）
from ds_com import TrainerActorCom, InferenceActorCom
from rl.com_utils import find_free_port
# 画图工具
from rl.plot_utils import make_policy_prob_diag_image, make_old_new_prob_scatter_image

# ================================================================
# 0. 超参数与配置 (已修改为单任务学习，并对齐 ds_meta 关键超参便于对比)
# ================================================================
# # MetaWorld 单任务设置
# METAWORLD_TASKS = ["sweep-into-v3"]  # 单任务学习：只使用 reach-v3
# BENCHMARK = "MetaWorld_sweep_into_v3"

# 分布式系统参数（对齐 ds_meta：2 个 Trainer GPU、更多 rollout workers 等）
NUM_TRAINER_GPUS = 1
NUM_INFERENCE_ACTORS = 1
NUM_ROLLOUT_WORKERS = 1  # 与 ds_meta 相同，便于对比采样效率
NUM_EVAL_WORKERS = 5
ROLLOUT_LOCAL_BUF = 64
INFERENCE_BATCH = 32       # 对齐 ds_meta 的推理批大小
INFERENCE_TIMEOUT_MS = 300
REPLAY_CAPACITY = 50_000
TRAIN_BATCH_SIZE = 512
ACCUMULATION_STEPS = 4
TRAIN_ITERS = 100000       # 对齐 ds_meta 的训练总步数

# Checkpoint
CKPT_DIR = f"/cpfs01/qianfy_workspace/openvla_oft_rl/models/finetune_rl_metaworld"
CKPT_EVERY_STEPS = 2000   # 每 N 个训练步保存一次

# PPO（对齐 ds_meta 的大部分超参数）
GAMMA = 0.99
LAMBDA = 0.95
CLIP_EPS = 0.2
VF_COEF = 0.5
ENT_COEF = 0.01   # 与 ds_meta 一致，保持相似的熵正则强度
KL_COEF = 0.1

# 裁剪默认配置（可扩展）
DEFAULT_CLIP_CONFIG = {
    "clip": {},
}

# 奖励缩放
REWARD_SCALE = 0.01

# ================================================================
# 采样过滤配置（用于 Recency Window Ablation）
# ================================================================
# A. 最新比例窗口：只从最新 f% 数据采样
REPLAY_RECENT_FRAC = 1.0  # 取值：{0.01, 0.05, 0.1, 0.2, 0.5, 1.0}，1.0表示使用全部数据
# B. 版本差窗口：只采样 current_version - policy_version <= dv_max
REPLAY_MAX_VERSION_GAP = float('inf')  # 取值：{1, 2, 5, 10, inf}，inf表示不限制

# 诊断绘图频率
DIAG_EVERY_STEPS = int(os.environ.get("DIAG_EVERY_STEPS", "200"))

# ================================================================
# Structured Advantage 配置
# ================================================================
ADV_STRUCT_MODE = "none"  # none / state_softmax / state_action_softmax
ADV_WEIGHT_TEMP = 1.0     # softmax temperature
ADV_WEIGHT_REG = 0.0      # 正则化系数 λ

# Part 3: Anti-collapse 参数
ADV_W_MIN = 0.5           # 权重下限（< 0 表示不启用）
ADV_W_MAX = 2.0           # 权重上限（< 0 表示不启用）
ADV_W_ENT_REG = 0.0       # 熵下限正则化系数（默认 0 表示不启用）
ADV_W_ENT_FLOOR_FRAC = 0.3  # 熵下限阈值：H_min = frac * ln(D)

# Late-start & Alpha shrinkage & Separate LR for AdvStruct
ADV_STRUCT_LATE_START_FRAC = 0.2  # AdvStruct 延迟启动比例（0.0 表示立即启动，0.2 表示训练 20% 后启动）
ADV_STRUCT_ALPHA = 0.2             # 权重收缩系数：w = 1 + α*(w_norm-1)，α=0 完全禁用，α=1 原样使用
ADV_STRUCT_LR_MULT = 0.1           # AdvStruct 权重网络学习率倍数（相对于 policy_lr）

# ================================================================
# Part 4: Auxiliary Advantage Decomposition (pairwise interaction terms)
# ================================================================
AUX_ADV_ENABLE = int(os.environ.get("AUX_ADV_ENABLE", "0"))         # 是否启用辅助优势分解器（默认关闭）
AUX_ADV_MODE = os.environ.get("AUX_ADV_MODE", "residual")             # joint / residual (默认 residual)
AUX_ADV_TARGET_MODE = os.environ.get("AUX_ADV_TARGET_MODE", "advantage") # advantage / pg_grad (默认 advantage)
AUX_ADV_PAIR_MODE = os.environ.get("AUX_ADV_PAIR_MODE", "scalar")     # scalar / vector (默认 scalar)
AUX_ADV_COEF = float(os.environ.get("AUX_ADV_COEF", "0.1"))         # MSE loss 系数
AUX_ADV_LR = float(os.environ.get("AUX_ADV_LR", "3e-5"))            # 独立学习率
AUX_ADV_EMB_DIM = int(os.environ.get("AUX_ADV_EMB_DIM", "32"))      # Token embedding 维度
AUX_ADV_HID = int(os.environ.get("AUX_ADV_HID", "128"))             # State encoder hidden 维度
AUX_ADV_START_STEP = int(os.environ.get("AUX_ADV_START_STEP", "0")) # 从第几步开始训练 AuxAdv
AUX_ADV_PAIR_L1 = float(os.environ.get("AUX_ADV_PAIR_L1", "0.0"))   # 对 pairwise 项的 L1 正则（可选）
AUX_EPS = 1e-8                                                       # 数值稳定性常量

# ================================================================
# 诊断数据导出配置（用于离线绘制机制图）
# ================================================================
DUMP_INTERVAL = 1000  # 每 N 个 update 导出一次数据
DUMP_NUM_SAMPLES = 10000  # 每次导出的样本数量
DUMP_DIR = f"{CKPT_DIR}/diagnostic_dumps"  # 导出数据保存目录

# ================================================================
# 学习率调度参数（与 ds_meta 的 LR & warmup 大致对齐）
# ================================================================
VALUE_LR = 3e-5   # 对齐 ds_meta 的学习率量级
POLICY_LR = 3e-5  # 保持策略与价值网络相同量级
VALUE_WARMUP_STEPS = 1000
POLICY_WARMUP_STEPS = 1000
POLICY_TRAIN_START_STEP = 500 # 策略网络从第500个 *更新步* 开始训练

# 日志（滑动窗口长度对齐 ds_meta）
MOVING_AVG_WINDOW = 100
LOG_INTERVAL_SECONDS = 10

# 通信组
BROADCAST_GROUP_NAME = "trainer_to_inference_broadcast"

# MLP Actor-Critic 配置
STATE_DIM = 39
ACTION_DIM = 4
N_ACTION_BINS = 256
TORCH_DTYPE = torch.float32  # MLP 模型使用 float32

# ================================================================
# Structured Advantage 模块定义
# ================================================================
class AdvantageWeighting(torch.nn.Module):
    """
    Part 1: State-only advantage weighting
    输入: state [B, state_dim]
    输出: weights [B, action_dim]，满足 mean(weights) = 1
    
    新增功能：
    - Alpha收缩: w = 1 + α*(w_norm-1)
    - 硬约束: w_min <= w <= w_max
    """
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(state_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, action_dim)
        )
        self.action_dim = action_dim
    
    def forward(
        self, 
        obs: torch.Tensor, 
        temperature: float = 1.0, 
        alpha: float = 1.0,
        w_min: float = -1.0,
        w_max: float = -1.0
    ) -> torch.Tensor:
        """
        Args:
            obs: [B, state_dim]
            temperature: softmax temperature
            alpha: 收缩系数，w = 1 + α*(w_norm-1)
            w_min: 权重下限（<0 表示不启用）
            w_max: 权重上限（<0 表示不启用）
        Returns:
            weights: [B, action_dim]，满足 mean(weights, dim=-1) = 1
        """
        logits = self.net(obs)  # [B, action_dim]
        weights = torch.softmax(logits / temperature, dim=-1) * self.action_dim  # [B, action_dim]
        
        # Alpha 收缩: w = 1 + α*(w_norm - 1)
        # 注意：weights 已经归一化为均值=1，所以直接应用收缩
        weights = 1.0 + alpha * (weights - 1.0)
        
        # 硬约束 clamp
        if w_min > 0:
            weights = torch.clamp(weights, min=w_min)
        if w_max > 0:
            weights = torch.clamp(weights, max=w_max)
        
        # 重新归一化以保证 mean=1（clamp 后可能破坏归一化）
        weights = weights * (self.action_dim / weights.sum(dim=-1, keepdim=True))
        
        return weights


class AdvantageActionWeighting(torch.nn.Module):
    """
    Part 2: State-action advantage weighting
    输入: state [B, state_dim], action_tokens [B, action_dim]
    输出: weights [B, action_dim]，满足 mean(weights) = 1
    
    新增功能：
    - Alpha收缩: w = 1 + α*(w_norm-1)
    - 硬约束: w_min <= w <= w_max
    """
    def __init__(self, state_dim: int, action_dim: int, n_action_bins: int, hidden_dim: int = 128):
        super().__init__()
        self.action_dim = action_dim
        self.n_action_bins = n_action_bins
        
        # 输出 [action_dim * n_action_bins] 的 scores
        self.net = torch.nn.Sequential(
            torch.nn.Linear(state_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, action_dim * n_action_bins)
        )
    
    def forward(
        self, 
        obs: torch.Tensor, 
        action_tokens: torch.Tensor, 
        temperature: float = 1.0,
        alpha: float = 1.0,
        w_min: float = -1.0,
        w_max: float = -1.0
    ) -> torch.Tensor:
        """
        Args:
            obs: [B, state_dim]
            action_tokens: [B, action_dim]，每个元素是该维度执行的 token
            temperature: softmax temperature
            alpha: 收缩系数，w = 1 + α*(w_norm-1)
            w_min: 权重下限（<0 表示不启用）
            w_max: 权重上限（<0 表示不启用）
        Returns:
            weights: [B, action_dim]，满足 mean(weights, dim=-1) = 1
        """
        B = obs.shape[0]
        scores_flat = self.net(obs)  # [B, action_dim * n_action_bins]
        scores = scores_flat.view(B, self.action_dim, self.n_action_bins)  # [B, action_dim, n_action_bins]
        
        # Gather 执行的 token 对应的分数
        # action_tokens: [B, action_dim] -> [B, action_dim, 1]
        action_tokens_expanded = action_tokens.unsqueeze(-1)  # [B, action_dim, 1]
        scores_selected = torch.gather(scores, dim=2, index=action_tokens_expanded)  # [B, action_dim, 1]
        scores_selected = scores_selected.squeeze(-1)  # [B, action_dim]
        
        # Softmax 归一化
        weights = torch.softmax(scores_selected / temperature, dim=-1) * self.action_dim  # [B, action_dim]
        
        # Alpha 收缩: w = 1 + α*(w_norm - 1)
        weights = 1.0 + alpha * (weights - 1.0)
        
        # 硬约束 clamp
        if w_min > 0:
            weights = torch.clamp(weights, min=w_min)
        if w_max > 0:
            weights = torch.clamp(weights, max=w_max)
        
        # 重新归一化以保证 mean=1
        weights = weights * (self.action_dim / weights.sum(dim=-1, keepdim=True))
        
        return weights



# ================================================================
# Part 4: Auxiliary Advantage Decomposition Classes
# ================================================================

class AuxAdvDecomposer(torch.nn.Module):
    """
    A_phi(s,a) = shared(s) + sum_i uni_i(s,a_i) + sum_{i<j} gate_ij(s) * <e_i(a_i), e_j(a_j)>
    
    用于"看见"交互项，不默认影响 PPO 的 actor loss（仅作为 aux mse 拟合 advantage）。
    """
    def __init__(self, state_dim: int, action_dim: int, n_action_bins: int, emb_dim: int = 32, hid: int = 128, pair_mode: str = "scalar"):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.n_action_bins = n_action_bins
        self.emb_dim = emb_dim
        self.hid = hid
        self.pair_mode = pair_mode

        # State encoder
        self.state_mlp = torch.nn.Sequential(
            torch.nn.Linear(state_dim, hid),
            torch.nn.ReLU(),
            torch.nn.Linear(hid, hid),
            torch.nn.ReLU(),
        )
        self.shared_head = torch.nn.Linear(hid, 1)

        # Per-dim token embeddings
        self.token_embs = torch.nn.ModuleList([
            torch.nn.Embedding(n_action_bins, emb_dim) 
            for _ in range(action_dim)
        ])
        
        # Per-dim projection from state hidden to emb space (for uni terms)
        self.uni_proj = torch.nn.ModuleList([
            torch.nn.Linear(hid, emb_dim) 
            for _ in range(action_dim)
        ])

        # Pair gates: one scalar per pair (i<j)
        self.pairs: List[Tuple[int, int]] = []
        for i in range(action_dim):
            for j in range(i + 1, action_dim):
                self.pairs.append((i, j))
        self.num_pairs = len(self.pairs)
        
        # Route B: Low-rank/Vector Pair Support
        if pair_mode == "vector":
            # Output [num_pairs * emb_dim]
            self.pair_gate_head = torch.nn.Linear(hid, self.num_pairs * emb_dim)
        else:
            # Output [num_pairs] (scalar)
            self.pair_gate_head = torch.nn.Linear(hid, self.num_pairs)

    def forward(self, obs: torch.Tensor, act_token: torch.Tensor, detach_pair: bool = False) -> Dict[str, torch.Tensor]:
        """
        Args:
            obs: [B, state_dim]
            act_token: [B, D] int64
            detach_pair: 是否切断 pair 项对 shared representation 的梯度 (Fix A1 for Residual Mode)
        
        Returns:
            dict with:
                pred: [B] - 总预测
                shared: [B] - 共享项
                uni: [B, D] - 单维项
                pair: [B, P] - 交互项
        """
        h = self.state_mlp(obs)                        # [B, hid]
        shared = self.shared_head(h).squeeze(-1)       # [B]

        # Token embeddings per dim
        emb_list = []
        uni_list = []
        for i in range(self.action_dim):
            ai = act_token[:, i]
            ei = self.token_embs[i](ai)                # [B, emb_dim]
            emb_list.append(ei)
            qi = self.uni_proj[i](h)                   # [B, emb_dim]
            ui = (qi * ei).sum(dim=-1)                 # [B]
            uni_list.append(ui)
        uni = torch.stack(uni_list, dim=-1)            # [B, D]

        # 准备 Pair 计算所需的 feature
        if detach_pair:
            h_pair = h.detach()
            emb_list_pair = [e.detach() for e in emb_list]
        else:
            h_pair = h
            emb_list_pair = emb_list

        if self.pair_mode == "vector":
            gates_flat = self.pair_gate_head(h_pair)        # [B, P * emb_dim]
            gates = gates_flat.view(-1, self.num_pairs, self.emb_dim) # [B, P, emb_dim]
        else:
            gates = self.pair_gate_head(h_pair)             # [B, P]

        pair_terms = []
        for p, (i, j) in enumerate(self.pairs):
            if self.pair_mode == "vector":
                # Route B: Low-rank vector interaction
                term = (emb_list_pair[i] * emb_list_pair[j] * gates[:, p, :]).sum(dim=-1) # [B]
            else:
                # Original scalar interaction
                dot = (emb_list_pair[i] * emb_list_pair[j]).sum(dim=-1)  # [B]
                term = gates[:, p] * dot                       # [B]
            pair_terms.append(term)
        
        if self.num_pairs > 0:
            pair = torch.stack(pair_terms, dim=-1)     # [B, P]
        else:
            pair = torch.zeros((obs.shape[0], 0), device=obs.device)

        pred = shared + uni.sum(dim=-1) + pair.sum(dim=-1)  # [B]
        return {"pred": pred, "shared": shared, "uni": uni, "pair": pair}


class MLPActorCriticWithAux(torch.nn.Module):
    """
    组合模型：保持 forward/prepare_inputs_batch/post_process 接口不变，
    但 state_dict 中包含 aux_adv，便于 trainer 广播时 inference 也能严格 load。
    """
    def __init__(self, base_model: torch.nn.Module, aux_adv: AuxAdvDecomposer):
        super().__init__()
        # 使用 add_module 注册子模块，这样 PyTorch 会正确管理它们
        self.add_module('base_model', base_model)
        self.add_module('aux_adv', aux_adv)

    def forward(self, *args, **kwargs):
        return self.base_model(*args, **kwargs)

    def get_parameter_groups(self):
        # Base model groups + aux_adv group
        pgs = self.base_model.get_parameter_groups()
        pgs.append({"name": "aux_adv", "params": list(self.aux_adv.parameters())})
        return pgs

    def __getattr__(self, name: str):
        # 让 inference 侧的 prepare_inputs_batch / post_process 等方法继续工作
        # 尝试从 base_model 获取属性（如 prepare_inputs_batch, post_process 等）
        try:
            # 首先尝试正常的属性查找（包括 _modules 中的 base_model 和 aux_adv）
            return super().__getattr__(name)
        except AttributeError:
            # 如果找不到，尝试从 base_model 代理
            if hasattr(self, '_modules') and 'base_model' in self._modules:
                return getattr(self._modules['base_model'], name)
            raise


class ActorCriticWithAdvStruct(torch.nn.Module):
    """
    Wrapper for MLP ActorCritic with Structured Advantage
    保持 forward 接口不变，新增 compute_adv_weights() 方法
    """
    def __init__(
        self,
        base_model: torch.nn.Module,
        mode: str = "none",  # none / state_softmax / state_action_softmax
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        n_action_bins: int = N_ACTION_BINS,
        temperature: float = 1.0,
        reg_coef: float = 0.0,
        # Part 3: Anti-collapse 参数
        w_min: float = -1.0,
        w_max: float = -1.0,
        w_ent_reg: float = 0.0,
        w_ent_floor_frac: float = 0.3
    ):
        super().__init__()
        self.base_model = base_model
        self.mode = mode
        self.temperature = temperature
        self.reg_coef = reg_coef
        self.action_dim = action_dim
        
        # Part 3 参数
        self.w_min = w_min
        self.w_max = w_max
        self.w_ent_reg = w_ent_reg
        self.w_ent_floor_frac = w_ent_floor_frac
        
        if mode == "state_softmax":
            self.adv_weight_module = AdvantageWeighting(state_dim, action_dim)
        elif mode == "state_action_softmax":
            self.adv_weight_module = AdvantageActionWeighting(state_dim, action_dim, n_action_bins)
        else:
            self.adv_weight_module = None
    
    def forward(self, obs: torch.Tensor):
        """保持原接口不变"""
        return self.base_model(obs)
    
    def compute_adv_weights(
        self, 
        obs: torch.Tensor, 
        action_tokens: Optional[torch.Tensor] = None,
        alpha: float = 1.0,
        w_min: float = -1.0,
        w_max: float = -1.0
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """
        计算 advantage weights 和正则化损失
        
        Args:
            obs: [B, state_dim]
            action_tokens: [B, action_dim]，仅 state_action_softmax 模式需要
            alpha: 收缩系数，w = 1 + α*(w_norm-1)
            w_min: 权重下限（<0 表示不启用）
            w_max: 权重上限（<0 表示不启用）
        
        Returns:
            weights: [B, action_dim]，满足 mean(w) = 1
            reg_loss: scalar，正则化损失（包括 Part 3 的熵正则）
            diagnostics: dict，诊断信息（熵违反量、penalty 等）
        """
        diagnostics = {}
        
        if self.mode == "none" or self.adv_weight_module is None:
            # 返回全 1 权重（无 per-dim weighting）
            B = obs.shape[0]
            weights = torch.ones(B, self.action_dim, device=obs.device, dtype=obs.dtype)
            reg_loss = torch.tensor(0.0, device=obs.device)
            return weights, reg_loss, diagnostics
        
        # 1) 获取原始权重（已包含 alpha, w_min, w_max 逻辑）
        if self.mode == "state_softmax":
            weights = self.adv_weight_module(obs, self.temperature, alpha, w_min, w_max)
        elif self.mode == "state_action_softmax":
            if action_tokens is None:
                raise ValueError("state_action_softmax mode requires action_tokens")
            weights = self.adv_weight_module(obs, action_tokens, self.temperature, alpha, w_min, w_max)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        
        # 2) 计算基础正则化损失: E[(w - 1)^2]
        reg_loss = self.reg_coef * torch.mean((weights - 1.0) ** 2)
        
        # 3) Part 3: 熵下限正则化
        if self.w_ent_reg > 0:
            # 计算权重分布的熵: H(w) = -Σ p log p, where p = w / Σw
            w_normalized = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)  # [B, D]
            entropy_per_sample = -torch.sum(
                w_normalized * torch.log(w_normalized.clamp(min=1e-8)), 
                dim=-1
            )  # [B]
            
            # 熵下限：H_min = frac * ln(D)
            H_min = self.w_ent_floor_frac * math.log(self.action_dim)
            
            # 违反量：max(0, H_min - H)
            violation = torch.relu(H_min - entropy_per_sample)  # [B]
            
            # Penalty: λ * E[violation^2]
            ent_penalty = self.w_ent_reg * torch.mean(violation ** 2)
            reg_loss = reg_loss + ent_penalty
            
            # 诊断信息
            diagnostics["ent_violation"] = violation.mean().item()
            diagnostics["ent_penalty"] = ent_penalty.item()
        
        return weights, reg_loss, diagnostics
    
    def __getattr__(self, name):
        """转发 base_model 的属性/方法，确保兼容性"""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_model, name)

# ================================================================
# 随机种子配置 - 新增部分
# ================================================================
SEED = 42  # 全局固定随机种子，便于复现

def set_seed(seed: int):
    """设置所有随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多GPU
    # 保证可复现性（可能会降低性能）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_args(args: Optional[List[str]] = None):
    """
    解析命令行参数，允许动态指定关键超参与设备配置。
    仅暴露与需求对齐的选项：benchmark、CUDA_VISIBLE_DEVICES、训练/采样并行规模、batch size、随机种子与策略裁剪模式。
    """
    parser = argparse.ArgumentParser(description="MetaWorld MLP DeepSpeed PPO 训练脚本")
    parser.add_argument("--task_name", type=str, required=True, help="MetaWorld 任务名称")
    parser.add_argument("--cuda-visible-devices", dest="cuda_visible_devices", type=str,
                        default=os.environ.get("CUDA_VISIBLE_DEVICES", "6,7"),
                        help="CUDA_VISIBLE_DEVICES 环境变量设置")
    parser.add_argument("--num-trainer-gpus", dest="num_trainer_gpus", type=int,
                        default=NUM_TRAINER_GPUS, help="TrainerActor 的 GPU 数量")
    parser.add_argument("--num-rollout-workers", dest="num_rollout_workers", type=int,
                        default=NUM_ROLLOUT_WORKERS, help="Rollout worker 数量")
    parser.add_argument("--num-eval-workers", dest="num_eval_workers", type=int,
                        default=NUM_EVAL_WORKERS, help="Evaluation worker 数量")
    parser.add_argument("--train-batch-size", dest="train_batch_size", type=int,
                        default=TRAIN_BATCH_SIZE, help="训练微批大小")
    parser.add_argument("--seed", dest="seed", type=int, default=SEED, help="全局随机种子")
    parser.add_argument("--clip-mode", dest="clip_mode", type=str, default="clip",
                        help=f"策略裁剪模式（支持 clip/soft_clip，或配置文件中的自定义模式）")
    parser.add_argument("--clip-config", dest="clip_config", type=str, default=None,
                        help="裁剪配置文件路径（YAML/JSON），按 clip_mode 选择对应超参")
    # 采样过滤参数
    parser.add_argument("--replay-recent-frac", dest="replay_recent_frac", type=float, 
                        default=REPLAY_RECENT_FRAC,
                        help="最新比例窗口：只从最新 f%% 数据采样 (0.01-1.0)")
    parser.add_argument("--replay-max-version-gap", dest="replay_max_version_gap", type=float,
                        default=REPLAY_MAX_VERSION_GAP,
                        help="版本差窗口：只采样 version_gap <= dv_max 的数据 (1, 2, 5, 10, inf)")
    parser.add_argument("--train-iters", dest="train_iters", type=int,
                        default=TRAIN_ITERS, help="训练迭代次数")
    # Structured Advantage 参数
    parser.add_argument("--adv-struct-mode", dest="adv_struct_mode", type=str, 
                        default=ADV_STRUCT_MODE,
                        help="Advantage weighting 模式: none / state_softmax / state_action_softmax")
    parser.add_argument("--adv-weight-temp", dest="adv_weight_temp", type=float,
                        default=ADV_WEIGHT_TEMP, help="Advantage weight softmax temperature")
    parser.add_argument("--adv-weight-reg", dest="adv_weight_reg", type=float,
                        default=ADV_WEIGHT_REG, help="Advantage weight regularization coefficient")
    # Part 3: Anti-collapse 参数
    parser.add_argument("--adv-w-min", dest="adv_w_min", type=float,
                        default=ADV_W_MIN, help="Advantage weight minimum (< 0 to disable)")
    parser.add_argument("--adv-w-max", dest="adv_w_max", type=float,
                        default=ADV_W_MAX, help="Advantage weight maximum (< 0 to disable)")
    parser.add_argument("--adv-w-ent-reg", dest="adv_w_ent_reg", type=float,
                        default=ADV_W_ENT_REG, help="Advantage weight entropy floor regularization coefficient")
    parser.add_argument("--adv-w-ent-floor-frac", dest="adv_w_ent_floor_frac", type=float,
                        default=ADV_W_ENT_FLOOR_FRAC, help="Advantage weight entropy floor fraction (H_min = frac * ln(D))")
    
    # AdvStruct 新增参数：Late-start, Alpha, Separate LR
    parser.add_argument("--adv-struct-late-start-frac", dest="adv_struct_late_start_frac", type=float,
                        default=ADV_STRUCT_LATE_START_FRAC, help="AdvStruct 延迟启动比例（0.0 立即启动，0.2 训练 20%% 后启动）")
    parser.add_argument("--adv-struct-alpha", dest="adv_struct_alpha", type=float,
                        default=ADV_STRUCT_ALPHA, help="权重收缩系数：w=1+α*(w_norm-1)，α=0 完全禁用，α=1 原样使用")
    parser.add_argument("--adv-struct-lr-mult", dest="adv_struct_lr_mult", type=float,
                        default=ADV_STRUCT_LR_MULT, help="AdvStruct 权重网络学习率倍数（相对于 policy_lr）")
    
    # Part 4: Auxiliary Advantage Decomposition 参数
    parser.add_argument("--aux-adv-enable", dest="aux_adv_enable", type=int,
                        default=int(AUX_ADV_ENABLE), help="是否启用 AuxAdv（优势分解器）")
    parser.add_argument("--aux-adv-mode", dest="aux_adv_mode", type=str,
                        default=AUX_ADV_MODE, help="AuxAdv 模式: 'joint' (全量拟合) 或 'residual' (残差拟合)")
    parser.add_argument("--aux-adv-target-mode", dest="aux_adv_target_mode", type=str,
                        default=AUX_ADV_TARGET_MODE, help="AuxAdv 目标模式: 'advantage' (拟合A) 或 'pg_grad' (拟合梯度贡献)")
    parser.add_argument("--aux-adv-pair-mode", dest="aux_adv_pair_mode", type=str,
                        default=AUX_ADV_PAIR_MODE, help="AuxAdv 交互项模式: 'scalar' (标量门控) 或 'vector' (向量门控/低秩)")
    parser.add_argument("--aux-adv-coef", dest="aux_adv_coef", type=float,
                        default=AUX_ADV_COEF, help="AuxAdv MSE loss 系数")
    parser.add_argument("--aux-adv-lr", dest="aux_adv_lr", type=float,
                        default=AUX_ADV_LR, help="AuxAdv 学习率")
    parser.add_argument("--aux-adv-emb-dim", dest="aux_adv_emb_dim", type=int,
                        default=AUX_ADV_EMB_DIM, help="AuxAdv token embedding 维度")
    parser.add_argument("--aux-adv-hid", dest="aux_adv_hid", type=int,
                        default=AUX_ADV_HID, help="AuxAdv state encoder hidden 维度")
    parser.add_argument("--aux-adv-start-step", dest="aux_adv_start_step", type=int,
                        default=AUX_ADV_START_STEP, help="从第几步开始训练 AuxAdv")
    parser.add_argument("--aux-adv-pair-l1", dest="aux_adv_pair_l1", type=float,
                        default=AUX_ADV_PAIR_L1, help="对 pairwise 项的 L1 正则")
    
    return parser.parse_args(args=args)


def load_clip_config(config_path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """
    加载裁剪模式配置，支持 YAML/JSON。
    返回格式: {clip_mode: {hyperparam: value, ...}, ...}
    """
    default_config = DEFAULT_CLIP_CONFIG
    if config_path is None:
        return default_config

    try:
        with open(config_path, "r") as f:
            if yaml is not None:
                cfg = yaml.safe_load(f)
            else:
                cfg = json.load(f)
        if not isinstance(cfg, dict):
            print(f"[Warn] clip_config {config_path} 内容不是 dict，使用默认配置。")
            return default_config
        # 合并默认，允许覆盖或新增模式
        merged = {**default_config, **cfg}
        return merged
    except Exception as e:
        print(f"[Warn] 加载 clip_config 失败: {e}，回退默认配置。")
        return default_config


def select_clip_params(clip_mode: str, clip_config: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    基于 clip_mode 选择对应超参，返回该模式的完整配置 dict。
    后续新增模式时，只需在配置里添加对应键与超参。
    """
    params = clip_config.get(clip_mode, {})
    if clip_mode not in clip_config:
        print(f"[Warn] 未在配置中找到 clip_mode={clip_mode}，将使用默认/空配置。")
    return params


def debug_log(msg: str):
    """统一调试日志格式，带时间戳并立即刷新。"""
    print(f"[DEBUG][{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def compute_policy_surrogate(
    clip_mode: str,
    ratio: torch.Tensor,
    adv_unsqueezed: torch.Tensor,
    clip_params: Dict[str, Any],
) -> Tuple[torch.Tensor, float]:
    """
    根据裁剪模式计算策略损失与 clip 比例。
    clip: PPO 原版 clip
    soft_clip: 软衰减版本（参考 ds_metaworld_ppo_mlp_add_vatrace_soft_clip.py 实现）
    后续如需新增模式，可在此函数中扩展。
    """
    surr1 = ratio * adv_unsqueezed

    if clip_mode == "clip":
        ratio_clipped = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS)
        surr2 = ratio_clipped * adv_unsqueezed
        surr_min = torch.min(surr1, surr2)
        policy_loss = -torch.mean(surr_min)
        is_clipped = ~torch.isclose(surr_min, surr1, atol=1e-8)
        clip_ratio = is_clipped.float().mean().item()
        return policy_loss, clip_ratio

    if clip_mode == "soft_clip" or clip_mode == "soft_clip_alpha-0" or clip_mode == "soft_clip_alpha-0-5" or clip_mode == "soft_clip_alpha-1" or clip_mode == "soft_clip_alpha-2":
        if clip_mode == "soft_clip_alpha-0":
            soft_clip_alpha = 0
        elif clip_mode == "soft_clip_alpha-0-5":
            soft_clip_alpha = 0.5
        elif clip_mode == "soft_clip_alpha-1":
            soft_clip_alpha = 1
        elif clip_mode == "soft_clip_alpha-2":
            soft_clip_alpha = 2
        else:
            soft_clip_alpha = clip_params.get("soft_clip_alpha", 1)
        diff = torch.maximum(ratio, 1.0 / ratio)
        coeff = (1.0 / diff).detach()
        # 动态 alpha：alpha * (1 + sigmoid(-A))，正优势时保持，负优势时加大抑制
        alpha_tensor = soft_clip_alpha * (1 + torch.sigmoid(-adv_unsqueezed))
        coeff = coeff ** alpha_tensor
        surr_soft = surr1 * coeff
        policy_loss = -torch.mean(surr_soft)
        clip_ratio = 0.0  # 软裁剪无硬截断
        return policy_loss, clip_ratio

    # ===== 新增：Log-Gaussian soft clip =====
    if clip_mode == "log_gauss_clip":
        eps = float(clip_params.get("eps", 1e-9))
        sigma = float(clip_params.get("sigma", 1))
        r = ratio.clamp_min(eps).detach()
        coeff = torch.exp(-0.5 * (torch.log(r) / sigma) ** 2)
        surr_soft = surr1 * coeff
        policy_loss = -torch.mean(surr_soft)
        clip_ratio = 0.0
        return policy_loss, clip_ratio

    # ===== 新增：SAPO soft clip（sigmoid gate）=====
    if clip_mode in ("sapo_soft_clip", "sapo", "sapo_gate"):
        # τ 的非对称设置：通常 τ_neg > τ_pos（负优势更“硬”一点）
        tau_pos = float(clip_params.get("tau_pos", 1.0))
        tau_neg = float(clip_params.get("tau_neg", 2.0))
        if tau_pos <= 0 or tau_neg <= 0:
            raise ValueError(f"tau_pos/tau_neg must be > 0, got {tau_pos}, {tau_neg}")

        # 数值稳定：避免 ratio 极端导致 inf（可按需调大/关掉）
        ratio_min = float(clip_params.get("ratio_min", 1e-6))
        ratio_max = float(clip_params.get("ratio_max", 1e6))
        r = ratio.clamp(ratio_min, ratio_max)

        tau_pos_t = torch.full_like(adv_unsqueezed, tau_pos)
        tau_neg_t = torch.full_like(adv_unsqueezed, tau_neg)
        tau = torch.where(adv_unsqueezed > 0, tau_pos_t, tau_neg_t)

        # gate(r) = (4/τ) * sigmoid( τ*(r-1) )
        x = tau * (r - 1.0)
        gate = torch.sigmoid(x) * (4.0 / tau)

        # surrogate = gate * A   （注意：这里不再是 r*A）
        surr_sapo = gate * adv_unsqueezed
        policy_loss = -torch.mean(surr_sapo)

        # “clip_ratio”在 SAPO 里没有硬裁剪；这里给一个可选的“饱和比例”指标
        # 当 w = 4*p*(1-p) 很小，说明 sigmoid 饱和、更新被强烈抑制（类似“被clip了”）
        # p = torch.sigmoid(x)
        # w = 4.0 * p * (1.0 - p)
        # w_thresh = float(clip_params.get("sapo_w_thresh", 0.05))
        # clip_ratio = (w < w_thresh).float().mean().item()
        clip_ratio = 0.0
        return policy_loss, 0.0 # clip_ratio

    if clip_mode == "ce-gppo_clip":
        # 对齐 CE-GPPO/GPPO repo 的 general_beta 写法：三种 case
        # low_mask: (ratio < 1-eps) & (A < 0)
        # high_mask:(ratio > 1+eps) & (A > 0)
        beta1 = float(clip_params.get("beta1", 0.75))
        beta2 = float(clip_params.get("beta2", 1.0))

        eps = float(clip_params.get("clip_eps", CLIP_EPS))
        low = 1.0 - eps
        high = 1.0 + eps

        # 只统计“会被 PPO clip 的两类 token”
        low_mask = (ratio < low) & (adv_unsqueezed < 0)
        high_mask = (ratio > high) & (adv_unsqueezed > 0)
        other_mask = ~(low_mask | high_mask)

        ratio_det = ratio.detach().clamp_min(1e-8)

        eff_ratio = torch.empty_like(ratio)
        # 关键：forward = 常数(beta*(1±eps))，backward 通过 ratio/ratio_det 保留梯度
        eff_ratio[low_mask] = beta1 * low / ratio_det[low_mask] * ratio[low_mask]
        eff_ratio[high_mask] = beta2 * high / ratio_det[high_mask] * ratio[high_mask]
        eff_ratio[other_mask] = ratio[other_mask]

        surr = eff_ratio * adv_unsqueezed
        policy_loss = -torch.mean(surr)

        # clip_ratio = (low_mask | high_mask).float().mean().item()
        clip_ratio = 0.0
        return policy_loss, clip_ratio
    # ===== 新增：CISPO（MiniMax-M1）IS-weight clip（非 PPO 的 token clip/mask）=====
    # 论文形式： r_hat = clip(r, 1-eps_low^IS, 1+eps_high^IS), 目标 ~ sg(r_hat) * A * log pi
    # 这里在只有 ratio 的实现中，用 “forward=常数，backward=ratio” 的 trick 达到同样梯度：
    # eff_ratio = (r_hat.detach() / ratio.detach()) * ratio  =>  grad ~ r_hat.detach() * A * ∇logπ
    if clip_mode in ("cispo", "cispo_clip", "is_clip", "is_weight_clip"):
        eps_is_low = clip_params.get("eps_is_low", None)   # None 表示不做下界（等价 low≈0）
        eps_is_high = float(clip_params.get("eps_is_high", clip_params.get("clip_eps", CLIP_EPS)))

        if eps_is_high < 0:
            raise ValueError(f"eps_is_high must be >= 0, got {eps_is_high}")
        if eps_is_low is not None and float(eps_is_low) < 0:
            raise ValueError(f"eps_is_low must be >= 0, got {eps_is_low}")

        # 非对称区间： [1-eps_is_low, 1+eps_is_high]
        high = 1.0 + eps_is_high
        if eps_is_low is None:
            low = 0.0  # ratio>0，基本等价于“只裁上界”
        else:
            low = 1.0 - float(eps_is_low)
            low = max(0.0, low)

        # 数值稳定（可选）
        ratio_min = float(clip_params.get("ratio_min", 1e-8))
        ratio_max = float(clip_params.get("ratio_max", 1e8))
        r = ratio.clamp(ratio_min, ratio_max)

        # r_hat: forward 里就是被裁剪的 IS 权重
        r_hat = r.clamp(low, high)

        # “forward 常数 + backward 走 ratio”的 CISPO trick
        r_det = r.detach().clamp_min(ratio_min)
        eff_ratio = (r_hat.detach() / r_det) * r

        surr = eff_ratio * adv_unsqueezed
        policy_loss = -torch.mean(surr)

        # 这里的 clip_ratio 表示“有多少样本的 IS 权重被截到了边界”（并不代表无梯度）
        is_clipped = (r < low) | (r > high)
        # clip_ratio = is_clipped.float().mean().item()
        clip_ratio = 0.0
        return policy_loss, clip_ratio
    raise ValueError(f"Unsupported clip mode: {clip_mode}")

# ================================================================
# 数据结构 更新经验数据结
# ================================================================
@dataclass
class Experience:
    obs: np.ndarray            # 状态向量 (state_dim,)
    action_token: np.ndarray   # 采样的离散动作 token (shape: [ACTION_DIM,])
    advantage: float = 0.0
    behaviour_logits: np.ndarray | None = None  # 行为策略的 logits (shape: [ACTION_DIM, VOCAB_SIZE])
    value_target: float = 0.0
    reward: float = 0.0           # r_t (已经 * REWARD_SCALE)
    discount: float = 1.0         # gamma * (1 - done_t)
    behaviour_logp: np.ndarray = None  # log μ(a_t | s_t), shape: [ACTION_DIM]
    
    # ========== 新增字段：用于 staleness / ratio 诊断 ==========
    policy_version: int = 0       # 产生该样本时的策略版本号
    insert_step: int = 0          # 写入 replay 时的全局步数
    episode_id: int = 0           # 所属 episode 的 ID（可选，用于 debug）
    segment_id: int = 0           # 所属 segment 的 ID（可选，用于 debug）

# ================================================================
# 1.5. 统计模块 (StatsActor)
# ================================================================
@ray.remote
class StatsActor:
    def __init__(self, window_size=MOVING_AVG_WINDOW):
        self.stats = defaultdict(lambda: {
            "episode_returns": deque(maxlen=window_size),
            "step_times": deque(maxlen=window_size),
            "episode_lengths": deque(maxlen=window_size),
            "successes": deque(maxlen=window_size),
            "total_episodes_processed": 0,
            "total_env_steps": 0
        })
        self.timings = defaultdict(lambda: deque(maxlen=window_size))
        self.actor_last_active = {}
        self.active_window_seconds = 600
        self.total_samples_produced = 0

    def add_episode_return(
        self,
        env_name: str,
        ep_return: float,
        step_time: float,
        ep_length: int,
        success: float,
        actor_id: Optional[int] = None,
        step_num: int = 0,
    ):
        env_stats = self.stats[env_name]
        env_stats["episode_returns"].append(ep_return)
        env_stats["step_times"].append(step_time)
        env_stats["episode_lengths"].append(ep_length)
        env_stats["successes"].append(success)
        env_stats["total_episodes_processed"] += 1
        env_stats["total_env_steps"] += ep_length
        if not env_name.startswith("eval_"):
            self.total_samples_produced += step_num
            if actor_id is not None:
                self.actor_last_active[actor_id] = time.time()

    def add_timing_metric(self, metric_name: str, value: float):
        """记录系统性能相关的计时指标"""
        self.timings[metric_name].append(value)

    def get_active_actor_count(self) -> int:
        current_time = time.time()
        cutoff = current_time - self.active_window_seconds
        return sum(1 for last_active in self.actor_last_active.values() if last_active >= cutoff)

    def get_stats(self) -> Dict[str, Dict[str, float]]:
        per_env_stats = {}
        all_returns, all_lengths, all_step_times, all_successes = [], [], [], []
        total_episodes_processed = 0
        total_env_steps = 0

        eval_returns, eval_lengths, eval_step_times, eval_successes = [], [], [], []
        eval_total_episodes_processed = 0
        eval_total_env_steps = 0

        for env_name, env_data in self.stats.items():
            if not env_data["episode_returns"]:
                per_env_stats[env_name] = {
                    "avg_return": 0.0,
                    "avg_ep_len": 0.0,
                    "avg_success_rate": 0.0,
                    "num_episodes_in_avg": 0,
                    "total_episodes": env_data["total_episodes_processed"]}
                continue

            per_env_stats[env_name] = {
                "avg_return": np.mean(env_data["episode_returns"]),
                "avg_ep_len": np.mean(env_data["episode_lengths"]),
                "avg_success_rate": np.mean(env_data["successes"]),
                "num_episodes_in_avg": len(env_data["episode_returns"]),
                "total_episodes": env_data["total_episodes_processed"]
            }
            if env_name.startswith("eval_"):
                eval_total_episodes_processed += env_data["total_episodes_processed"]
                eval_total_env_steps += env_data["total_env_steps"]
                eval_returns.extend(env_data["episode_returns"])
                eval_lengths.extend(env_data["episode_lengths"])
                eval_step_times.extend(env_data["step_times"])
                eval_successes.extend(env_data["successes"])
            else:
                total_episodes_processed += env_data["total_episodes_processed"]
                total_env_steps += env_data["total_env_steps"]
                all_returns.extend(env_data["episode_returns"])
                all_lengths.extend(env_data["episode_lengths"])
                all_step_times.extend(env_data["step_times"])
                all_successes.extend(env_data["successes"])

        per_env_stats["_global_rollout_"] = {
            "avg_return": np.mean(all_returns) if all_returns else 0.0,
            "avg_ep_len": np.mean(all_lengths) if all_lengths else 0.0,
            "avg_step_time": np.mean(all_step_times) if all_step_times else 0.0,
            "avg_success_rate": np.mean(all_successes) if all_successes else 0.0,
            "success_count": int(np.sum(all_successes)) if all_successes else 0,
            "total_episodes_processed": total_episodes_processed,
            "total_env_steps": total_env_steps,
            "total_samples_produced": self.total_samples_produced,
            "active_actor_count": self.get_active_actor_count()
        }
        per_env_stats["_global_eval_"] = {
            "avg_return": np.mean(eval_returns) if eval_returns else 0.0,
            "avg_ep_len": np.mean(eval_lengths) if eval_lengths else 0.0,
            "avg_step_time": np.mean(eval_step_times) if eval_step_times else 0.0,
            "avg_success_rate": np.mean(eval_successes) if eval_successes else 0.0,
            "success_count": int(np.sum(eval_successes)) if eval_successes else 0,
            "total_episodes_processed": eval_total_episodes_processed,
            "total_env_steps": eval_total_env_steps
        }
        timing_stats = {}
        for name, deq in self.timings.items():
            timing_stats[name] = np.mean(deq) if deq else 0.0
        per_env_stats["_timings_"] = timing_stats
        return per_env_stats

# ================================================================
# 2. 经验回放与 Rollout
# ================================================================
@ray.remote
class ReplayBufferActor:
    def __init__(self, capacity=REPLAY_CAPACITY, seed=SEED):
        # 设置随机种子
        random.seed(seed + id(self) % 1000)  # 为每个buffer添加不同偏移
        np.random.seed(seed + id(self) % 1000)
        
        # 存的是 trajectory 列表，每个元素为 (traj: List[Experience], done: bool)
        self.buffer = deque(maxlen=capacity)
        
        # ========== 新增：全局计数器用于 staleness 诊断 ==========
        self.insert_counter = 0  # 单调递增的插入计数器
        self.episode_counter = 0  # episode ID 计数器

    def add_trajectory(self, traj: List[Experience], done: bool, last_obs: np.ndarray):
        """
        添加轨迹到 buffer，自动填充 insert_step 和 episode_id
        """
        # 为轨迹中的每个 Experience 填充 insert_step
        current_insert_step = self.insert_counter
        current_episode_id = self.episode_counter
        
        for i, exp in enumerate(traj):
            exp.insert_step = current_insert_step + i
            if exp.episode_id == 0:  # 如果还未设置 episode_id
                exp.episode_id = current_episode_id
        
        self.buffer.append((traj, done, last_obs))
        self.insert_counter += len(traj)
        if done:  # 如果 episode 结束，增加 episode 计数器
            self.episode_counter += 1

    def size(self):
        # 返回总步数，保持语义近似
        return sum(len(traj) for traj, _, _ in self.buffer)

    def sample_sequences(
        self, 
        min_total_steps: int, 
        replay_recent_frac: float = 1.0,
        replay_max_version_gap: float = float('inf'),
        current_policy_version: int = 0
    ):
        """
        采样若干条轨迹，使得它们的总步数 >= min_total_steps。
        
        Args:
            min_total_steps: 需要采样的最小步数
            replay_recent_frac: 最新比例窗口，只从最新 f% 数据采样 (0.0-1.0)
            replay_max_version_gap: 版本差窗口，只采样 version_gap <= max_gap 的数据
            current_policy_version: 当前策略版本号（用于版本差过滤）
        """
        buffer_list = list(self.buffer)
        
        # ========== 过滤逻辑 ==========
        # A. 最新比例窗口过滤
        if replay_recent_frac < 1.0:
            # 按 insert_step 排序，取最新的 f% 数据
            # 注意：每个 trajectory 中的第一个 Experience 的 insert_step 代表该 trajectory 的插入时间
            buffer_with_insert_step = [
                (idx, traj[0].insert_step if traj else 0) 
                for idx, (traj, _, _) in enumerate(buffer_list)
            ]
            buffer_with_insert_step.sort(key=lambda x: x[1], reverse=True)  # 降序：最新的在前
            
            num_to_keep = max(1, int(len(buffer_with_insert_step) * replay_recent_frac))
            recent_indices = set(idx for idx, _ in buffer_with_insert_step[:num_to_keep])
            buffer_list = [buffer_list[idx] for idx in recent_indices]
        
        # B. 版本差窗口过滤
        if replay_max_version_gap < float('inf'):
            filtered_buffer = []
            for traj, done, last_obs in buffer_list:
                # 检查轨迹中任意样本的 policy_version 是否满足条件
                # 为了性能，我们只检查第一个样本的版本
                if traj and (current_policy_version - traj[0].policy_version) <= replay_max_version_gap:
                    filtered_buffer.append((traj, done, last_obs))
            buffer_list = filtered_buffer
        
        # 检查过滤后是否还有足够数据
        filtered_size = sum(len(traj) for traj, _, _ in buffer_list)
        if filtered_size < min_total_steps:
            print(f"[Warning] 过滤后 buffer 大小 {filtered_size} < 请求的 {min_total_steps}，"
                  f"使用所有可用数据 (recent_frac={replay_recent_frac}, "
                  f"max_version_gap={replay_max_version_gap})")
            # 继续使用过滤后的数据，即使不足
        
        if not buffer_list:
            raise ValueError(f"过滤后 buffer 为空！无法采样。")
        
        # 随机打乱并采样
        indices = list(range(len(buffer_list)))
        random.shuffle(indices)
        
        traj_batch = []
        total_steps_collected = 0
        
        for idx in indices:
            traj, done, last_obs = buffer_list[idx]
            traj_batch.append((traj, done, last_obs))
            total_steps_collected += len(traj)
            
            if total_steps_collected >= min_total_steps:
                break
        
        # 直接返回列表，不做 Padding 和 Stack，由 Trainer 自行处理
        # 为了传输效率，我们将同一字段的数据归拢到一起
        
        batch_obs_list, batch_act_list, batch_rew_list = [], [], []
        batch_disc_list, batch_logp_list = [], []
        batch_adv_list, batch_logits_list, batch_vtarg_list = [], [], []
        batch_done_list, batch_last_obs_list = [], []
        # ========== 新增：诊断字段 ==========
        batch_policy_ver_list, batch_insert_step_list = [], []

        for traj, done, last_obs in traj_batch:
            # 提取基础数据
            batch_obs_list.append(np.stack([e.obs for e in traj]))
            batch_act_list.append(np.stack([e.action_token for e in traj]))
            batch_rew_list.append(np.array([e.reward for e in traj], dtype=np.float32))
            batch_disc_list.append(np.array([e.discount for e in traj], dtype=np.float32))
            batch_logp_list.append(np.stack([e.behaviour_logp for e in traj]))  # [T, ACTION_DIM]
            
            # 提取旧字段（兼容 PPO）
            batch_adv_list.append(np.array([e.advantage for e in traj], dtype=np.float32))
            batch_logits_list.append(np.stack([e.behaviour_logits for e in traj]))
            batch_vtarg_list.append(np.array([e.value_target for e in traj], dtype=np.float32))
            
            # 提取诊断字段
            batch_policy_ver_list.append(np.array([e.policy_version for e in traj], dtype=np.int32))
            batch_insert_step_list.append(np.array([e.insert_step for e in traj], dtype=np.int32))
            
            batch_done_list.append(float(done))
            batch_last_obs_list.append(last_obs)

        return (
            batch_obs_list,      # List[np.ndarray(T, D)]
            batch_act_list,
            batch_rew_list,
            batch_disc_list,
            batch_logp_list,
            batch_adv_list,
            batch_logits_list,
            batch_vtarg_list,
            np.array(batch_done_list, dtype=np.float32), # [B]
            np.stack(batch_last_obs_list),                # [B, D]
            batch_policy_ver_list,    # List[np.ndarray(T,)] - 策略版本
            batch_insert_step_list    # List[np.ndarray(T,)] - 插入步数
        )

# ================================================================
# 2. 经验回放与 Rollout
# ================================================================
class BaseWorkerActor:
    """rollout 和 eval worker 的共享逻辑。"""
    def __init__(self, infer, replay, wid, stats_actor, seed=SEED):
        self.infer = infer
        self.replay = replay
        self.stats_actor = stats_actor
        self.wid = wid
        
        # 设置每个worker的随机种子
        # 如果 wid 是字符串（如 "eval_0"），需要转换为整数
        if isinstance(wid, str):
            try:
                # 尝试从字符串中提取数字部分，如 "eval_0" -> 0
                wid_num = int(wid.split('_')[-1])
            except (ValueError, IndexError):
                # 如果无法提取，使用哈希值
                wid_num = hash(wid) % 10000
        else:
            wid_num = wid
            
        self.worker_seed = seed + wid_num * 1000
        random.seed(self.worker_seed)
        np.random.seed(self.worker_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.worker_seed)

        # 单任务设置：只初始化一个环境
        self.task_name = TASK_NAME  # 固定使用第一个（也是唯一的）任务
        print(f"BaseWorker {wid}: 正在初始化单任务 MetaWorld 环境: {self.task_name}")
        
        # MetaWorldWrapperDiscrete 可能不支持 seed 参数，需要检查其构造函数
        # 如果构造函数不支持 seed，我们需要在 reset 方法中设置
        try:
            # 尝试传入 seed 参数
            self.env = MetaWorldWrapperDiscrete(env_name=self.task_name, bins=N_ACTION_BINS, seed=self.worker_seed)
        except TypeError:
            # 如果构造函数不支持 seed 参数，创建一个没有 seed 的环境
            print(f"BaseWorker {wid}: MetaWorldWrapperDiscrete 不支持 seed 参数，将在 reset 时设置")
            self.env = MetaWorldWrapperDiscrete(env_name=self.task_name, bins=N_ACTION_BINS)
            # 存储种子，在第一次 reset 时使用
            self._pending_seed = self.worker_seed
        else:
            # 如果构造函数支持 seed 参数，清空 pending_seed
            self._pending_seed = None
            
        print(f"BaseWorker {wid}: 环境初始化完成。")

        self.task_description = "test: task_description"
        self.current_env_name = self.task_name
        self.episode_counter = 0  # 用于生成每个episode的唯一种子

    def _reset_and_select_env(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        """重置环境，支持传入特定种子"""
        # 单任务设置：直接重置当前环境
        # 使用基础种子 + worker_id * 1000 + episode_counter
        if seed is None:
            episode_seed = self.worker_seed + self.episode_counter * 10000
            self.episode_counter += 1
        else:
            episode_seed = seed
            
        # 如果环境在初始化时没有设置种子，在 reset 时设置
        if self._pending_seed is not None:
            # 第一次 reset 时使用 pending_seed
            obs, info = self.env.reset(seed=self._pending_seed)
            self._pending_seed = None  # 只在第一次使用
        else:
            obs, info = self.env.reset(seed=episode_seed)
            
        return obs, info


@ray.remote
class RolloutWorkerActor(BaseWorkerActor):
    def __init__(self, infer, replay, wid, stats_actor):
        # wid 应该是整数，但为了安全起见，确保它是整数
        if isinstance(wid, str) and wid.startswith("rollout_"):
            try:
                wid = int(wid.split('_')[1])
            except (ValueError, IndexError):
                pass
                
        super().__init__(infer, replay, wid, stats_actor)
        # 单任务设置：移除环境选择的历史记录
        self.local_buffer = []

    def run(self):
        try:
            debug_log(f"RolloutWorker {self.wid} run() 启动，等待环境重置")
            # 使用确定性种子
            obs, info = self._reset_and_select_env()
            reward_sum, time_start, step_count_total = 0.0, time.time(), 0
            while True:
                # 直接使用状态向量作为模型输入
                action_env, action_token, logits, value, logp_mu, policy_version = ray.get(self.infer.request.remote(obs, deterministic=False))

                # 修正: 传入 discrete token 给环境，因为 MetaWorldWrapperDiscrete.step 内部会进行从离散到连续的转换
                # 之前传入 action_env (已经转成连续值) 导致了双重转换，数值严重错误
                nxt, r, term, trunc, info = self.env.step(action_token)
                reward_sum += r
                chunk_reward = r * REWARD_SCALE
                step_count_total += 1
                done = term or trunc
                
                # 计算 discount
                step_discount = GAMMA * (0.0 if done else 1.0)

                self.local_buffer.append((obs, action_token, chunk_reward, logits, value, logp_mu, step_discount, policy_version))
                obs = nxt

                if done:
                    step_time = (time.time() - time_start) / max(step_count_total, 1)
                    success = float(info["success"])
                    self.stats_actor.add_episode_return.remote(
                        self.current_env_name,
                        reward_sum,
                        step_time,
                        step_count_total,
                        success,
                        actor_id=self.wid,
                        step_num=step_count_total,
                    )
                    reward_sum = 0.0
                    if self.local_buffer: 
                        bootstrap_val = 0.0  # episode 结束时 bootstrap value 为 0
                        self._process_traj(self.local_buffer, done=True, bootstrap_val=bootstrap_val, last_obs=obs)
                    self.local_buffer.clear()
                    # 使用确定性种子重置
                    obs, info = self._reset_and_select_env()
                    time_start, step_count_total = time.time(), 0
                elif len(self.local_buffer) == ROLLOUT_LOCAL_BUF + 1:
                    last_state, _, _, _, last_value, _, _, _ = self.local_buffer[-1]
                    last_obs = last_state
                    bootstrap_val = last_value  # 使用最后一个状态的 value 作为 bootstrap
                    self._process_traj(self.local_buffer[:-1], done=False, bootstrap_val=bootstrap_val, last_obs=last_obs)
                    self.local_buffer = [self.local_buffer[-1]]
        except Exception as e: 
            import traceback
            print(f"[ERROR] RolloutWorker {self.wid} run() 崩溃: {e}", flush=True)
            traceback.print_exc()
            raise

    def _process_traj(self, traj_segment, done: bool, bootstrap_val: float, last_obs: np.ndarray):
        rets, advs = [], []
        gae = 0.0
        for i in reversed(range(len(traj_segment))):
            _, _, r, _, v, _, _, _ = traj_segment[i]
            nv = bootstrap_val if i == len(traj_segment) - 1 else traj_segment[i+1][4]
            delta = r + GAMMA * nv - v
            gae = delta + GAMMA * LAMBDA * gae
            advs.append(gae)
            rets.append(gae + v)
        advs.reverse(); rets.reverse()
        advs_np = np.array(advs, dtype=np.float32)

        traj: List[Experience] = []
        for i, (s, a_token, r_val, logits, _, logp_mu, step_discount, policy_ver) in enumerate(traj_segment):
            traj.append(
                Experience(
                    obs=s,  # 现在是 numpy 数组
                    action_token=a_token.astype(np.int64),
                    advantage=float(advs_np[i]),
                    behaviour_logits=logits.astype(np.float32),
                    value_target=float(rets[i]),
                    reward=float(r_val),
                    discount=float(step_discount),
                    behaviour_logp=logp_mu.astype(np.float32),  # [ACTION_DIM]
                    policy_version=int(policy_ver),  # 新增：记录策略版本
                    # insert_step 将在 ReplayBuffer.add_trajectory 中自动填充
                    # episode_id 将在 ReplayBuffer.add_trajectory 中自动填充
                )
            )
        self.replay.add_trajectory.remote(traj, done, last_obs)

@ray.remote
class EvaluationWorkerActor(BaseWorkerActor):
    def __init__(self, infer, wid, stats_actor):
        # 确保 wid 是整数，eval_workers 创建时传入的是字符串 "eval_{i}"
        # 我们需要将字符串转换为整数用于种子计算
        if isinstance(wid, str) and wid.startswith("eval_"):
            try:
                # 提取数字部分，如 "eval_0" -> 0
                wid_num = int(wid.split('_')[1])
                # 使用提取的数字作为 wid 传递给父类
                super().__init__(infer, None, wid_num, stats_actor)
                # 但保留原始 wid 字符串用于标识
                self.original_wid = wid
            except (ValueError, IndexError):
                # 如果提取失败，使用哈希值
                wid_num = hash(wid) % 10000
                super().__init__(infer, None, wid_num, stats_actor)
                self.original_wid = wid
        else:
            super().__init__(infer, None, wid, stats_actor)
            self.original_wid = wid
            
        print(f"EvaluationWorker {self.original_wid}: 环境初始化完成。")

    def run(self):
        try:
            # 使用确定性种子
            debug_log(f"EvaluationWorker {self.original_wid} run() 启动，准备 reset 环境")
            obs, info = self._reset_and_select_env()
            while True:
                reward_sum, time_start, step_count_total, done = 0.0, time.time(), 0, False
                while not done:
                    # 直接使用状态向量作为模型输入
                    action_env, action_token, _, _, _, _ = ray.get(self.infer.request.remote(obs, deterministic=True))

                    # 修正: 传入 discrete token，避免双重转换
                    obs, r, term, trunc, info = self.env.step(action_token)
                    reward_sum += r
                    step_count_total += 1
                    done = term or trunc

                step_time = (time.time() - time_start) / max(step_count_total, 1)
                success = float(info["success"])
                self.stats_actor.add_episode_return.remote(
                    f"eval_{self.current_env_name}",
                    reward_sum,
                    step_time,
                    step_count_total,
                    success,
                    actor_id=self.original_wid,  # 使用原始字符串ID
                    step_num=step_count_total,
                )
                # 使用确定性种子重置
                obs, info = self._reset_and_select_env()
        except Exception as e: 
            import traceback
            print(f"[ERROR] EvaluationWorker {self.original_wid} run() 崩溃: {e}", flush=True)
            traceback.print_exc()
            raise
# ================================================================
# 3. 推理器 (InferenceActor)
# ================================================================
@ray.remote(num_gpus=1)
class InferenceActor(InferenceActorCom):
    def __init__(
        self, 
        actor_id, 
        stats_actor, 
        adv_struct_mode="none", 
        adv_weight_temp=1.0, 
        adv_weight_reg=0.0,
        # Part 3 参数（推理时通常不需要，但保持一致）
        adv_w_min=-1.0,
        adv_w_max=-1.0,
        adv_w_ent_reg=0.0,
        adv_w_ent_floor_frac=0.3,
        # Part 4 参数
        aux_adv_pair_mode="scalar",
        seed=SEED
    ):
        super().__init__()
        self.actor_id = actor_id
        
        # 设置推理器的随机种子
        self.inference_seed = seed + actor_id * 100
        random.seed(self.inference_seed)
        np.random.seed(self.inference_seed)
        torch.manual_seed(self.inference_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.inference_seed)
            torch.cuda.manual_seed_all(self.inference_seed)
        
        print(f"InferenceActor {actor_id}: 正在加载 MLP ActorCritic...")
        base_model = MLPActorCriticDiscrete(
            torch_dtype=TORCH_DTYPE,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            n_action_bins=N_ACTION_BINS
        )
        # Part 3: 用 wrapper 包裹（推理时不需要计算 adv weights，但保持结构一致）
        model_with_advstruct = ActorCriticWithAdvStruct(
            base_model=base_model,
            mode=adv_struct_mode,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            n_action_bins=N_ACTION_BINS,
            temperature=adv_weight_temp,
            reg_coef=0.0,  # 推理时不需要正则化
            # Part 3 参数（推理时不用，但保持一致）
            w_min=adv_w_min,
            w_max=adv_w_max,
            w_ent_reg=adv_w_ent_reg,
            w_ent_floor_frac=adv_w_ent_floor_frac
        )
        
        # Part 4: 再包一层 AuxAdvDecomposer（即使关闭也构造，保证 broadcast signature 一致）
        aux_adv = AuxAdvDecomposer(
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            n_action_bins=N_ACTION_BINS,
            emb_dim=AUX_ADV_EMB_DIM,
            hid=AUX_ADV_HID,
            pair_mode=aux_adv_pair_mode
        )
        self.model = MLPActorCriticWithAux(model_with_advstruct, aux_adv)
        self.model.cuda()
        self.model.eval()
        self.stats_actor = stats_actor

        self.batch_size = INFERENCE_BATCH
        self.timeout_sec = INFERENCE_TIMEOUT_MS / 1000.0
        self.requests, self.promises = [], []
        self.last_process_time = time.time()
        
        # ========== 新增：policy_version 跟踪 ==========
        self.policy_version = 0  # 当前策略版本号，每次接收新权重时 +1

        loop = asyncio.get_event_loop()
        self._bg_task = loop.create_task(self._loop())
        self._bg_task.add_done_callback(self._on_bg_task_done)
        print(f"InferenceActor {self.actor_id} 初始化于 GPU: {ray.get_gpu_ids()} (批次超时: {INFERENCE_TIMEOUT_MS}ms)")
        print(f"InferenceActor {self.actor_id} adv_struct_mode: {adv_struct_mode}")

    def get_model_keys(self):
        if self.model is None:
            print("模型尚未初始化。")
            return {}
        sd = self.model.state_dict()
        res = {k: float(v.abs().sum().item()) for k, v in sd.items()}
        return res

    def _on_bg_task_done(self, task: asyncio.Task):
        try:
            task.result()
        except Exception as e:
            import traceback
            print(f"[ERROR] InferenceActor {self.actor_id} 后台任务异常: {e}", flush=True)
            traceback.print_exc()

    async def request(self, obs: np.ndarray, deterministic: bool = False):
        """输入: numpy 数组状态向量，输出: 连续动作数组"""
        loop = asyncio.get_event_loop()
        fut = loop.create_future()
        self.requests.append((obs, deterministic))
        self.promises.append(fut)
        return await fut

    async def _loop(self):
        while True:
            should_process = self.requests and (
                len(self.requests) >= self.batch_size or
                time.time() - self.last_process_time > self.timeout_sec
            )
            if not should_process:
                await asyncio.sleep(0.0005)
                continue

            requests_to_process = self.requests
            promises_to_process = self.promises
            self.requests, self.promises = [], []
            self.last_process_time = time.time()

            obs_list = [r[0] for r in requests_to_process]
            deterministic_flags = [r[1] for r in requests_to_process]
            t_loop_start = time.time()
            try:
                # 将观测列表转换为批次输入
                inputs_batch = self.model.prepare_inputs_batch(obs_list)

                with torch.inference_mode():
                    # 前向传播获取 logits 和 value
                    action_logits, value = self.model(inputs_batch)

                    # 后处理以采样动作 tokens 和对应的离散动作
                    dist, action_tokens, discrete_actions = self.model.post_process(
                        action_logits, deterministic=deterministic_flags
                    )
                    
                    # 计算行为策略 log-prob
                    # ✅ 关键：保持 logp_mu 为 [B, ACTION_DIM]，不做 sum
                    # 原因：每个动作维度独立采样，保留维度信息可以：
                    #   1) 计算更精确的 ratio（逐维度）
                    #   2) 用于后续的诊断分析（per-dimension statistics）
                    #   3) 实验表明 sum 后效果会变差
                    logp_mu = dist.log_prob(action_tokens)  # [B, ACTION_DIM]
                    # if logp_mu.dim() > 1:
                    #     logp_mu = logp_mu.sum(dim=-1)      # (B,) - 不使用 sum！

                    # 将离散动作转换为连续动作（用于环境）
                    # MetaWorld 动作空间是4维连续动作，这里使用简单的线性映射
                    actions_env = []
                    for i in range(discrete_actions.shape[0]):
                        # 将每个维度的离散动作 [0, N_ACTION_BINS-1] 映射到连续动作 [-1, 1]
                        continuous_action = -1.0 + 2.0 * discrete_actions[i] / (N_ACTION_BINS - 1)
                        actions_env.append(continuous_action.astype(np.float32))

                    # 转换为numpy数组以便返回
                    actions_env = np.array(actions_env)
                    action_tokens = action_tokens.cpu().numpy()
                    logits = action_logits.cpu().numpy()
                    values = value.cpu().numpy()
                    logp_mu_np = logp_mu.cpu().numpy()

                # 获取当前 policy_version（所有请求使用同一个版本）
                current_policy_version = self.policy_version
                
                for i in range(len(promises_to_process)):
                    promises_to_process[i].set_result((
                        actions_env[i],           # 连续环境动作
                        action_tokens[i],         # 离散动作 token
                        logits[i],                # 对应的 logits
                        values[i],                # 价值估计
                        logp_mu_np[i],            # 行为策略 log-prob
                        current_policy_version    # 策略版本号
                    ))
                loop_duration = time.time() - t_loop_start
                self.stats_actor.add_timing_metric.remote("Inference/loop_time_s", loop_duration)
            except Exception as e:
                import traceback
                print(f"[ERROR] InferenceActor {self.actor_id} 批处理失败: {e}", flush=True)
                traceback.print_exc()
                for p in promises_to_process:
                    if not p.done():
                        p.set_exception(e)
                raise
    
    def receive_and_update_weights(self, group_name):
        """覆盖基类方法，在接收权重后增加 policy_version"""
        # 调用基类方法接收权重
        super().receive_and_update_weights(group_name)
        # 增加版本号
        self.policy_version += 1
        # 可选：打印日志
        if self.actor_id == 0:  # 只让第一个推理器打印，减少日志噪音
            print(f"InferenceActor {self.actor_id}: 已更新到 policy_version={self.policy_version}")


# ================================================================
# 4. 训练器 (TrainerActor)
# ================================================================
@ray.remote(num_gpus=1)
class TrainerActor(TrainerActorCom):
    def __init__(
        self, 
        rank, 
        world_size, 
        replay_buffer, 
        adv_struct_mode="none", 
        adv_weight_temp=1.0, 
        adv_weight_reg=0.0,
        # Part 3 参数
        adv_w_min=-1.0,
        adv_w_max=-1.0,
        adv_w_ent_reg=0.0,
        adv_w_ent_floor_frac=0.3,
        # 新增参数
        adv_struct_late_start_frac=0.0,
        adv_struct_alpha=1.0,
        adv_struct_lr_mult=1.0,
        # Part 4 参数
        aux_adv_mode="residual",
        aux_adv_target_mode="advantage",
        aux_adv_pair_mode="scalar",
        seed=SEED
    ):
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        self.replay_buffer = replay_buffer
        
        # Structured Advantage 参数
        self.adv_struct_mode = adv_struct_mode
        self.adv_weight_temp = adv_weight_temp
        self.adv_weight_reg = adv_weight_reg
        # Part 3 参数
        self.adv_w_min = adv_w_min
        self.adv_w_max = adv_w_max
        self.adv_w_ent_reg = adv_w_ent_reg
        self.adv_w_ent_floor_frac = adv_w_ent_floor_frac
        # 新增参数
        self.adv_struct_late_start_frac = adv_struct_late_start_frac
        self.adv_struct_alpha = adv_struct_alpha
        self.adv_struct_lr_mult = adv_struct_lr_mult
        self.adv_struct_enable_step = -1  # 将在setup中计算
        
        # Part 4 参数
        self.aux_adv_mode = aux_adv_mode
        self.aux_adv_target_mode = aux_adv_target_mode
        self.aux_adv_pair_mode = aux_adv_pair_mode
        
        # 设置训练器的随机种子（每个rank不同的种子）
        self.trainer_seed = seed + rank * 100
        random.seed(self.trainer_seed)
        np.random.seed(self.trainer_seed)
        torch.manual_seed(self.trainer_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.trainer_seed)
            torch.cuda.manual_seed_all(self.trainer_seed)
        self.diag_every = int(os.environ.get("DIAG_EVERY_STEPS", DIAG_EVERY_STEPS))
        
        self.model = None
        self.optimizer = None
        self.base_model = None
        self.data_dtype = None
        self.next_ready_batch: Optional[Tuple] = None
        self.data_fetching_task = None
        self.super_batch_size = TRAIN_BATCH_SIZE * ACCUMULATION_STEPS
        self.global_step = 0
        
        # ========== 新增：policy_version 跟踪和采样过滤参数 ==========
        self.policy_version = 0  # 与 InferenceActor 同步，每次广播权重后 +1
        self.replay_recent_frac = REPLAY_RECENT_FRAC  # 将在 main() 中设置
        self.replay_max_version_gap = REPLAY_MAX_VERSION_GAP  # 将在 main() 中设置

        print(f"TrainerActor Rank {self.rank} 初始化于 GPU: {ray.get_gpu_ids()}")
        print(f"TrainerActor Rank {self.rank} adv_struct_mode: {adv_struct_mode}, temp: {adv_weight_temp}, reg: {adv_weight_reg}")

    def get_model_keys(self):
        if self.model is None:
            print("模型尚未初始化。请先调用 setup_deepspeed_group()。")
            return {}
        module = self.model.module if hasattr(self.model, "module") else self.model
        sd = module.state_dict()
        res = {k: float(v.abs().sum().item()) for k, v in sd.items()}
        return res

    def get_parameter_counts(self):
        if self.base_model is None:
            return 0, 0
        n_total = sum(p.numel() for p in self.base_model.parameters())
        n_trainable = sum(p.numel() for p in self.base_model.parameters() if p.requires_grad)
        return n_total, n_trainable

    def get_node_ip(self):
        return ray.util.get_node_ip_address()
    
    def set_sampling_filters(self, replay_recent_frac: float, replay_max_version_gap: float):
        """设置采样过滤参数"""
        self.replay_recent_frac = replay_recent_frac
        self.replay_max_version_gap = replay_max_version_gap
        if self.rank == 0:
            print(f"Trainer {self.rank}: 设置采样过滤 - recent_frac={replay_recent_frac}, max_version_gap={replay_max_version_gap}")
    
    def broadcast_weights(self, group_name):
        """覆盖基类方法，在广播权重后增加 policy_version"""
        # 调用基类方法广播权重
        super().broadcast_weights(group_name)
        # 增加版本号（只有 rank 0 会广播权重）
        if self.rank == 0:
            self.policy_version += 1

    def setup_deepspeed_group(self, master_addr, master_port):
        print(f"Trainer {self.rank}: 开始设置 DeepSpeed 环境变量...")
        os.environ["RANK"] = str(self.rank)
        os.environ["WORLD_SIZE"] = str(self.world_size)
        os.environ["MASTER_ADDR"] = master_addr
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["LOCAL_RANK"] = "0"
        print(f"Trainer {self.rank}: 环境变量设置完成 - RANK={self.rank}, WORLD_SIZE={self.world_size}, MASTER_ADDR={master_addr}, MASTER_PORT={master_port}")

        print(f"[DS-setup][rank {self.rank}] before init_distributed (backend=nccl)")
        print(f"Trainer {self.rank}: 初始化分布式后端 (nccl)...")
        deepspeed.init_distributed(dist_backend="nccl")
        print(f"[DS-setup][rank {self.rank}] after init_distributed")
        print(f"Trainer {self.rank}: 分布式后端初始化完成")

        print(f"Trainer {self.rank}: 正在加载 MLP ActorCritic...")
        base_model = MLPActorCriticDiscrete(
            torch_dtype=TORCH_DTYPE,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            n_action_bins=N_ACTION_BINS
        )
        # 用 wrapper 包裹（Part 3: Structured Advantage）
        model_with_advstruct = ActorCriticWithAdvStruct(
            base_model=base_model,
            mode=self.adv_struct_mode,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            n_action_bins=N_ACTION_BINS,
            temperature=self.adv_weight_temp,
            reg_coef=self.adv_weight_reg,
            # Part 3 参数
            w_min=self.adv_w_min,
            w_max=self.adv_w_max,
            w_ent_reg=self.adv_w_ent_reg,
            w_ent_floor_frac=self.adv_w_ent_floor_frac
        )
        
        # Part 4: 再包一层 AuxAdvDecomposer（即使关闭也构造，保证 broadcast signature 一致）
        aux_adv = AuxAdvDecomposer(
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            n_action_bins=N_ACTION_BINS,
            emb_dim=AUX_ADV_EMB_DIM,
            hid=AUX_ADV_HID,
            pair_mode=self.aux_adv_pair_mode
        )
        model = MLPActorCriticWithAux(model_with_advstruct, aux_adv)
        
        self.base_model = model_with_advstruct  # 保留 base_model 的引用（用于训练时访问）
        print(f"Trainer {self.rank}: MLP ActorCritic 模型创建完成 (adv_struct_mode={self.adv_struct_mode}, aux_adv_enable={AUX_ADV_ENABLE})")

        # 计算 AdvStruct late-start enable step
        self.adv_struct_enable_step = int(self.adv_struct_late_start_frac * TRAIN_ITERS)
        print(f"Trainer {self.rank}: AdvStruct late-start enable_step={self.adv_struct_enable_step} (frac={self.adv_struct_late_start_frac})")

        # 参数分组
        print(f"Trainer {self.rank}: 获取参数分组...")
        param_groups = model.get_parameter_groups()  # 使用 MLPActorCriticWithAux 的方法
        print(f"Trainer {self.rank}: 找到 {len(param_groups)} 个参数组")
        
        optimizer_params = []
        for pg in param_groups:
            if pg["name"] == "policy":
                optimizer_params.append({"params": pg["params"], "name": pg["name"], "lr": POLICY_LR})
            elif pg["name"] == "value":
                optimizer_params.append({"params": pg["params"], "name": pg["name"], "lr": VALUE_LR})
            elif pg["name"] == "adv_weighting":
                # AdvantageWeighting 使用可配置的学习率倍数
                adv_lr = POLICY_LR * self.adv_struct_lr_mult
                optimizer_params.append({"params": pg["params"], "name": pg["name"], "lr": adv_lr})
                print(f"Trainer {self.rank}: 添加 adv_weighting 参数组 (lr={adv_lr}, lr_mult={self.adv_struct_lr_mult})")
            elif pg["name"] == "aux_adv":
                # AuxAdv 使用独立的学习率
                optimizer_params.append({"params": pg["params"], "name": pg["name"], "lr": AUX_ADV_LR})
                print(f"Trainer {self.rank}: 添加 aux_adv 参数组 (lr={AUX_ADV_LR})")
            else:
                # 未知参数组，使用默认学习率
                optimizer_params.append({"params": pg["params"], "name": pg["name"], "lr": POLICY_LR})
        
        print(f"Trainer {self.rank}: 参数分组和优化器参数准备完成 (总共 {len(optimizer_params)} 个组)")

        ds_config = {
            "train_micro_batch_size_per_gpu": TRAIN_BATCH_SIZE,
            "gradient_accumulation_steps": ACCUMULATION_STEPS,
            "optimizer": {"type": "AdamW", "params": {}},
            "bf16": {"enabled": False},  # MLP 模型使用 float32
            "zero_optimization": {
                "stage": 2, "allgather_partitions": True, "allgather_bucket_size": 5e8,
                "reduce_scatter": True, "reduce_bucket_size": 5e8, "overlap_comm": True,
                "contiguous_gradients": True
            },
            "gradient_clipping": 1.0,
        }
        print(f"Trainer {self.rank}: DeepSpeed 配置准备完成")

        self.data_dtype = torch.float32  # MLP 使用 float32

        print(f"[DS-setup][rank {self.rank}] before deepspeed.initialize (world_size={self.world_size}, rank={self.rank})")
        print(f"Trainer {self.rank}: 开始初始化 DeepSpeed...")
        try:
            # print(f"model: {model}")
            # print(f"ds_config: {ds_config}")
            # print(f"optimizer_params: {optimizer_params}")
            self.model, self.optimizer, _, _ = deepspeed.initialize(model=model, config=ds_config, model_parameters=optimizer_params)
            print(f"[DS-setup][rank {self.rank}] after deepspeed.initialize")
            print(f"TrainerActor Rank {self.rank}: DeepSpeed 训练组 (ZeRO-2) 初始化完成。")
        except Exception as e:
            print(f"Trainer {self.rank}: DeepSpeed 初始化失败: {e}")
            import traceback
            traceback.print_exc()
            raise

        self.data_fetching_task = asyncio.get_event_loop().create_task(self._data_fetching_loop())

        n_total = sum(p.numel() for p in model.parameters())
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"总参数量: {n_total:,}, 可训练参数量: {n_trainable:,}")

    async def save_agent(self, ckpt_dir: str, step: int):
        """
        只在 rank-0 上调用。调用 MLPActorCritic 内部的 save_model
        """
        os.makedirs(ckpt_dir, exist_ok=True)
        self.base_model.save_model(ckpt_dir, epoch=step)
        print(f"[Trainer {self.rank}] 已保存 checkpoint -> {ckpt_dir}/mlp_actor_critic_epoch_{step}.pt")
    
    async def dump_diagnostic_data(
        self,
        obs_sample: torch.Tensor,
        act_token_sample: torch.Tensor,
        logits_old_sample: torch.Tensor,
        policy_version_sample: torch.Tensor,
        insert_step_sample: torch.Tensor,
        dump_dir: str,
        step: int
    ):
        """
        导出用于绘制机制图的诊断数据
        
        Args:
            obs_sample: 观测样本 [N, state_dim]
            act_token_sample: 动作 token [N, action_dim]
            logits_old_sample: 旧策略 logits [N, action_dim, n_bins]
            policy_version_sample: 策略版本 [N]
            insert_step_sample: 插入步数 [N]
            dump_dir: 导出目录
            step: 当前训练步数
        """
        if self.rank != 0:  # 只在 rank 0 导出
            return
        
        os.makedirs(dump_dir, exist_ok=True)
        
        with torch.no_grad():
            # 前向传播获取当前策略的 logits
            action_logits, _ = self.model(obs_sample)
            
            # 计算 log-prob
            dist_old = torch.distributions.Categorical(logits=logits_old_sample)
            logp_old = dist_old.log_prob(act_token_sample)  # [N, action_dim]
            
            dist_new = torch.distributions.Categorical(logits=action_logits)
            logp_new = dist_new.log_prob(act_token_sample)  # [N, action_dim]
            
            # 计算 ratio
            ratio = torch.exp(logp_new - logp_old)  # [N, action_dim]
            logrho = logp_new - logp_old  # [N, action_dim]
            
            # 计算 staleness
            staleness_ver = self.policy_version - policy_version_sample.float()
            # ✅ 修正：使用相对 age
            age_steps = insert_step_sample.float().max() - insert_step_sample.float()
            
            # 转换为 numpy
            dump_data = {
                'logp_old': logp_old.cpu().numpy(),  # behavior policy log-prob
                'logp_new': logp_new.cpu().numpy(),  # current policy log-prob
                'ratio': ratio.cpu().numpy(),  # importance ratio
                'logrho': logrho.cpu().numpy(),  # log importance ratio
                'staleness_ver': staleness_ver.cpu().numpy(),  # version gap
                'age_steps': age_steps.cpu().numpy(),  # age in steps
                'policy_version': policy_version_sample.cpu().numpy(),
                'insert_step': insert_step_sample.cpu().numpy(),
                'current_policy_version': self.policy_version,
                'current_step': step,
            }
            
            # 保存为 npz 格式（便于 Python 读取）
            dump_path = os.path.join(dump_dir, f"diagnostic_step_{step}.npz")
            np.savez_compressed(dump_path, **dump_data)
            print(f"[Trainer {self.rank}] 已导出诊断数据 -> {dump_path} ({len(logp_old)} samples)")

    def _get_current_lr(self, current_step: int, peak_lr: float, warmup_steps: int, total_steps: int, start_step: int = 0) -> float:
        if current_step < start_step: return 0.0
        effective_step = current_step - start_step
        if effective_step < warmup_steps: return peak_lr * (effective_step / warmup_steps)
        progress = (effective_step - warmup_steps) / (total_steps - start_step - warmup_steps)
        progress = min(progress, 1.0)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return peak_lr * cosine_decay
    
    def _compute_diagnostic_metrics(
        self,
        ratio: torch.Tensor,  # [B, ACTION_DIM] or [B]
        advantage: torch.Tensor,  # [B]
        policy_version: torch.Tensor,  # [B]
        insert_step: torch.Tensor,  # [B]
        current_policy_version: int,
        current_step: int,
        clip_mode: str,
        clip_eps: float = 0.2,
        clip_params: Dict[str, Any] = None
    ) -> Dict[str, float]:
        """
        计算诊断指标：staleness、ratio 分布、ESS、PG Active/Dead、有效贡献等
        
        ✅ 离散 Token 下的 5 个必要条件（已实现）：
        1. behavior_logp 保存的是被执行 token 的 logprob（不是全 logits）
           - 实现位置：InferenceActor._loop() L986, dist.log_prob(action_tokens)
           - 形状：[B, ACTION_DIM]，每个维度是该 token 的 log-prob
        
        2. current_logp 也是对同一个 token 的 logprob（gather）
           - 实现位置：run_training_epoch() L1700, dist.log_prob(mini_act_token)
           - 与 behavior_logp 使用相同的 action_tokens
        
        3. ratio = exp(current_logp - behavior_logp) 得到的是 [B, ACTION_DIM] 标量
           - 实现位置：run_training_epoch() L1710
           - 每个元素表示该维度该 token 的重要性权重
        
        4. dead 的 A 用的是训练 loss 用的 A（normalized_adv）
           - 实现位置：本函数中，传入的 advantage 参数是 normalized_adv
           - ⚠️ 关键修正：L1716 必须传入 normalized_adv 而不是 mini_adv
        
        5. old/new 分桶用的是绝对 version gap 阈值，不是分位数
           - 实现位置：本函数中，NEW_THRESHOLD=2, OLD_THRESHOLD=10
           - 跨 run 可比，便于论文报告
        
        新增核心指标：
        - PG_Active_Frac / PG_Dead_Frac (hard clip) - 基于 normalized_adv
        - Outside_Clip_Frac (soft clip, 按 ratio)
        - Suppressed_Frac (soft clip, 按权重阈值 w < 1e-3)
        - U_Mean, U_P50/P90/P99, U_Max（贡献权重）
        - ESS_Eff, ESS_Eff_Norm（基于有效贡献的ESS）
        - 分桶指标：_Old / _New（基于绝对阈值）
        - NearZero_U_Frac (u < 1e-3)
        """
        with torch.no_grad():
            metrics = {}
            clip_params = clip_params or {}
            
            # ==================== 预处理 ====================
            # ratio 可能是 [B, ACTION_DIM]，需要展平
            ratio_flat = ratio.reshape(-1)
            
            # advantage 需要扩展到与 ratio_flat 相同的维度
            if ratio.dim() == 2:  # [B, ACTION_DIM]
                adv_expanded = advantage.unsqueeze(1).expand_as(ratio).reshape(-1)
            else:  # [B]
                adv_expanded = advantage
            
            # ==================== 3.1 Staleness（样本"新旧程度"）====================
            staleness_ver = current_policy_version - policy_version.float()  # Δv
            metrics['staleness_ver_mean'] = staleness_ver.mean().item()
            metrics['staleness_ver_p95'] = torch.quantile(staleness_ver, 0.95).item()
            
            # ✅ 修正：Age（步数差）- 使用 batch 内相对 age，避免单位不一致
            # 原因：current_step 是更新步数，insert_step 是插入计数器，单位不同
            # 相对 age：batch 中最新样本 - 当前样本的插入步数差
            age_steps = insert_step.float().max() - insert_step.float()
            metrics['age_steps_mean'] = age_steps.mean().item()
            metrics['age_steps_p95'] = torch.quantile(age_steps, 0.95).item() if age_steps.numel() > 0 else 0.0
            metrics['age_steps_max'] = age_steps.max().item()  # batch 内最老的样本
            
            # ✅ 修正：分桶使用绝对阈值（跨 run 可比，便于论文报告）
            # 根据实际量级调整：Δv 在 1e4-2e4 范围
            NEW_THRESHOLD = 500   # Δv <= 500 视为 "新鲜"
            OLD_THRESHOLD = 10000  # Δv >= 10000 视为 "陈旧"
            
            new_mask_batch = staleness_ver <= NEW_THRESHOLD  # [B]
            old_mask_batch = staleness_ver >= OLD_THRESHOLD  # [B]
            
            # 扩展到与 ratio_flat 相同的维度
            if ratio.dim() == 2:
                new_mask = new_mask_batch.unsqueeze(1).expand_as(ratio).reshape(-1)
                old_mask = old_mask_batch.unsqueeze(1).expand_as(ratio).reshape(-1)
            else:
                new_mask = new_mask_batch
                old_mask = old_mask_batch
            
            # ==================== A. 分桶组成（Bucket Composition）====================
            # A1) 绝对分桶占比
            metrics['staleness_old_frac_abs'] = old_mask_batch.float().mean().item()
            metrics['staleness_new_frac_abs'] = new_mask_batch.float().mean().item()
            
            # A2) 旧桶内的陈旧度分布
            if old_mask_batch.any():
                old_gaps = staleness_ver[old_mask_batch]
                metrics['staleness_old_gap_mean_abs'] = old_gaps.mean().item()
                metrics['staleness_old_gap_p95_abs'] = torch.quantile(old_gaps, 0.95).item()
            else:
                metrics['staleness_old_gap_mean_abs'] = 0.0
                metrics['staleness_old_gap_p95_abs'] = 0.0
            
            # ==================== B. 相对陈旧度（Relative Staleness）====================
            # B1) 相对陈旧度：Δv / max(v_current, 1)
            staleness_ratio = staleness_ver / max(current_policy_version, 1)
            metrics['staleness_ratio_mean'] = staleness_ratio.mean().item()
            metrics['staleness_ratio_p95'] = torch.quantile(staleness_ratio, 0.95).item()
            
            # B2) 相对阈值分桶（更稳定，跨算法可比）
            NEW_RATIO_THRESHOLD = 0.05   # 落后 <= 5%
            OLD_RATIO_THRESHOLD = 0.5    # 落后 >= 50%
            
            new_mask_ratio_batch = staleness_ratio <= NEW_RATIO_THRESHOLD
            old_mask_ratio_batch = staleness_ratio >= OLD_RATIO_THRESHOLD
            
            # 扩展到与 ratio_flat 相同的维度
            if ratio.dim() == 2:
                new_mask_ratio = new_mask_ratio_batch.unsqueeze(1).expand_as(ratio).reshape(-1)
                old_mask_ratio = old_mask_ratio_batch.unsqueeze(1).expand_as(ratio).reshape(-1)
            else:
                new_mask_ratio = new_mask_ratio_batch
                old_mask_ratio = old_mask_ratio_batch
            
            metrics['staleness_old_frac_ratio'] = old_mask_ratio_batch.float().mean().item()
            metrics['staleness_new_frac_ratio'] = new_mask_ratio_batch.float().mean().item()
            
            # ==================== 3.2 Ratio / log-ratio 分布（核心诊断）====================
            metrics['rho_mean'] = ratio_flat.mean().item()
            metrics['rho_p50'] = torch.median(ratio_flat).item()
            metrics['rho_p90'] = torch.quantile(ratio_flat, 0.90).item()
            metrics['rho_p99'] = torch.quantile(ratio_flat, 0.99).item()
            metrics['rho_max'] = ratio_flat.max().item()
            
            # log-ratio
            logrho = torch.log(ratio_flat.clamp(min=1e-8))
            metrics['logrho_mean'] = logrho.mean().item()
            metrics['abs_logrho_p95'] = torch.quantile(torch.abs(logrho), 0.95).item()
            
            # ==================== 新增指标 1: PG_Active_Frac / PG_Dead_Frac (hard clip) ====================
            # 或 Suppressed_Frac (soft clip)
            
            if clip_mode == "clip":  # Hard clip (PPO)
                # Dead gradient: (A > 0 and ρ > 1+ε) or (A < 0 and ρ < 1-ε)
                dead_mask = ((adv_expanded > 0) & (ratio_flat > (1 + clip_eps))) | \
                           ((adv_expanded < 0) & (ratio_flat < (1 - clip_eps)))
                
                metrics['pg_dead_frac'] = dead_mask.float().mean().item()
                metrics['pg_active_frac'] = 1.0 - metrics['pg_dead_frac']
                
                # D2) 分桶统计（绝对阈值） - hard clip 核心机制证据
                if new_mask.any():
                        metrics['pg_dead_frac_new'] = dead_mask[new_mask].float().mean().item()
                        metrics['pg_active_frac_new'] = 1.0 - metrics['pg_dead_frac_new']
                if old_mask.any():
                    metrics['pg_dead_frac_old'] = dead_mask[old_mask].float().mean().item()
                    metrics['pg_active_frac_old'] = 1.0 - metrics['pg_dead_frac_old']
                
                # D2) 分桶统计（相对阈值）
                if new_mask_ratio.any():
                    metrics['pg_dead_frac_new_ratio'] = dead_mask[new_mask_ratio].float().mean().item()
                    metrics['pg_active_frac_new_ratio'] = 1.0 - metrics['pg_dead_frac_new_ratio']
                if old_mask_ratio.any():
                    metrics['pg_dead_frac_old_ratio'] = dead_mask[old_mask_ratio].float().mean().item()
                    metrics['pg_active_frac_old_ratio'] = 1.0 - metrics['pg_dead_frac_old_ratio']
                
            else:  # Soft clip 或其他非硬裁剪模式
                # ✅ 修正：Soft clip 应该用权重阈值定义 suppressed
                # 但同时保留 outside_clip 作为辅助指标
                outside_clip = (ratio_flat < (1 - clip_eps)) | (ratio_flat > (1 + clip_eps))
                metrics['outside_clip_frac'] = outside_clip.float().mean().item()  # 重命名以区分
                
                # 分桶统计（outside_clip）
                if new_mask.any():
                    metrics['outside_clip_frac_new'] = outside_clip[new_mask].float().mean().item()
                if old_mask.any():
                    metrics['outside_clip_frac_old'] = outside_clip[old_mask].float().mean().item()
            
            # ==================== 新增指标 2: 贡献权重 U（统一定义）====================
            # U = 有效贡献强度
            
            if clip_mode == "clip":  # Hard clip
                # u_hard = ρ * (1 - dead)
                # dead 样本的贡献直接置 0
                u = ratio_flat * (~dead_mask).float()
            else:  # Soft clip
                # u_soft = w(ρ) * ρ
                # 需要计算 soft clip 的权重 w(ρ)
                
                if clip_mode in ("soft_clip", "soft_clip_alpha-1", "soft_clip_alpha-2"):
                    # w = (1/max(ρ, 1/ρ))^alpha ，并引入动态 alpha: alpha*(1+sigmoid(-A))
                    if clip_mode == "soft_clip_alpha-1":
                        base_alpha = 1.0
                    elif clip_mode == "soft_clip_alpha-2":
                        base_alpha = 2.0
                    else:
                        base_alpha = float(clip_params.get("soft_clip_alpha", 1.0))
                    alpha_tensor = base_alpha * (1 + torch.sigmoid(-adv_expanded))
                    diff = torch.maximum(ratio_flat, 1.0 / ratio_flat.clamp(min=1e-8))
                    w_soft = (1.0 / diff) ** alpha_tensor
                    u = w_soft * ratio_flat
                
                elif clip_mode in ("log_gauss_clip",):
                    # w = exp(-0.5 * (log(r+eps)/sigma)^2)
                    eps = 1e-9
                    sigma = float(clip_params.get("sigma", 1))
                    r = ratio_flat.clamp_min(eps).detach()
                    w_gauss = torch.exp(-0.5 * (torch.log(r) / sigma) ** 2)
                    w = w_gauss
                    u = w_gauss * r
                    
                elif clip_mode in ("sapo_soft_clip", "sapo", "sapo_gate"):
                    # w = gate(ρ) = (4/τ) * sigmoid(τ*(ρ-1))
                    tau_pos = float(clip_params.get("tau_pos", 1.0))
                    tau_neg = float(clip_params.get("tau_neg", 2.0))
                    # 与训练一致的（可选）clamp：尽量宽松
                    ratio_min = float(clip_params.get("ratio_min", 1e-8))
                    ratio_max = float(clip_params.get("ratio_max", 1e8))
                    r = ratio_flat.clamp(ratio_min, ratio_max)
                    # 根据 advantage 符号选择 tau
                    tau = torch.where(adv_expanded > 0, 
                                     torch.full_like(ratio_flat, tau_pos),
                                     torch.full_like(ratio_flat, tau_neg))
                    x = tau * (r - 1.0)
                    p = torch.sigmoid(x)
                    gate = p * (4.0 / tau)
                    # ✅ SAPO 的有效梯度权重：w(r) = 4 p (1-p)
                    w_sapo = 4.0 * p * (1.0 - p)
                    w = w_sapo
                    u = w_sapo * r
                    
                else:
                    # 其他模式：直接使用 ρ 作为权重
                    u = ratio_flat
            
            # U 的统计量
            metrics['u_mean'] = u.mean().item()
            metrics['u_p50'] = torch.median(u).item()
            metrics['u_p90'] = torch.quantile(u, 0.90).item()
            metrics['u_p99'] = torch.quantile(u, 0.99).item()
            metrics['u_max'] = u.max().item()
            
            # 分桶统计
            if new_mask.any():
                u_new = u[new_mask]
                metrics['u_mean_new'] = u_new.mean().item()
                metrics['u_p90_new'] = torch.quantile(u_new, 0.90).item()
            if old_mask.any():
                u_old = u[old_mask]
                metrics['u_mean_old'] = u_old.mean().item()
                metrics['u_p90_old'] = torch.quantile(u_old, 0.90).item()
            
            # ✅ 新增：基于权重阈值的 suppressed_frac（仅 soft clip）
            if clip_mode != "clip":
                # 计算权重 w（从 u 反推）
                if clip_mode in ("soft_clip", "soft_clip_alpha-1", "soft_clip_alpha-2"):
                    w = u / ratio_flat.clamp(min=1e-8)
                elif clip_mode in ("sapo_soft_clip", "sapo", "sapo_gate"):
                    w = u / ratio_flat.clamp(min=1e-8)
                else:
                    w = u / ratio_flat.clamp(min=1e-8)
                
                # suppressed：权重被显著抑制（< 某阈值）
                w_threshold = 1e-3  # 权重 < 1e-3 视为被抑制
                suppressed_mask = w < w_threshold
                metrics['suppressed_frac'] = suppressed_mask.float().mean().item()
                
                # 分桶统计
                if new_mask.any():
                    metrics['suppressed_frac_new'] = suppressed_mask[new_mask].float().mean().item()
                if old_mask.any():
                    metrics['suppressed_frac_old'] = suppressed_mask[old_mask].float().mean().item()
            
            # ==================== 新增指标 3: ESS_Eff（基于有效贡献的ESS）====================
            u_sum = u.sum()
            u_sq_sum = (u * u).sum()
            ess_eff = (u_sum * u_sum) / (u_sq_sum + 1e-12)
            metrics['ess_eff'] = ess_eff.item()
            metrics['ess_eff_norm'] = (ess_eff / u.numel()).item()
            
            # 分桶统计（绝对阈值）
            if new_mask.any():
                u_new = u[new_mask]
                u_new_sum = u_new.sum()
                u_new_sq_sum = (u_new * u_new).sum()
                ess_eff_new = (u_new_sum * u_new_sum) / (u_new_sq_sum + 1e-12)
                metrics['ess_eff_norm_new'] = (ess_eff_new / u_new.numel()).item()
                metrics['ess_eff_norm_new_abs'] = (ess_eff_new / u_new.numel()).item()  # 保持命名一致性
            if old_mask.any():
                u_old = u[old_mask]
                u_old_sum = u_old.sum()
                u_old_sq_sum = (u_old * u_old).sum()
                ess_eff_old = (u_old_sum * u_old_sum) / (u_old_sq_sum + 1e-12)
                metrics['ess_eff_norm_old'] = (ess_eff_old / u_old.numel()).item()
                metrics['ess_eff_norm_old_abs'] = (ess_eff_old / u_old.numel()).item()  # E1) 旧桶ESS
            
            # E1) 基于相对阈值的分桶 ESS
            if new_mask_ratio.any():
                u_new_ratio = u[new_mask_ratio]
                u_new_ratio_sum = u_new_ratio.sum()
                u_new_ratio_sq_sum = (u_new_ratio * u_new_ratio).sum()
                ess_eff_new_ratio = (u_new_ratio_sum * u_new_ratio_sum) / (u_new_ratio_sq_sum + 1e-12)
                metrics['ess_eff_norm_new_ratio'] = (ess_eff_new_ratio / u_new_ratio.numel()).item()
            
            if old_mask_ratio.any():
                u_old_ratio = u[old_mask_ratio]
                u_old_ratio_sum = u_old_ratio.sum()
                u_old_ratio_sq_sum = (u_old_ratio * u_old_ratio).sum()
                ess_eff_old_ratio = (u_old_ratio_sum * u_old_ratio_sum) / (u_old_ratio_sq_sum + 1e-12)
                metrics['ess_eff_norm_old_ratio'] = (ess_eff_old_ratio / u_old_ratio.numel()).item()
            
            # ==================== 新增指标 4: NearZero_U_Frac ====================
            # 几乎没贡献的样本比例
            near_zero_threshold = 1e-3
            near_zero_mask = u < near_zero_threshold
            metrics['nearzero_u_frac'] = near_zero_mask.float().mean().item()
            
            # D1) 分桶统计（绝对阈值） - 核心机制证据
            if new_mask.any():
                metrics['nearzero_u_frac_new'] = near_zero_mask[new_mask].float().mean().item()
            if old_mask.any():
                metrics['nearzero_u_frac_old'] = near_zero_mask[old_mask].float().mean().item()
            
            # D1) 分桶统计（相对阈值）
            if new_mask_ratio.any():
                metrics['nearzero_u_frac_new_ratio'] = near_zero_mask[new_mask_ratio].float().mean().item()
            if old_mask_ratio.any():
                metrics['nearzero_u_frac_old_ratio'] = near_zero_mask[old_mask_ratio].float().mean().item()
            
            # ==================== 新增指标 5: WeightShare（数据贡献占比）====================
            # 计算不同 staleness 桶的有效贡献占比
            # WeightShareOld = sum(u_old) / sum(u_all)
            # 这个指标可以直观地看出"旧数据"对梯度更新的实际贡献比例
            u_sum_all = u.sum()
            if old_mask.any() and u_sum_all > 0:
                u_sum_old = u[old_mask].sum()
                metrics['weight_share_old'] = (u_sum_old / u_sum_all).item()
            else:
                metrics['weight_share_old'] = 0.0
            
            if new_mask.any() and u_sum_all > 0:
                u_sum_new = u[new_mask].sum()
                metrics['weight_share_new'] = (u_sum_new / u_sum_all).item()
            else:
                metrics['weight_share_new'] = 0.0
            
            # ==================== C. 旧数据贡献占比（OldUShare - 核心机制证据）====================
            # C1) 基于绝对阈值的贡献占比
            if old_mask.any() and u_sum_all > 0:
                metrics['contribution_old_u_share'] = (u[old_mask].sum() / u_sum_all).item()
            else:
                metrics['contribution_old_u_share'] = 0.0
            
            if new_mask.any() and u_sum_all > 0:
                metrics['contribution_new_u_share'] = (u[new_mask].sum() / u_sum_all).item()
            else:
                metrics['contribution_new_u_share'] = 0.0
            
            # C2) 基于相对阈值的贡献占比（更稳定）
            if old_mask_ratio.any() and u_sum_all > 0:
                metrics['contribution_old_u_share_ratio'] = (u[old_mask_ratio].sum() / u_sum_all).item()
            else:
                metrics['contribution_old_u_share_ratio'] = 0.0
            
            if new_mask_ratio.any() and u_sum_all > 0:
                metrics['contribution_new_u_share_ratio'] = (u[new_mask_ratio].sum() / u_sum_all).item()
            else:
                metrics['contribution_new_u_share_ratio'] = 0.0
            
            # C3) 基于 |u*A| 的贡献占比（更贴近实际梯度贡献）
            # OldUShare_AbsGradProxy：用 advantage 做代理，反映"对 policy gradient 的实际贡献"
            # 原因：哪怕 u 不小，如果 A 很小，它对更新也没贡献
            u_grad_proxy = torch.abs(u * adv_expanded)  # |u * A|
            u_grad_sum_all = u_grad_proxy.sum()
            
            # 绝对阈值版本
            if old_mask.any() and u_grad_sum_all > 0:
                metrics['contribution_old_u_share_abs_grad_proxy'] = (u_grad_proxy[old_mask].sum() / u_grad_sum_all).item()
            else:
                metrics['contribution_old_u_share_abs_grad_proxy'] = 0.0
            
            if new_mask.any() and u_grad_sum_all > 0:
                metrics['contribution_new_u_share_abs_grad_proxy'] = (u_grad_proxy[new_mask].sum() / u_grad_sum_all).item()
            else:
                metrics['contribution_new_u_share_abs_grad_proxy'] = 0.0
            
            # 相对阈值版本
            if old_mask_ratio.any() and u_grad_sum_all > 0:
                metrics['contribution_old_u_share_abs_grad_proxy_ratio'] = (u_grad_proxy[old_mask_ratio].sum() / u_grad_sum_all).item()
            else:
                metrics['contribution_old_u_share_abs_grad_proxy_ratio'] = 0.0
            
            if new_mask_ratio.any() and u_grad_sum_all > 0:
                metrics['contribution_new_u_share_abs_grad_proxy_ratio'] = (u_grad_proxy[new_mask_ratio].sum() / u_grad_sum_all).item()
            else:
                metrics['contribution_new_u_share_abs_grad_proxy_ratio'] = 0.0
            
            # ==================== 保留原有指标：clip_frac（向后兼容）====================
            clip_mask = (ratio_flat < (1 - clip_eps)) | (ratio_flat > (1 + clip_eps))
            metrics['clip_frac'] = clip_mask.float().mean().item()
            
            if new_mask.any():
                metrics['clip_frac_new'] = clip_mask[new_mask].float().mean().item()
            if old_mask.any():
                metrics['clip_frac_old'] = clip_mask[old_mask].float().mean().item()
            
            # ==================== 保留原有指标：基础 ESS（向后兼容）====================
            w = ratio_flat
            w_sum = w.sum()
            w_sq_sum = (w * w).sum()
            ess = (w_sum * w_sum) / (w_sq_sum + 1e-8)
            metrics['ess'] = ess.item()
            metrics['ess_norm'] = (ess / w.numel()).item()
            
            # ==================== B1) TailContribution: top 1% |logρ| 样本贡献占比 ====================
            logrho_abs = torch.abs(logrho)
            top_1pct_count = max(1, int(0.01 * logrho_abs.numel()))
            logrho_abs_sorted, _ = torch.sort(logrho_abs.view(-1), descending=True)
            top_1pct_sum = logrho_abs_sorted[:top_1pct_count].sum()
            total_sum = logrho_abs.sum()
            tail_contribution = (top_1pct_sum / (total_sum + 1e-8)).item()
            metrics['tail_contribution'] = tail_contribution
            
            return metrics

    async def _data_fetching_loop(self):
        print(f"Trainer {self.rank}: 后台数据准备循环已启动 (超级批次大小: {self.super_batch_size})。")
        while True:
            try:
                if self.next_ready_batch is not None:
                    await asyncio.sleep(0.1)
                    continue

                while await self.replay_buffer.size.remote() < self.super_batch_size:
                    print(f"Trainer {self.rank} (BG): 等待 ReplayBuffer 填充至 {self.super_batch_size}...")
                    await asyncio.sleep(3)
                # time.sleep(0.4)  # 模拟处理v-trace的耗时
                t_sample_start = time.time()
                # 精确采样模式：告诉 Buffer 我们至少需要 super_batch_size 这么多步数
                # ReplayBuffer 会自动凑够轨迹来满足这个要求。
                # 传递采样过滤参数
                (obs_seq_list, act_seq_list, rew_seq_list, disc_seq_list, logp_seq_list, 
                 adv_seq_list, logits_seq_list, vtarg_seq_list, done_seq, last_obs_seq,
                 policy_ver_list, insert_step_list) = \
                    await self.replay_buffer.sample_sequences.remote(
                        self.super_batch_size,
                        replay_recent_frac=self.replay_recent_frac,
                        replay_max_version_gap=self.replay_max_version_gap,
                        current_policy_version=self.policy_version
                    )
                sample_time = time.time() - t_sample_start

                t_prep_start = time.time()
                
                # 1. Flatten for GAE PPO (Compatibility Mode)
                # 直接将所有轨迹拼接起来，形成一个巨大的散乱 batch
                obs_flat = np.concatenate(obs_seq_list, axis=0)
                act_flat = np.concatenate(act_seq_list, axis=0)
                adv_flat = np.concatenate(adv_seq_list, axis=0)
                logits_flat = np.concatenate(logits_seq_list, axis=0)
                vtarg_flat = np.concatenate(vtarg_seq_list, axis=0)
                # 诊断字段
                policy_ver_flat = np.concatenate(policy_ver_list, axis=0)
                insert_step_flat = np.concatenate(insert_step_list, axis=0)

                device = next(self.model.parameters()).device
                
                # Flat tensors for current PPO
                obs_t = torch.tensor(obs_flat, dtype=torch.float32, device=device)
                act_token_t = torch.tensor(act_flat, dtype=torch.long, device=device)
                adv_t = torch.tensor(adv_flat, dtype=torch.float32, device=device)
                logits_old_t = torch.tensor(logits_flat, dtype=torch.float32, device=device)
                v_targ_t = torch.tensor(vtarg_flat, dtype=torch.float32, device=device)
                
                # 2. Sequence Tensors for V-trace (Future)
                # 目前先不处理 Padding/Stacking，因为还没用到 V-trace。
                # 如果需要用，可以在这里做 Pad + Stack，或者留给训练循环做。
                # 为了避免不必要的开销，我们暂时只保留引用。
                
                prep_time = time.time() - t_prep_start

                # 将诊断字段转为 tensor
                policy_ver_t = torch.tensor(policy_ver_flat, dtype=torch.int32, device=device)
                insert_step_t = torch.tensor(insert_step_flat, dtype=torch.int32, device=device)
                
                self.next_ready_batch = {
                    'obs': obs_t,
                    'act_token': act_token_t,
                    'advantage': adv_t,
                    'logits_old': logits_old_t,
                    'value_target': v_targ_t,
                    
                    # ========== 新增：诊断字段 ==========
                    'policy_version': policy_ver_t,  # 行为策略版本
                    'insert_step': insert_step_t,    # 插入步数（用于计算 age）
                    
                    # 暂存原始列表供未来扩展
                    'obs_seq_list': obs_seq_list,
                    'act_seq_list': act_seq_list,
                    'rew_seq_list': rew_seq_list,
                    # ... 其他字段暂时不需要，等做 V-trace 时再加
                    
                    'sample_time': sample_time,
                    'prep_time': prep_time
                }

            except Exception as e:
                print(f"Trainer {self.rank}: 数据采样失败: {e}。将在3秒后重试。")
                await asyncio.sleep(3)
                import traceback
                traceback.print_exc()

    async def run_training_epoch(self) -> Tuple[float, float, float, float, float, Dict[str, float], int, float, float, float, Dict[str, float]]:
        if self.next_ready_batch is None:
            print(f"Trainer {self.rank}: 等待超级批次...")
            while self.next_ready_batch is None:
                await asyncio.sleep(0.02)
            print(f"Trainer {self.rank}: 数据已收到，开始训练。")

        current_lrs = {}
        value_lr = self._get_current_lr(self.global_step, VALUE_LR, VALUE_WARMUP_STEPS, TRAIN_ITERS)
        policy_lr = self._get_current_lr(self.global_step, POLICY_LR, POLICY_WARMUP_STEPS, TRAIN_ITERS, start_step=POLICY_TRAIN_START_STEP)
        diag_eps = float(CLIP_PARAMS.get("clip_eps", CLIP_EPS)) if CLIP_PARAMS else CLIP_EPS
        diag_outside_clip_ratio = None
        diag_dead_grad_ratio = None
        diag_ess_norm = None
        diag_image = None
        diag_image_corr = None
        diag_every = self.diag_every
        do_diag = False
        
        # ========== 数据导出标志 ==========
        should_dump = (self.global_step % DUMP_INTERVAL == 0) and (self.global_step > 0)
        dump_sample_data = None

        for param_group in self.optimizer.param_groups:
            if param_group['name'] == 'value':
                param_group['lr'] = value_lr
                current_lrs['value'] = value_lr
            elif param_group['name'] == 'policy':
                param_group['lr'] = policy_lr
                current_lrs['policy'] = policy_lr
            elif param_group['name'] == 'adv_weighting':
                # AdvantageWeighting 使用固定的更大学习率
                adv_lr = POLICY_LR * 10.0
                param_group['lr'] = adv_lr
                current_lrs['adv_weighting'] = adv_lr
            elif param_group['name'] == 'aux_adv':
                # AuxAdv 使用固定的独立学习率（如果未启用则设为 0）
                param_group['lr'] = AUX_ADV_LR if AUX_ADV_ENABLE else 0.0
                current_lrs['aux_adv'] = param_group['lr']

        current_batch = self.next_ready_batch
        self.next_ready_batch = None

        obs_t = current_batch['obs']
        act_token_t = current_batch['act_token']
        adv_t = current_batch['advantage']
        logits_old_t = current_batch['logits_old']
        v_targ_t = current_batch['value_target']
        policy_sample_time = current_batch['sample_time']
        policy_prep_time = current_batch['prep_time']
        # ========== 新增：诊断字段 ==========
        policy_version_t = current_batch['policy_version']
        insert_step_t = current_batch['insert_step']

        # =================================================================
        # 关键修正: 对 Flatten 后的序列数据进行 Shuffle
        # 现在的 obs_t 等数据是按轨迹顺序排列的 (Traj1_Step1, Traj1_Step2...)
        # 直接切片做 Mini-batch 会导致严重的数据相关性，破坏 SGD 的 IID 假设。
        # =================================================================
        current_batch_size = obs_t.shape[0]
        # 使用固定的随机种子进行shuffle以确保可复现性
        generator = torch.Generator(device=obs_t.device)
        generator.manual_seed(self.trainer_seed + self.global_step * 1000)
        indices = torch.randperm(current_batch_size, device=obs_t.device, generator=generator)
        
        obs_t = obs_t[indices]
        act_token_t = act_token_t[indices]
        adv_t = adv_t[indices]
        logits_old_t = logits_old_t[indices]
        v_targ_t = v_targ_t[indices]
        # 诊断字段也需要 shuffle
        policy_version_t = policy_version_t[indices]
        insert_step_t = insert_step_t[indices]
        
        # ========== 采样数据用于导出（如果需要）==========
        if should_dump and self.rank == 0:
            num_samples_to_dump = min(DUMP_NUM_SAMPLES, current_batch_size)
            dump_sample_data = {
                'obs': obs_t[:num_samples_to_dump].clone(),
                'act_token': act_token_t[:num_samples_to_dump].clone(),
                'logits_old': logits_old_t[:num_samples_to_dump].clone(),
                'policy_version': policy_version_t[:num_samples_to_dump].clone(),
                'insert_step': insert_step_t[:num_samples_to_dump].clone(),
            }

        # 修正std 归一化（消融1）
        local_sum = adv_t.sum()
        local_sq_sum = (adv_t * adv_t).sum()
        local_count = torch.tensor([adv_t.numel()], device=adv_t.device, dtype=torch.float32)

        distributed.all_reduce(local_sum, op=distributed.ReduceOp.SUM)
        distributed.all_reduce(local_sq_sum, op=distributed.ReduceOp.SUM)
        distributed.all_reduce(local_count, op=distributed.ReduceOp.SUM)

        global_mean = local_sum / torch.clamp(local_count, min=1.0)
        global_var = torch.clamp(local_sq_sum / torch.clamp(local_count, min=1.0) - global_mean * global_mean, min=1e-12)
        global_std = torch.sqrt(global_var)

        epoch_losses, epoch_p_losses, epoch_v_losses, epoch_e_losses, epoch_kl_losses = [], [], [], [], []
        epoch_ent, epoch_kl_divs, epoch_clip_ratios = [], [], []
        
        # Part 4: Aux metrics
        epoch_aux_mse, epoch_aux_corr = [], []
        epoch_aux_pair_abs_share, epoch_aux_pair_abs_mean, epoch_aux_uni_abs_mean = [], [], []
        epoch_aux_delta_corr, epoch_aux_r_squared = [], []  # B2) Delta Corr & R²
        epoch_aux_delta_r_squared = []  # B2) Explained Variance Gain
        epoch_aux_topk_pair_share = []  # B2) TopK pair share (稀疏性/集中度)
        epoch_aux_pair_high_adv, epoch_aux_pair_low_adv = [], []  # B2) 成功/关键状态 vs 失败状态的 pair 强度
        
        # ========== 新增：诊断指标存储 ==========
        diagnostic_metrics = {}
        # ========== 新增：Structured Advantage 诊断 ==========
        adv_struct_losses = []
        adv_w_entropies = []
        adv_w_stds = []
        adv_w_maxs = []
        # Part 3: 新增诊断指标
        adv_w_corr_abslogrho_list = []  # corr(w, |logρ|)
        adv_w_weighted_abslogrho_list = []  # mean(w * |logρ|)
        abslogrho_mean_list = []  # mean(|logρ|)
        abslogrho_perdim_lists = [[] for _ in range(ACTION_DIM)]  # per-dim |logρ| mean
        adv_w_ent_violation_list = []  # 熵违反量
        adv_w_ent_pen_list = []  # 熵 penalty

        # Update based on actual batch size (which may vary slightly due to trajectory lengths)
        current_batch_size = obs_t.shape[0]
        
        # 强制固定 update 次数，防止多卡死锁
        # 我们在采样时已经多采了数据，所以这里 current_batch_size 应该总是 > super_batch_size
        num_updates_in_epoch = ACCUMULATION_STEPS
        
        if current_batch_size < self.super_batch_size:
            print(f"[Warning] Rank {self.rank}: 数据不足! {current_batch_size} < {self.super_batch_size}。这将导致死锁风险。")

        t_policy_train_start = time.time()

        for i in range(num_updates_in_epoch):
            start = i * TRAIN_BATCH_SIZE; end = start + TRAIN_BATCH_SIZE
            mini_obs = obs_t[start:end]
            mini_act_token = act_token_t[start:end]
            mini_adv = adv_t[start:end]
            mini_logits_old = logits_old_t[start:end]
            mini_v_targ = v_targ_t[start:end]
            # 诊断字段
            mini_policy_ver = policy_version_t[start:end]
            mini_insert_step = insert_step_t[start:end]

            normalized_adv = (mini_adv - global_mean) / (global_std + 1e-8)

            # 前向
            action_logits, value = self.model(mini_obs)
            value = value.to(torch.float32)

            # 价值损失
            value_loss = VF_COEF * torch.mean((value - mini_v_targ) ** 2)

            # ===== Part 4: Auxiliary Advantage Decomposition =====
            aux_loss = torch.tensor(0.0, device=value_loss.device)
            if AUX_ADV_ENABLE and (self.global_step >= AUX_ADV_START_STEP):
                # 获取 aux_adv 模块（需要从 DeepSpeed wrapper 中提取）
                module = self.model.module if hasattr(self.model, "module") else self.model
                
                # 在 residual 模式下，启用 detach_pair (Fix A1)
                should_detach_pair = (self.aux_adv_mode == "residual")
                aux_out = module.aux_adv(mini_obs, mini_act_token, detach_pair=should_detach_pair)
                
                target_adv = normalized_adv.detach()  # 不让梯度回流到 value network
                
                if self.aux_adv_target_mode == "pg_grad":
                    # Route C: PG Contribution Target
                    # Target = |grad_log_pi| * |A| = (1 - p_selected) * |A|
                    with torch.no_grad():
                        # action_logits: [B, D, K]
                        probs = torch.softmax(action_logits, dim=-1)
                        # p_selected: [B, D]
                        p_selected = torch.gather(probs, dim=-1, index=mini_act_token.unsqueeze(-1)).squeeze(-1)
                        grad_mag = 1.0 - p_selected
                        # target_vec: [B, D]
                        target_vec = torch.abs(target_adv.unsqueeze(-1)) * grad_mag
                    
                    # Fit uni terms to target_vec
                    pred_uni = aux_out["uni"] # [B, D]
                    loss_uni = torch.mean((pred_uni - target_vec) ** 2)
                    
                    # For pairs, we just regularize them to 0 as they are not explicitly supervised in this simple C1 version
                    # Or we could try to fit residual, but let's start simple.
                    loss_pair = torch.tensor(0.0, device=loss_uni.device)
                    if aux_out["pair"].numel() > 0:
                        loss_pair = torch.mean(aux_out["pair"] ** 2)
                    
                    # Keep a named mse for downstream diagnostics
                    mse = loss_uni + 0.01 * loss_pair
                    aux_loss = AUX_ADV_COEF * mse
                    
                    # For diagnostics: reconstruction sum
                    pred_adv = pred_uni.sum(dim=-1)

                elif self.aux_adv_mode == "residual":
                    # Route A: Residual Pair
                    # 1. Uni-only prediction (Shared + Uni)
                    pred_uni = aux_out["shared"] + aux_out["uni"].sum(dim=-1)
                    
                    # 2. Residual (detached uni)
                    residual = target_adv - pred_uni.detach()
                    
                    # 3. Pair prediction (Pair terms only)
                    if aux_out["pair"].numel() > 0:
                        pred_pair = aux_out["pair"].sum(dim=-1)
                    else:
                        pred_pair = torch.zeros_like(pred_uni)
                    
                    # 4. Losses
                    # Uni fits A
                    loss_uni = torch.mean((pred_uni - target_adv) ** 2)
                    # Pair fits residual
                    loss_pair = torch.mean((pred_pair - residual) ** 2)
                    
                    mse = loss_uni + loss_pair
                    aux_loss = AUX_ADV_COEF * mse
                    
                    # For diagnostics: reconstruction
                    pred_adv = pred_uni + pred_pair
                    
                else:
                    # Original Joint Mode
                    pred_adv = aux_out["pred"]
                    
                    # MSE loss
                    mse = torch.mean((pred_adv - target_adv) ** 2)
                    aux_loss = AUX_ADV_COEF * mse

                # Optional L1 regularization on pair terms (sparsify interactions)
                if AUX_ADV_PAIR_L1 > 0 and aux_out["pair"].numel() > 0:
                    aux_loss = aux_loss + (AUX_ADV_COEF * AUX_ADV_PAIR_L1) * aux_out["pair"].abs().mean()

                # Diagnostics (no grad)
                with torch.no_grad():
                    # B2) Full vs Uni-only comparison (证明"pair terms 带来增益")
                    pred_uni_only = aux_out["shared"] + aux_out["uni"].sum(dim=-1)  # [B]
                    pred_full = pred_adv  # [B]
                    target_adv_centered = target_adv - target_adv.mean()
                    
                    # Correlation: full model
                    x = pred_full - pred_full.mean()
                    y = target_adv_centered
                    corr_full = (x * y).mean() / (x.std(unbiased=False) * y.std(unbiased=False) + AUX_EPS)
                    
                    # Correlation: uni-only model
                    x_uni = pred_uni_only - pred_uni_only.mean()
                    corr_uni = (x_uni * y).mean() / (x_uni.std(unbiased=False) * y.std(unbiased=False) + AUX_EPS)
                    
                    # Delta Corr (增益)
                    delta_corr = corr_full - corr_uni
                    
                    # R² (explained variance)
                    ss_tot = (target_adv_centered ** 2).sum()
                    ss_res = ((target_adv - pred_full) ** 2).sum()
                    r_squared = 1.0 - ss_res / (ss_tot + AUX_EPS)
                    
                    # R² gain (full vs uni-only)
                    ss_res_uni = ((target_adv - pred_uni_only) ** 2).sum()
                    r_squared_uni = 1.0 - ss_res_uni / (ss_tot + AUX_EPS)
                    delta_r_squared = r_squared - r_squared_uni
                    
                    epoch_aux_mse.append(float(mse.item()))
                    epoch_aux_corr.append(float(corr_full.item()))
                    
                    # How much interaction terms contribute (abs share)
                    uni_abs = aux_out["uni"].abs().mean()
                    pair_abs = aux_out["pair"].abs().mean() if aux_out["pair"].numel() > 0 else torch.tensor(0.0, device=uni_abs.device)
                    pair_share = pair_abs / (pair_abs + uni_abs + AUX_EPS)
                    epoch_aux_uni_abs_mean.append(float(uni_abs.item()))
                    epoch_aux_pair_abs_mean.append(float(pair_abs.item()))
                    epoch_aux_pair_abs_share.append(float(pair_share.item()))
                    epoch_aux_delta_corr.append(float(delta_corr.item()))
                    epoch_aux_r_squared.append(float(r_squared.item()))
                    epoch_aux_delta_r_squared.append(float(delta_r_squared.item()))
                    
                    # B2) TopK Pair Share (稀疏性：top-1/top-3 pair 贡献占比)
                    if aux_out["pair"].numel() > 0:
                        pair_abs_per_term = aux_out["pair"].abs().mean(dim=0)  # [num_pairs]
                        pair_total = pair_abs_per_term.sum()
                        if pair_total > 0:
                            topk = min(3, pair_abs_per_term.numel())
                            topk_vals, _ = torch.topk(pair_abs_per_term, k=topk)
                            topk_share = topk_vals.sum() / (pair_total + AUX_EPS)
                            epoch_aux_topk_pair_share.append(float(topk_share.item()))
                        else:
                            epoch_aux_topk_pair_share.append(0.0)
                    else:
                        epoch_aux_topk_pair_share.append(0.0)
                    
                    # B2) 成功/关键状态 vs 失败状态的 pair 强度（用 advantage 作为代理）
                    # 高 advantage (top 25%) vs 低 advantage (bottom 25%)
                    if aux_out["pair"].numel() > 0 and target_adv.numel() > 1:
                        adv_threshold_high = torch.quantile(target_adv, 0.75)
                        adv_threshold_low = torch.quantile(target_adv, 0.25)
                        high_mask = target_adv >= adv_threshold_high
                        low_mask = target_adv <= adv_threshold_low
                        
                        if high_mask.sum() > 0:
                            pair_high = aux_out["pair"][high_mask].abs().mean()
                            epoch_aux_pair_high_adv.append(float(pair_high.item()))
                        else:
                            epoch_aux_pair_high_adv.append(0.0)
                        
                        if low_mask.sum() > 0:
                            pair_low = aux_out["pair"][low_mask].abs().mean()
                            epoch_aux_pair_low_adv.append(float(pair_low.item()))
                        else:
                            epoch_aux_pair_low_adv.append(0.0)
                    else:
                        epoch_aux_pair_high_adv.append(0.0)
                        epoch_aux_pair_low_adv.append(0.0)

            if self.global_step < POLICY_TRAIN_START_STEP:
                loss = value_loss + aux_loss
                policy_loss = torch.tensor(0.0, device=loss.device)
                ent_loss = torch.tensor(0.0, device=loss.device)
                kl_loss = torch.tensor(0.0, device=loss.device)
                kl_div = 0.0
                ent = torch.tensor(0.0, device=loss.device)
                clip_ratio = 0.0  # 策略未开始训练时，clip ratio 为 0
            else:
                # 策略与熵损失 (离散版本)
                dist = torch.distributions.Categorical(logits=action_logits)
                logp = dist.log_prob(mini_act_token)

                with torch.no_grad():
                    dist_old = torch.distributions.Categorical(logits=mini_logits_old)
                    logp_old = dist_old.log_prob(mini_act_token)

                kl_div_tensor = kl.kl_divergence(dist_old, dist)
                kl_div = torch.mean(kl_div_tensor).item()
                kl_loss = KL_COEF * torch.mean(kl_div_tensor)

                ratio = torch.exp(logp - logp_old)  # [B, ACTION_DIM]
                
                # ========== B1) Per-dim AbsLogRho（通用诊断，不依赖 AdvStruct）==========
                with torch.no_grad():
                    abslogrho = torch.abs(torch.log(ratio.clamp(min=1e-8)))  # [B, ACTION_DIM]
                    abslogrho_perdim_mean = abslogrho.mean(dim=0)  # [ACTION_DIM]
                    for d in range(ACTION_DIM):
                        abslogrho_perdim_lists[d].append(abslogrho_perdim_mean[d].item())
                    abslogrho_mean_list.append(abslogrho.mean().item())
                
                # ========== Structured Advantage: 计算 per-dim weights ==========
                # Late-start 逻辑：只在达到 enable_step 后启用
                if self.global_step < self.adv_struct_enable_step:
                    # 训练初期：强制使用 alpha=0（权重全为1，完全不影响）
                    effective_alpha = 0.0
                    effective_w_min = -1.0  # 禁用 clamp
                    effective_w_max = -1.0
                else:
                    # 达到 enable_step 后：使用配置的 alpha 和 clamp 参数
                    effective_alpha = self.adv_struct_alpha
                    effective_w_min = self.adv_w_min
                    effective_w_max = self.adv_w_max
                
                adv_weights, adv_struct_loss, adv_diagnostics = self.base_model.compute_adv_weights(
                    mini_obs, mini_act_token, 
                    alpha=effective_alpha,
                    w_min=effective_w_min,
                    w_max=effective_w_max
                )  # adv_weights: [B, ACTION_DIM], adv_struct_loss: scalar, adv_diagnostics: dict
                
                # 使用 weighted advantage
                # normalized_adv: [B] -> [B, 1] -> [B, ACTION_DIM] (broadcast or weighted)
                if self.adv_struct_mode == "none":
                    # 原实现：A broadcast 到所有维度
                    adv_unsqueezed = normalized_adv.unsqueeze(dim=-1)  # [B, 1]
                else:
                    # 新实现：A_i = A * w_i(s) 或 A * w_i(s, a^i)
                    adv_per_dim = normalized_adv.unsqueeze(dim=-1) * adv_weights  # [B, ACTION_DIM]
                    adv_unsqueezed = adv_per_dim  # [B, ACTION_DIM]（不再 unsqueeze）
                    
                    # 原有诊断统计
                    adv_struct_losses.append(adv_struct_loss.item())
                    with torch.no_grad():
                        # entropy: -sum(p * log(p))，这里用 weights 的分布
                        w_normalized = adv_weights / adv_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                        w_entropy = -torch.sum(w_normalized * torch.log(w_normalized.clamp(min=1e-8)), dim=-1).mean()
                        adv_w_entropies.append(w_entropy.item())
                        adv_w_stds.append(adv_weights.std().item())
                        adv_w_maxs.append(adv_weights.max().item())
                        
                        # ========== Part 3: 新增诊断指标（使用前面计算的 abslogrho）==========
                        # 1) corr(w, |logρ|) - 每个样本独立计算相关系数，然后平均
                        # 相关系数：E[(w - μ_w)(|logρ| - μ_|logρ|)] / (σ_w * σ_|logρ|)
                        w_mean = adv_weights.mean(dim=-1, keepdim=True)  # [B, 1]
                        abslogrho_mean_per_sample = abslogrho.mean(dim=-1, keepdim=True)  # [B, 1]
                        w_centered = adv_weights - w_mean  # [B, ACTION_DIM]
                        abslogrho_centered = abslogrho - abslogrho_mean_per_sample  # [B, ACTION_DIM]
                        
                        cov = (w_centered * abslogrho_centered).mean(dim=-1)  # [B]
                        w_std_per_sample = adv_weights.std(dim=-1).clamp(min=1e-8)  # [B]
                        abslogrho_std_per_sample = abslogrho.std(dim=-1).clamp(min=1e-8)  # [B]
                        corr = cov / (w_std_per_sample * abslogrho_std_per_sample)  # [B]
                        
                        adv_w_corr_abslogrho_list.append(corr.mean().item())
                        
                        # 2) weighted_abslogrho = mean(w * |logρ|)
                        weighted_abslogrho = (adv_weights * abslogrho).mean()
                        adv_w_weighted_abslogrho_list.append(weighted_abslogrho.item())
                        
                        # 3) 熵违反量和 penalty（从 adv_diagnostics 获取）
                        if "ent_violation" in adv_diagnostics:
                            adv_w_ent_violation_list.append(adv_diagnostics["ent_violation"])
                        if "ent_penalty" in adv_diagnostics:
                            adv_w_ent_pen_list.append(adv_diagnostics["ent_penalty"])
                
                # ========== 计算诊断指标（只在第一个 mini-batch 时计算）==========
                if i == 0 and self.global_step >= POLICY_TRAIN_START_STEP:
                    diagnostic_metrics = self._compute_diagnostic_metrics(
                        ratio=ratio,
                        advantage=normalized_adv,  # ✅ 修正：传入 normalized_adv（与 loss 计算一致）
                        policy_version=mini_policy_ver,
                        insert_step=mini_insert_step,
                        current_policy_version=self.policy_version,
                        current_step=self.global_step,
                        clip_mode=CLIP_MODE,  # 传入 clip_mode
                        clip_eps=diag_eps,
                        clip_params=CLIP_PARAMS  # 传入 clip_params
                    )
                
                if diag_outside_clip_ratio is None:
                    with torch.no_grad():
                        # 确保 adv_expand 与 ratio 维度匹配
                        if self.adv_struct_mode == "none":
                            # adv_unsqueezed: [B, 1] -> broadcast 到 [B, ACTION_DIM]
                            adv_expand = adv_unsqueezed.expand_as(ratio)
                        else:
                            # adv_unsqueezed: [B, ACTION_DIM]，已经匹配
                            adv_expand = adv_unsqueezed
                        
                        ratio_for_diag = ratio
                        outside = ((ratio_for_diag < 1 - diag_eps) | (ratio_for_diag > 1 + diag_eps)).float().mean()
                        dead_grad = (((ratio_for_diag > 1 + diag_eps) & (adv_expand > 0)) | ((ratio_for_diag < 1 - diag_eps) & (adv_expand < 0))).float().mean()
                        w = ratio_for_diag.clamp(1 - diag_eps, 1 + diag_eps)
                        ess = (w.sum() ** 2) / (w.pow(2).sum() + 1e-8)
                        diag_outside_clip_ratio = outside.item()
                        diag_dead_grad_ratio = dead_grad.item()
                        diag_ess_norm = (ess / w.numel()).item()
                        do_diag = (self.rank == 0) and (self.global_step >= POLICY_TRAIN_START_STEP) and (self.global_step % diag_every == 0)
                        if do_diag:
                            p_old = torch.exp(logp_old)
                            p_new = torch.exp(logp)
                            diag_image, diag_image_corr = make_policy_prob_diag_image(p_old, p_new, max_points=20000)
                
                # ========== 计算策略损失（根据 adv_struct_mode 调整）==========
                if self.adv_struct_mode == "none":
                    # 原实现
                    policy_loss, clip_ratio = compute_policy_surrogate(
                        clip_mode=CLIP_MODE,
                        ratio=ratio,
                        adv_unsqueezed=adv_unsqueezed,
                        clip_params=CLIP_PARAMS,
                    )
                else:
                    # 新实现：adv_unsqueezed 已经是 [B, ACTION_DIM]
                    policy_loss, clip_ratio = compute_policy_surrogate(
                        clip_mode=CLIP_MODE,
                        ratio=ratio,
                        adv_unsqueezed=adv_per_dim,
                        clip_params=CLIP_PARAMS,
                    )

                ent = torch.mean(dist.entropy())  # [B, ACTION_DIM] -> scalar
                ent_loss = -ENT_COEF * ent

                loss = policy_loss + value_loss + ent_loss + kl_loss + adv_struct_loss + aux_loss

            self.model.backward(loss)
            self.model.step()
            epoch_losses.append(loss.item())
            epoch_p_losses.append(policy_loss.item())
            epoch_v_losses.append(value_loss.item())
            epoch_e_losses.append(ent_loss.item())
            epoch_kl_losses.append(kl_loss.item())
            epoch_ent.append(ent.item())
            epoch_kl_divs.append(kl_div)
            epoch_clip_ratios.append(clip_ratio)
            if self.model.is_gradient_accumulation_boundary():
                self.global_step += 1

        avg_loss = np.mean(epoch_losses)
        avg_p_loss = np.mean(epoch_p_losses)
        avg_v_loss = np.mean(epoch_v_losses)
        avg_e_loss = np.mean(epoch_e_losses)
        avg_kl_loss = np.mean(epoch_kl_losses)
        avg_ent = np.mean(epoch_ent)
        avg_kl_div = np.mean(epoch_kl_divs)
        avg_clip_ratio = np.mean(epoch_clip_ratios) if epoch_clip_ratios else 0.0

        perf_metrics = {
            "policy_sample_time": policy_sample_time,
            "policy_prep_time": policy_prep_time,
            "policy_train_time": time.time() - t_policy_train_start
        }
        perf_metrics["diag_outside_clip_ratio"] = diag_outside_clip_ratio
        perf_metrics["diag_dead_grad_ratio"] = diag_dead_grad_ratio
        perf_metrics["diag_ess_norm"] = diag_ess_norm
        perf_metrics["diag_every_steps"] = self.diag_every
        if diag_image is not None:
            perf_metrics["diag_old_new_prob_image"] = diag_image
            perf_metrics["diag_old_new_prob_corr"] = diag_image_corr
        
        # ========== 合并诊断指标 ==========
        perf_metrics.update(diagnostic_metrics)
        
        # ========== 添加 Structured Advantage 诊断 ==========
        if adv_struct_losses:
            perf_metrics["adv_struct_loss"] = np.mean(adv_struct_losses)
            perf_metrics["adv_w_entropy"] = np.mean(adv_w_entropies)
            perf_metrics["adv_w_std"] = np.mean(adv_w_stds)
            perf_metrics["adv_w_max"] = np.mean(adv_w_maxs)
            
            # Part 3: 新增诊断指标（AdvStruct 专属）
            if adv_w_corr_abslogrho_list:
                perf_metrics["adv_w_corr_abslogrho"] = np.mean(adv_w_corr_abslogrho_list)
            if adv_w_weighted_abslogrho_list:
                perf_metrics["adv_w_weighted_abslogrho"] = np.mean(adv_w_weighted_abslogrho_list)
            if adv_w_ent_violation_list:
                perf_metrics["adv_w_ent_violation"] = np.mean(adv_w_ent_violation_list)
            if adv_w_ent_pen_list:
                perf_metrics["adv_w_ent_pen"] = np.mean(adv_w_ent_pen_list)
        
        # B1) Per-dim abslogrho（通用诊断，不依赖 AdvStruct）
        if abslogrho_mean_list:
            perf_metrics["abslogrho_mean"] = np.mean(abslogrho_mean_list)
        for d in range(ACTION_DIM):
            if abslogrho_perdim_lists[d]:
                perf_metrics[f"abslogrho_perdim_{d}"] = np.mean(abslogrho_perdim_lists[d])
        
        # Part 4: AuxAdv metrics
        if len(epoch_aux_mse) > 0:
            perf_metrics["aux_adv_mse"] = float(np.mean(epoch_aux_mse))
            perf_metrics["aux_adv_corr"] = float(np.mean(epoch_aux_corr))
            perf_metrics["aux_pair_abs_share"] = float(np.mean(epoch_aux_pair_abs_share))
            perf_metrics["aux_pair_abs_mean"] = float(np.mean(epoch_aux_pair_abs_mean))
            perf_metrics["aux_uni_abs_mean"] = float(np.mean(epoch_aux_uni_abs_mean))
            # B2) Delta Corr & R²
            if len(epoch_aux_delta_corr) > 0:
                perf_metrics["aux_delta_corr"] = float(np.mean(epoch_aux_delta_corr))
            if len(epoch_aux_r_squared) > 0:
                perf_metrics["aux_r_squared"] = float(np.mean(epoch_aux_r_squared))
            if len(epoch_aux_delta_r_squared) > 0:
                perf_metrics["aux_delta_r_squared"] = float(np.mean(epoch_aux_delta_r_squared))
            if len(epoch_aux_topk_pair_share) > 0:
                perf_metrics["aux_topk_pair_share"] = float(np.mean(epoch_aux_topk_pair_share))
            if len(epoch_aux_pair_high_adv) > 0:
                perf_metrics["aux_pair_high_adv"] = float(np.mean(epoch_aux_pair_high_adv))
            if len(epoch_aux_pair_low_adv) > 0:
                perf_metrics["aux_pair_low_adv"] = float(np.mean(epoch_aux_pair_low_adv))
        
        # ========== 添加导出数据标志 ==========
        perf_metrics['dump_sample_data'] = dump_sample_data

        return avg_loss, avg_p_loss, avg_v_loss, avg_e_loss, avg_kl_loss, current_lrs, self.global_step, avg_ent, avg_kl_div, avg_clip_ratio, perf_metrics



# ================================================================
# 5. 主逻辑
# ================================================================
def main():
    args = parse_args()
    global TASK_NAME, BENCHMARK, NUM_TRAINER_GPUS, NUM_ROLLOUT_WORKERS, NUM_EVAL_WORKERS, TRAIN_BATCH_SIZE, TRAIN_ITERS, SEED, CLIP_MODE, CLIP_PARAMS
    global REPLAY_RECENT_FRAC, REPLAY_MAX_VERSION_GAP
    global ADV_STRUCT_MODE, ADV_WEIGHT_TEMP, ADV_WEIGHT_REG
    global ADV_W_MIN, ADV_W_MAX, ADV_W_ENT_REG, ADV_W_ENT_FLOOR_FRAC  # Part 3
    global ADV_STRUCT_LATE_START_FRAC, ADV_STRUCT_ALPHA, ADV_STRUCT_LR_MULT  # 新增
    global AUX_ADV_ENABLE, AUX_ADV_MODE, AUX_ADV_TARGET_MODE, AUX_ADV_PAIR_MODE, AUX_ADV_COEF, AUX_ADV_LR, AUX_ADV_EMB_DIM, AUX_ADV_HID, AUX_ADV_START_STEP, AUX_ADV_PAIR_L1  # Part 4
    # BENCHMARK = args.benchmark
    TASK_NAME = args.task_name
    BENCHMARK = "MetaWorld_" + TASK_NAME.replace("-", "_")
    debug_log("进入 main()")
    debug_log(f"收到命令行参数: {args}")
    debug_log(f"----------------------------------------------------")
    debug_log(f"目前训练metaworld任务为: {TASK_NAME}")
    debug_log(f"----------------------------------------------------")
    NUM_TRAINER_GPUS = args.num_trainer_gpus
    NUM_ROLLOUT_WORKERS = args.num_rollout_workers
    NUM_EVAL_WORKERS = args.num_eval_workers
    TRAIN_BATCH_SIZE = args.train_batch_size
    TRAIN_ITERS = args.train_iters
    SEED = args.seed
    CLIP_MODE = args.clip_mode
    
    # 采样过滤参数
    REPLAY_RECENT_FRAC = args.replay_recent_frac
    REPLAY_MAX_VERSION_GAP = args.replay_max_version_gap
    
    # Structured Advantage 参数
    ADV_STRUCT_MODE = args.adv_struct_mode
    ADV_WEIGHT_TEMP = args.adv_weight_temp
    ADV_WEIGHT_REG = args.adv_weight_reg
    # Part 3 参数
    ADV_W_MIN = args.adv_w_min
    ADV_W_MAX = args.adv_w_max
    ADV_W_ENT_REG = args.adv_w_ent_reg
    ADV_W_ENT_FLOOR_FRAC = args.adv_w_ent_floor_frac
    
    # 新增参数：Late-start, Alpha, Separate LR
    ADV_STRUCT_LATE_START_FRAC = args.adv_struct_late_start_frac
    ADV_STRUCT_ALPHA = args.adv_struct_alpha
    ADV_STRUCT_LR_MULT = args.adv_struct_lr_mult
    
    # Part 4 参数
    AUX_ADV_ENABLE = bool(args.aux_adv_enable)
    AUX_ADV_MODE = args.aux_adv_mode
    AUX_ADV_TARGET_MODE = args.aux_adv_target_mode
    AUX_ADV_PAIR_MODE = args.aux_adv_pair_mode
    AUX_ADV_COEF = args.aux_adv_coef
    AUX_ADV_LR = args.aux_adv_lr
    AUX_ADV_EMB_DIM = args.aux_adv_emb_dim
    AUX_ADV_HID = args.aux_adv_hid
    AUX_ADV_START_STEP = args.aux_adv_start_step
    AUX_ADV_PAIR_L1 = args.aux_adv_pair_l1

    # 加载裁剪配置并应用对应超参
    clip_config = load_clip_config(args.clip_config)
    CLIP_PARAMS = select_clip_params(CLIP_MODE, clip_config)

    debug_log(f"[Clip] 使用模式: {CLIP_MODE}, 配置: {CLIP_PARAMS}")
    debug_log(f"[Sampling] 采样过滤 - recent_frac={REPLAY_RECENT_FRAC}, max_version_gap={REPLAY_MAX_VERSION_GAP}")
    debug_log(f"[AdvStruct] 模式: {ADV_STRUCT_MODE}, temp={ADV_WEIGHT_TEMP}, reg={ADV_WEIGHT_REG}")
    debug_log(f"[AdvStruct] late_start_frac={ADV_STRUCT_LATE_START_FRAC}, alpha={ADV_STRUCT_ALPHA}, lr_mult={ADV_STRUCT_LR_MULT}")
    debug_log(f"[AdvStruct] w_min={ADV_W_MIN}, w_max={ADV_W_MAX}, ent_reg={ADV_W_ENT_REG}")
    debug_log(f"[AuxAdv] enable={AUX_ADV_ENABLE}, coef={AUX_ADV_COEF}, lr={AUX_ADV_LR}, emb_dim={AUX_ADV_EMB_DIM}, hid={AUX_ADV_HID}, start_step={AUX_ADV_START_STEP}, pair_l1={AUX_ADV_PAIR_L1}")
    debug_log(f"[Training] 训练迭代次数: {TRAIN_ITERS}")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    debug_log("=== 开始 MetaWorld MLP PPO 训练脚本 ===")
    debug_log(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set')}")
    debug_log(f"TORCH_DISTRIBUTED_DEBUG: {os.environ.get('TORCH_DISTRIBUTED_DEBUG', 'Not set')}")
    
    # 设置全局随机种子 - 新增
    debug_log(f"设置全局随机种子: {SEED}")
    set_seed(SEED)

    # 设置调试环境变量
    os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
    os.environ["NCCL_DEBUG"] = "INFO"
    os.environ["NCCL_IB_DISABLE"] = "1"  # 禁用 IB，如果网络有问题

    # 检查 GPU 状态
    if torch.cuda.is_available():
        debug_log(f"CUDA 可用，GPU 数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            try:
                torch.cuda.set_device(i)
                debug_log(f"GPU {i}: {torch.cuda.get_device_name(i)}, 内存: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
                torch.cuda.empty_cache()
            except Exception as e:
                debug_log(f"GPU {i} 检查失败: {e}")
    else:
        debug_log("CUDA 不可用")

    os.environ["RAY_DEDUP_LOGS"] = "0"
    # 允许 Ray 使用磁盘存储（绕过 /dev/shm 大小检查）
    os.environ["RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE"] = "1"
    # 使用自定义 Ray 临时目录（避免 /dev/shm 4GB 限制）
    ray_tmp_dir = '/2025233147/zzq/ray_tmp'
    os.makedirs(ray_tmp_dir, exist_ok=True)
    debug_log(f"即将调用 ray.init(ignore_reinit_error=True, _temp_dir='{ray_tmp_dir}', include_dashboard=False)")
    _t_ray_init = time.time()
    # 控制 Ray 对象存储占用
    object_store_size_gb = 128  # 分配的GB数，如需调整可修改此值
    object_store_memory_bytes = int(object_store_size_gb * 1024 * 1024 * 1024)
    print(f"正在初始化 Ray，并为对象存储分配 {object_store_size_gb} GB 内存（使用目录: {ray_tmp_dir}）...")
    ray.init(
        ignore_reinit_error=True,
        _temp_dir=ray_tmp_dir,
        include_dashboard=False,
        object_store_memory=object_store_memory_bytes
    )
    debug_log(f"ray.init 完成，用时 {time.time() - _t_ray_init:.2f} 秒")
    try:
        debug_log(f"Ray 集群资源: {ray.cluster_resources()}")
        debug_log(f"Ray 当前可用资源: {ray.available_resources()}")
    except Exception as e:
        debug_log(f"获取 Ray 资源信息失败: {e}")

    log_dir = f"runs/MetaWorld/{BENCHMARK}/MLP_DS_PPO_{int(time.time())}_seed{SEED}"
    writer = SummaryWriter(log_dir)
    stats_actor = StatsActor.remote(window_size=MOVING_AVG_WINDOW)
    debug_log(f"TensorBoard 日志将保存在: {log_dir}")

    # 初始化 SwanLab
    swanlab_config = {
        "SEED": SEED,  # 新增：记录种子
        "TASK_NAME": TASK_NAME,
        "BENCHMARK": BENCHMARK,
        "NUM_TRAINER_GPUS": NUM_TRAINER_GPUS,
        "NUM_INFERENCE_ACTORS": NUM_INFERENCE_ACTORS,
        "NUM_ROLLOUT_WORKERS": NUM_ROLLOUT_WORKERS,
        "NUM_EVAL_WORKERS": NUM_EVAL_WORKERS,
        "ROLLOUT_LOCAL_BUF": ROLLOUT_LOCAL_BUF,
        "INFERENCE_BATCH": INFERENCE_BATCH,
        "INFERENCE_TIMEOUT_MS": INFERENCE_TIMEOUT_MS,
        "REPLAY_CAPACITY": REPLAY_CAPACITY,
        "TRAIN_BATCH_SIZE": TRAIN_BATCH_SIZE,
        "ACCUMULATION_STEPS": ACCUMULATION_STEPS,
        "TRAIN_ITERS": TRAIN_ITERS,
        "CKPT_DIR": CKPT_DIR,
        "CKPT_EVERY_STEPS": CKPT_EVERY_STEPS,
        "GAMMA": GAMMA,
        "LAMBDA": LAMBDA,
        "CLIP_EPS": CLIP_EPS,
        "VF_COEF": VF_COEF,
        "ENT_COEF": ENT_COEF,
        "KL_COEF": KL_COEF,
        "CLIP_MODE": CLIP_MODE,
        "CLIP_PARAMS": CLIP_PARAMS,
        "REWARD_SCALE": REWARD_SCALE,
        "VALUE_LR": VALUE_LR,
        "POLICY_LR": POLICY_LR,
        "VALUE_WARMUP_STEPS": VALUE_WARMUP_STEPS,
        "POLICY_WARMUP_STEPS": POLICY_WARMUP_STEPS,
        "POLICY_TRAIN_START_STEP": POLICY_TRAIN_START_STEP,
        "MOVING_AVG_WINDOW": MOVING_AVG_WINDOW,
        "LOG_INTERVAL_SECONDS": LOG_INTERVAL_SECONDS,
        "STATE_DIM": STATE_DIM,
        "ACTION_DIM": ACTION_DIM,
        "N_ACTION_BINS": N_ACTION_BINS,
        # Structured Advantage 配置
        "ADV_STRUCT_MODE": ADV_STRUCT_MODE,
        "ADV_WEIGHT_TEMP": ADV_WEIGHT_TEMP,
        "ADV_WEIGHT_REG": ADV_WEIGHT_REG,
        # Part 3: Anti-collapse 参数
        "ADV_W_MIN": ADV_W_MIN,
        "ADV_W_MAX": ADV_W_MAX,
        "ADV_W_ENT_REG": ADV_W_ENT_REG,
        "ADV_W_ENT_FLOOR_FRAC": ADV_W_ENT_FLOOR_FRAC,
        # Part 4: Auxiliary Advantage Decomposition
        "AUX_ADV_ENABLE": AUX_ADV_ENABLE,
        "AUX_ADV_MODE": AUX_ADV_MODE,
        "AUX_ADV_TARGET_MODE": AUX_ADV_TARGET_MODE,
        "AUX_ADV_PAIR_MODE": AUX_ADV_PAIR_MODE,
        "AUX_ADV_COEF": AUX_ADV_COEF,
        "AUX_ADV_LR": AUX_ADV_LR,
        "AUX_ADV_EMB_DIM": AUX_ADV_EMB_DIM,
        "AUX_ADV_HID": AUX_ADV_HID,
        "AUX_ADV_START_STEP": AUX_ADV_START_STEP,
        "AUX_ADV_PAIR_L1": AUX_ADV_PAIR_L1,
    }
    # 构建route信息（用于区分不同的aux_adv配置）
    if AUX_ADV_ENABLE:
        route_info = f"{AUX_ADV_MODE}_{AUX_ADV_TARGET_MODE}_{AUX_ADV_PAIR_MODE}"
    else:
        route_info = "noaux"
    
    # 构建experiment_name，清晰显示clip模式、adv_struct模式和route
    experiment_name = f"{BENCHMARK}_clip{CLIP_MODE}_adv{ADV_STRUCT_MODE}_route{route_info}_{int(time.time())}_s{SEED}"
    
    swanlab.init(
        project="MetaWorld-PPO-advstruct-Benchmark",
        experiment_name=experiment_name,
        description=f"MetaWorld MLP DeepSpeed PPO Training - {BENCHMARK} -Clip:{CLIP_MODE} -AdvStruct:{ADV_STRUCT_MODE} -Route:{route_info} (Seed: {SEED})",
        config=swanlab_config,
    )

    print("--- 步骤 1: 创建 Actors ---")
    replay_buffers = [ReplayBufferActor.remote(capacity=REPLAY_CAPACITY, seed=SEED) for _ in range(NUM_TRAINER_GPUS)]
    trainer_group = [
        TrainerActor.remote(
            rank=i, 
            world_size=NUM_TRAINER_GPUS, 
            replay_buffer=replay_buffers[i], 
            adv_struct_mode=ADV_STRUCT_MODE,
            adv_weight_temp=ADV_WEIGHT_TEMP,
            adv_weight_reg=ADV_WEIGHT_REG,
            # Part 3 参数
            adv_w_min=ADV_W_MIN,
            adv_w_max=ADV_W_MAX,
            adv_w_ent_reg=ADV_W_ENT_REG,
            adv_w_ent_floor_frac=ADV_W_ENT_FLOOR_FRAC,
            # 新增参数
            adv_struct_late_start_frac=ADV_STRUCT_LATE_START_FRAC,
            adv_struct_alpha=ADV_STRUCT_ALPHA,
            adv_struct_lr_mult=ADV_STRUCT_LR_MULT,
            # Part 4 参数
            aux_adv_mode=AUX_ADV_MODE,
            aux_adv_target_mode=AUX_ADV_TARGET_MODE,
            aux_adv_pair_mode=AUX_ADV_PAIR_MODE,
            seed=SEED
        )
        for i in range(NUM_TRAINER_GPUS)
    ]
    inference_pool = [
        InferenceActor.remote(
            actor_id=i, 
            stats_actor=stats_actor, 
            adv_struct_mode=ADV_STRUCT_MODE,
            adv_weight_temp=ADV_WEIGHT_TEMP,
            adv_weight_reg=ADV_WEIGHT_REG,
            # Part 3 参数（推理时通常不用，但保持一致）
            adv_w_min=ADV_W_MIN,
            adv_w_max=ADV_W_MAX,
            adv_w_ent_reg=ADV_W_ENT_REG,
            adv_w_ent_floor_frac=ADV_W_ENT_FLOOR_FRAC,
            # Part 4 参数
            aux_adv_pair_mode=AUX_ADV_PAIR_MODE,
            seed=SEED
        ) 
        for i in range(NUM_INFERENCE_ACTORS)
    ]
    rollout_workers = [
        RolloutWorkerActor.remote(
            inference_pool[i % NUM_INFERENCE_ACTORS],
            replay_buffers[i % NUM_TRAINER_GPUS], i, stats_actor,
        ) for i in range(NUM_ROLLOUT_WORKERS)
    ]
    eval_workers = [
    EvaluationWorkerActor.remote(
        inference_pool[i % NUM_INFERENCE_ACTORS], i, stats_actor  # 传递整数 i
    ) for i in range(NUM_EVAL_WORKERS)
]
    print(f"已创建 {NUM_ROLLOUT_WORKERS} 个 Rollout workers 和 {NUM_EVAL_WORKERS} 个 Evaluation workers。")
    debug_log(f"TrainerActor 数: {len(trainer_group)}, ReplayBuffer 数: {len(replay_buffers)}, InferenceActor 数: {len(inference_pool)}")
    
    # 设置采样过滤参数
    print(f"\n--- 设置采样过滤参数 ---")
    for trainer in trainer_group:
        trainer.set_sampling_filters.remote(REPLAY_RECENT_FRAC, REPLAY_MAX_VERSION_GAP)
    print(f"采样过滤参数已设置: recent_frac={REPLAY_RECENT_FRAC}, max_version_gap={REPLAY_MAX_VERSION_GAP}")

    print("\n--- 步骤 2: 建立独立的 DeepSpeed 训练组 ---")
    print("正在查找空闲端口...")
    train_group_port = find_free_port(base_port=29500)
    print(f"训练组端口: {train_group_port}")

    # 使用不同的 base_port 查找第二个端口，避免冲突
    # 如果 train_group_port 在 29500-29599 范围内，使用 29600 作为 base_port
    # 否则使用 train_group_port + 100 作为 base_port
    if 29500 <= train_group_port < 29600:
        broadcast_base_port = 29600
    else:
        broadcast_base_port = train_group_port + 100
    
    broadcast_group_port = find_free_port(base_port=broadcast_base_port)
    max_retries = 10
    try_times = 0
    while broadcast_group_port == train_group_port and try_times < max_retries:
        try_times += 1
        print(f"尝试 {try_times}/{max_retries} 次，广播组端口与训练组端口相同 ({broadcast_group_port})，重新查找")
        # 每次尝试使用不同的 base_port
        broadcast_base_port = broadcast_base_port + 100
        broadcast_group_port = find_free_port(base_port=broadcast_base_port)
    
    if broadcast_group_port == train_group_port:
        raise RuntimeError(f"无法找到与训练组端口不同的广播组端口（已重试 {max_retries} 次）。训练组端口: {train_group_port}")
    
    print(f"广播组端口: {broadcast_group_port}")

    print("获取训练器主节点地址...")
    trainer_master_addr = ray.get(trainer_group[0].get_node_ip.remote())
    print(f"训练器主节点地址: {trainer_master_addr}")

    # DeepSpeed 初始化带端口冲突重试
    max_port_retries = 3
    for port_retry in range(max_port_retries):
        try:
            if port_retry > 0:
                print(f"检测到端口冲突，重新分配端口（第 {port_retry + 1}/{max_port_retries} 次尝试）...")
                train_group_port = find_free_port(base_port=29500)
                print(f"新训练组端口: {train_group_port}")
                time.sleep(1)  # 等待端口完全释放
            
            print("开始初始化 DeepSpeed 训练组...")
            train_setup_tasks = [actor.setup_deepspeed_group.remote(trainer_master_addr, train_group_port) for actor in trainer_group]
            print(f"创建了 {len(train_setup_tasks)} 个训练器设置任务")
            
            print("等待 DeepSpeed 初始化完成...")
            ray.get(train_setup_tasks, timeout=300)  # 5分钟超时
            print("DeepSpeed 训练组建立完成。")
            break  # 成功则跳出重试循环
            
        except RuntimeError as e:
            if "EADDRINUSE" in str(e) or "address already in use" in str(e):
                if port_retry < max_port_retries - 1:
                    print(f"端口 {train_group_port} 被占用，准备重试...")
                    continue
                else:
                    print(f"端口冲突重试次数已用尽，初始化失败")
                    raise
            else:
                # 非端口冲突错误，直接抛出
                raise
        except Exception as e:
            print(f"DeepSpeed 初始化失败: {e}")
            import traceback
            traceback.print_exc()
            raise

    # 获取并记录参数量
    n_total_params, n_trainable_params = ray.get(trainer_group[0].get_parameter_counts.remote())
    print(f"模型总参数量: {n_total_params:,}, 可训练参数量: {n_trainable_params:,}")
    try:
        swanlab.config.update({
            "total_params": n_total_params,
            "trainable_params": n_trainable_params
        })
    except Exception as e:
        print(f"SwanLab config update failed: {e}")

    print(f"\n--- 步骤 3: 建立共享广播组 ({BROADCAST_GROUP_NAME}) ---")
    broadcast_participants = [trainer_group[0]] + inference_pool
    broadcast_group_world_size = len(broadcast_participants)
    broadcast_master_addr = ray.get(trainer_group[0].get_node_ip.remote())
    broadcast_setup_tasks = [
        actor.setup_broadcast_group.remote(
            master_addr=broadcast_master_addr, master_port=broadcast_group_port,
            group_name=BROADCAST_GROUP_NAME, group_world_size=broadcast_group_world_size,
            my_rank_in_group=rank) for rank, actor in enumerate(broadcast_participants)
    ]
    ray.get(broadcast_setup_tasks)
    print("共享广播组建立完成。")
    debug_log("广播签名校验通过，准备推送初始权重到推理器。")

    inf_keys = ray.get(inference_pool[0].get_model_keys.remote())
    trainer_keys = ray.get(trainer_group[0].get_model_keys.remote())
    for key in inf_keys:
        if key not in trainer_keys:
            print(f"警告: 推理器中缺少训练器的键: {key}")
    for key in trainer_keys:
        if key not in inf_keys:
            print(f"警告: 训练器中缺少推理器的键: {key}")
    train_sig = ray.get(trainer_group[0].get_broadcast_signature.remote())
    infer_sig = ray.get(inference_pool[0].get_broadcast_signature.remote())
    if len(train_sig) != len(infer_sig):
        raise RuntimeError(f"训练器与推理器的广播签名长度不匹配: {len(train_sig)} vs {len(infer_sig)}")
    for i, (a, b) in enumerate(zip(train_sig, infer_sig)):
        if a != b:
            raise RuntimeError(f"First mismatch at idx: {i}, trainer: {a}, inference: {b}")
    print("广播签名验证通过。")

    broadcast_task = trainer_group[0].broadcast_weights.remote(BROADCAST_GROUP_NAME)
    receive_tasks = [inf.receive_and_update_weights.remote(BROADCAST_GROUP_NAME) for inf in inference_pool]
    ray.get([broadcast_task] + receive_tasks)
    print("初始权重已广播到所有推理器。")

    print("\n--- 步骤 4: 启动 Rollout Workers 进行数据收集 ---")
    for idx, w in enumerate(rollout_workers):
        debug_log(f"启动 RolloutWorker {idx}")
        w.run.remote()
    for idx, w in enumerate(eval_workers):
        debug_log(f"启动 EvaluationWorker {idx}")
        w.run.remote()

    print("\n--- 步骤 5: 等待远程经验池填充初始数据 ---")
    min_buffer_size_for_start = TRAIN_BATCH_SIZE * ACCUMULATION_STEPS
    assert min_buffer_size_for_start < REPLAY_CAPACITY, "初始填充量必须小于回放池总容量"
    while not all(size >= min_buffer_size_for_start for size in ray.get([rb.size.remote() for rb in replay_buffers])):
        sizes = ray.get([rb.size.remote() for rb in replay_buffers])
        print(f"等待所有经验池填充初始数据 (目标: {min_buffer_size_for_start})... (当前大小: {sizes})")
        time.sleep(5)
        # 额外调试：周期性打印经验池大小，便于确认是否在正常采样
        try:
            debug_log(f"[调试] 当前经验池大小: {sizes}")
        except Exception:
            pass
    # 最终确认：打印通过检查时的实际大小
    final_sizes = ray.get([rb.size.remote() for rb in replay_buffers])
    print(f"远程经验池已准备好，训练器将按需获取数据。(最终大小: {final_sizes})")


    print("\n--- 步骤 6: 开始主训练与同步循环 ---")
    start_time = time.time()
    last_log_time = time.time()
    last_log_global_step = 0
    global_step = 0
    while global_step < TRAIN_ITERS:
        t_train_start = time.time()
        train_tasks = [trainer.run_training_epoch.remote() for trainer in trainer_group]
        results = ray.get(train_tasks)
        _, _, _, _, _, _, global_step, _, _, _, _ = results[0]
        train_time = time.time() - t_train_start

        t_sync_start = time.time()
        broadcast_task = trainer_group[0].broadcast_weights.remote(BROADCAST_GROUP_NAME)
        receive_tasks = [inf.receive_and_update_weights.remote(BROADCAST_GROUP_NAME) for inf in inference_pool]
        ray.get([broadcast_task] + receive_tasks)
        sync_time = time.time() - t_sync_start

        if global_step > 0 and global_step % CKPT_EVERY_STEPS == 0:
            ray.get(trainer_group[0].save_agent.remote(CKPT_DIR, global_step))
        
        # ========== 导出诊断数据（用于离线绘制机制图）==========
        if global_step > 0 and global_step % DUMP_INTERVAL == 0:
            # 检查是否有待导出的数据
            perf_metrics_from_rank0 = results[0][-1]  # 获取 rank 0 的 perf_metrics
            dump_data = perf_metrics_from_rank0.get('dump_sample_data', None)
            if dump_data is not None:
                ray.get(trainer_group[0].dump_diagnostic_data.remote(
                    obs_sample=dump_data['obs'],
                    act_token_sample=dump_data['act_token'],
                    logits_old_sample=dump_data['logits_old'],
                    policy_version_sample=dump_data['policy_version'],
                    insert_step_sample=dump_data['insert_step'],
                    dump_dir=DUMP_DIR,
                    step=global_step
                ))

        current_time = time.time()
        if current_time - last_log_time > LOG_INTERVAL_SECONDS:
            all_stats = ray.get(stats_actor.get_stats.remote())

            elapsed_log_time = current_time - last_log_time
            steps_since_last_log = global_step - last_log_global_step
            training_speed_steps_per_sec = steps_since_last_log / elapsed_log_time if elapsed_log_time > 0 else 0.0

            timing_stats = all_stats.pop("_timings_", {})
            global_stats = all_stats.pop("_global_rollout_")
            eval_stats = all_stats.pop("_global_eval_")
            avg_return = global_stats["avg_return"]
            avg_ep_len = global_stats["avg_ep_len"]
            avg_success_rate = global_stats["avg_success_rate"]
            success_count = global_stats["success_count"]
            total_episodes = global_stats["total_episodes_processed"]
            total_env_steps = global_stats["total_env_steps"]
            avg_step_time = global_stats["avg_step_time"]

            eval_avg_return = eval_stats["avg_return"]
            eval_avg_ep_len = eval_stats["avg_ep_len"]
            eval_avg_success_rate = eval_stats["avg_success_rate"]
            eval_success_count = eval_stats["success_count"]
            eval_total_episodes = eval_stats["total_episodes_processed"]
            eval_env_steps = eval_stats["total_env_steps"]
            eval_avg_step_time = eval_stats["avg_step_time"]

            total_losses, p_losses, v_losses, e_losses, kl_losses, lrs_list, _, ents, avg_kl_divs, clip_ratios, perf_metrics_list = zip(*results)
            current_lrs = lrs_list[0]

            elapsed_time = current_time - start_time
            total_buffer_size = sum(ray.get([rb.size.remote() for rb in replay_buffers]))

            print(f"更新步 {global_step}/{TRAIN_ITERS} | 时间: {elapsed_time:.1f}s | "
                  f"全局平均奖励: {avg_return:.2f} | 全局平均幕长: {avg_ep_len:.1f} | Eval奖励: {eval_avg_return:.2f} | "
                  f"value loss: {np.mean(v_losses):.4f} | LR(V/P): {current_lrs['value']:.7f}/{current_lrs['policy']:.7f} | "
                  f"Episodes数量: {total_episodes:,} | Step平均时间: {avg_step_time:.3f}s")

            log_metrics = {}
            log_metrics['Train/Learning_Rate/Value'] = current_lrs['value']
            log_metrics['Train/Learning_Rate/Policy'] = current_lrs['policy']
            log_metrics['Loss/Total'] = np.mean(total_losses)
            log_metrics['Loss/Policy'] = np.mean(p_losses)
            log_metrics['Loss/Value'] = np.mean(v_losses)
            log_metrics['Loss/Entropy'] = np.mean(e_losses)
            log_metrics['Loss/KL'] = np.mean(kl_losses)

            log_metrics['Metrics/Entropy'] = np.mean(ents)
            log_metrics['Metrics/KL_Divergence'] = np.mean(avg_kl_divs)
            log_metrics['Metrics/Ineffective_Data_Ratio'] = np.mean(clip_ratios)  # 无效数据比例（梯度为 0 的样本比例，在 backward 后检查 ratio 的梯度）
            log_metrics['Metrics/Training_Speed_Steps_per_Sec'] = training_speed_steps_per_sec
            
            for metric_name, metric_value in timing_stats.items():
                log_metrics[f'Performance/{metric_name}'] = metric_value

            avg_policy_sample_time = np.mean([pm["policy_sample_time"] for pm in perf_metrics_list])
            avg_policy_prep_time = np.mean([pm["policy_prep_time"] for pm in perf_metrics_list])
            avg_policy_train_time = np.mean([pm["policy_train_time"] for pm in perf_metrics_list])
            
            log_metrics['Performance/policy_sample_time'] = avg_policy_sample_time
            log_metrics['Performance/policy_prep_time'] = avg_policy_prep_time
            log_metrics['Performance/policy_train_time'] = avg_policy_train_time
            log_metrics['Performance/train_time'] = train_time
            log_metrics['Performance/sync_time'] = sync_time
            log_metrics['Performance/train_time_total'] = time.time() - t_train_start
            diag_outside = perf_metrics_list[0].get("diag_outside_clip_ratio", None)
            diag_dead = perf_metrics_list[0].get("diag_dead_grad_ratio", None)
            diag_ess = perf_metrics_list[0].get("diag_ess_norm", None)
            diag_every = perf_metrics_list[0].get("diag_every_steps", DIAG_EVERY_STEPS)
            if diag_outside is not None:
                log_metrics['Diag/Outside_Clip_Ratio'] = diag_outside
            if diag_dead is not None:
                log_metrics['Diag/Dead_Grad_Ratio'] = diag_dead
            if diag_ess is not None:
                log_metrics['Diag/ESS_Norm'] = diag_ess
            if diag_every is not None:
                log_metrics['Diag/Diag_Every_Steps'] = diag_every
            
            # ========== 新增：诊断指标（Staleness、Ratio、ESS 等）==========
            # 3.1 Staleness
            if 'staleness_ver_mean' in perf_metrics_list[0]:
                log_metrics['Staleness/Version_Mean'] = perf_metrics_list[0]['staleness_ver_mean']
                log_metrics['Staleness/Version_P95'] = perf_metrics_list[0]['staleness_ver_p95']
                log_metrics['Staleness/Age_Steps_Mean'] = perf_metrics_list[0]['age_steps_mean']
                log_metrics['Staleness/Age_Steps_P95'] = perf_metrics_list[0]['age_steps_p95']
                if 'age_steps_max' in perf_metrics_list[0]:
                    log_metrics['Staleness/Age_Steps_Max'] = perf_metrics_list[0]['age_steps_max']
                
                # A. 分桶组成（绝对阈值）
                if 'staleness_old_frac_abs' in perf_metrics_list[0]:
                    log_metrics['Staleness/OldFrac_Abs'] = perf_metrics_list[0]['staleness_old_frac_abs']
                    log_metrics['Staleness/NewFrac_Abs'] = perf_metrics_list[0]['staleness_new_frac_abs']
                if 'staleness_old_gap_mean_abs' in perf_metrics_list[0]:
                    log_metrics['Staleness/OldGapMean_Abs'] = perf_metrics_list[0]['staleness_old_gap_mean_abs']
                    log_metrics['Staleness/OldGapP95_Abs'] = perf_metrics_list[0]['staleness_old_gap_p95_abs']
                
                # B. 相对陈旧度
                if 'staleness_ratio_mean' in perf_metrics_list[0]:
                    log_metrics['Staleness/RatioMean'] = perf_metrics_list[0]['staleness_ratio_mean']
                    log_metrics['Staleness/RatioP95'] = perf_metrics_list[0]['staleness_ratio_p95']
                if 'staleness_old_frac_ratio' in perf_metrics_list[0]:
                    log_metrics['Staleness/OldFrac_Ratio'] = perf_metrics_list[0]['staleness_old_frac_ratio']
                    log_metrics['Staleness/NewFrac_Ratio'] = perf_metrics_list[0]['staleness_new_frac_ratio']
            
            # 3.2 Ratio / log-ratio 分布
            if 'rho_mean' in perf_metrics_list[0]:
                log_metrics['Ratio/Rho_Mean'] = perf_metrics_list[0]['rho_mean']
                log_metrics['Ratio/Rho_P50'] = perf_metrics_list[0]['rho_p50']
                log_metrics['Ratio/Rho_P90'] = perf_metrics_list[0]['rho_p90']
                log_metrics['Ratio/Rho_P99'] = perf_metrics_list[0]['rho_p99']
                log_metrics['Ratio/Rho_Max'] = perf_metrics_list[0]['rho_max']
                log_metrics['Ratio/LogRho_Mean'] = perf_metrics_list[0]['logrho_mean']
                log_metrics['Ratio/AbsLogRho_P95'] = perf_metrics_list[0]['abs_logrho_p95']
            
            # 3.3 Clip fraction（PPO，向后兼容）
            if 'clip_frac' in perf_metrics_list[0]:
                log_metrics['Clip/Frac_Total'] = perf_metrics_list[0]['clip_frac']
                if 'clip_frac_new' in perf_metrics_list[0]:
                    log_metrics['Clip/Frac_New'] = perf_metrics_list[0]['clip_frac_new']
                if 'clip_frac_old' in perf_metrics_list[0]:
                    log_metrics['Clip/Frac_Old'] = perf_metrics_list[0]['clip_frac_old']
            
            # ========== 新增核心指标 1: PG Active/Dead Frac (hard clip) 或 Suppressed Frac (soft clip) ==========
            if 'pg_active_frac' in perf_metrics_list[0]:
                # Hard clip 模式
                log_metrics['PG/Active_Frac'] = perf_metrics_list[0]['pg_active_frac']
                log_metrics['PG/Dead_Frac'] = perf_metrics_list[0]['pg_dead_frac']
                if 'pg_active_frac_new' in perf_metrics_list[0]:
                    log_metrics['PG/Active_Frac_New'] = perf_metrics_list[0]['pg_active_frac_new']
                    log_metrics['PG/Dead_Frac_New'] = perf_metrics_list[0]['pg_dead_frac_new']
                if 'pg_active_frac_old' in perf_metrics_list[0]:
                    log_metrics['PG/Active_Frac_Old'] = perf_metrics_list[0]['pg_active_frac_old']
                    log_metrics['PG/Dead_Frac_Old'] = perf_metrics_list[0]['pg_dead_frac_old']
                # 相对阈值分桶
                if 'pg_active_frac_new_ratio' in perf_metrics_list[0]:
                    log_metrics['PG/Active_Frac_New_Ratio'] = perf_metrics_list[0]['pg_active_frac_new_ratio']
                    log_metrics['PG/Dead_Frac_New_Ratio'] = perf_metrics_list[0]['pg_dead_frac_new_ratio']
                if 'pg_active_frac_old_ratio' in perf_metrics_list[0]:
                    log_metrics['PG/Active_Frac_Old_Ratio'] = perf_metrics_list[0]['pg_active_frac_old_ratio']
                    log_metrics['PG/Dead_Frac_Old_Ratio'] = perf_metrics_list[0]['pg_dead_frac_old_ratio']
            
            # ✅ Soft clip 模式：区分两种指标
            if 'outside_clip_frac' in perf_metrics_list[0]:
                # 按 ratio 定义（与 PPO 可比）
                log_metrics['Soft/Outside_Clip_Frac'] = perf_metrics_list[0]['outside_clip_frac']
                if 'outside_clip_frac_new' in perf_metrics_list[0]:
                    log_metrics['Soft/Outside_Clip_Frac_New'] = perf_metrics_list[0]['outside_clip_frac_new']
                if 'outside_clip_frac_old' in perf_metrics_list[0]:
                    log_metrics['Soft/Outside_Clip_Frac_Old'] = perf_metrics_list[0]['outside_clip_frac_old']
            
            if 'suppressed_frac' in perf_metrics_list[0]:
                # 按权重阈值定义（更贴近 soft 机制）
                log_metrics['Soft/Suppressed_Frac'] = perf_metrics_list[0]['suppressed_frac']
                if 'suppressed_frac_new' in perf_metrics_list[0]:
                    log_metrics['Soft/Suppressed_Frac_New'] = perf_metrics_list[0]['suppressed_frac_new']
                if 'suppressed_frac_old' in perf_metrics_list[0]:
                    log_metrics['Soft/Suppressed_Frac_Old'] = perf_metrics_list[0]['suppressed_frac_old']
            
            # ========== 新增核心指标 2: 贡献权重 U ==========
            if 'u_mean' in perf_metrics_list[0]:
                log_metrics['Contribution/U_Mean'] = perf_metrics_list[0]['u_mean']
                log_metrics['Contribution/U_P50'] = perf_metrics_list[0]['u_p50']
                log_metrics['Contribution/U_P90'] = perf_metrics_list[0]['u_p90']
                log_metrics['Contribution/U_P99'] = perf_metrics_list[0]['u_p99']
                log_metrics['Contribution/U_Max'] = perf_metrics_list[0]['u_max']
                
                # 分桶统计（绝对阈值）
                if 'u_mean_new' in perf_metrics_list[0]:
                    log_metrics['Contribution/U_Mean_New'] = perf_metrics_list[0]['u_mean_new']
                    log_metrics['Contribution/U_P90_New'] = perf_metrics_list[0]['u_p90_new']
                if 'u_mean_old' in perf_metrics_list[0]:
                    log_metrics['Contribution/U_Mean_Old'] = perf_metrics_list[0]['u_mean_old']
                    log_metrics['Contribution/U_P90_Old'] = perf_metrics_list[0]['u_p90_old']
            
            # C. 旧数据贡献占比（核心机制证据）
            if 'contribution_old_u_share' in perf_metrics_list[0]:
                log_metrics['Contribution/OldUShare'] = perf_metrics_list[0]['contribution_old_u_share']
                log_metrics['Contribution/NewUShare'] = perf_metrics_list[0]['contribution_new_u_share']
            if 'contribution_old_u_share_ratio' in perf_metrics_list[0]:
                log_metrics['Contribution/OldUShare_Ratio'] = perf_metrics_list[0]['contribution_old_u_share_ratio']
                log_metrics['Contribution/NewUShare_Ratio'] = perf_metrics_list[0]['contribution_new_u_share_ratio']
            
            # C3. 基于 |u*A| 的梯度贡献占比（更直接反映对更新的实际贡献）
            if 'contribution_old_u_share_abs_grad_proxy' in perf_metrics_list[0]:
                log_metrics['Contribution/OldUShare_AbsGradProxy'] = perf_metrics_list[0]['contribution_old_u_share_abs_grad_proxy']
                log_metrics['Contribution/NewUShare_AbsGradProxy'] = perf_metrics_list[0]['contribution_new_u_share_abs_grad_proxy']
            if 'contribution_old_u_share_abs_grad_proxy_ratio' in perf_metrics_list[0]:
                log_metrics['Contribution/OldUShare_AbsGradProxy_Ratio'] = perf_metrics_list[0]['contribution_old_u_share_abs_grad_proxy_ratio']
                log_metrics['Contribution/NewUShare_AbsGradProxy_Ratio'] = perf_metrics_list[0]['contribution_new_u_share_abs_grad_proxy_ratio']
            
            # ========== 新增核心指标 3: ESS_Eff（基于有效贡献）==========
            if 'ess_eff' in perf_metrics_list[0]:
                log_metrics['ESS/ESS_Eff'] = perf_metrics_list[0]['ess_eff']
                log_metrics['ESS/ESS_Eff_Norm'] = perf_metrics_list[0]['ess_eff_norm']
                
                # 分桶统计（绝对阈值）- 关键证据
                if 'ess_eff_norm_new' in perf_metrics_list[0]:
                    log_metrics['ESS/ESS_Eff_Norm_New'] = perf_metrics_list[0]['ess_eff_norm_new']
                if 'ess_eff_norm_old' in perf_metrics_list[0]:
                    log_metrics['ESS/ESS_Eff_Norm_Old'] = perf_metrics_list[0]['ess_eff_norm_old']
                if 'ess_eff_norm_new_abs' in perf_metrics_list[0]:
                    log_metrics['ESS/ESS_Eff_Norm_New_Abs'] = perf_metrics_list[0]['ess_eff_norm_new_abs']
                if 'ess_eff_norm_old_abs' in perf_metrics_list[0]:
                    log_metrics['ESS/ESS_Eff_Norm_Old_Abs'] = perf_metrics_list[0]['ess_eff_norm_old_abs']
                
                # 分桶统计（相对阈值）
                if 'ess_eff_norm_new_ratio' in perf_metrics_list[0]:
                    log_metrics['ESS/ESS_Eff_Norm_New_Ratio'] = perf_metrics_list[0]['ess_eff_norm_new_ratio']
                if 'ess_eff_norm_old_ratio' in perf_metrics_list[0]:
                    log_metrics['ESS/ESS_Eff_Norm_Old_Ratio'] = perf_metrics_list[0]['ess_eff_norm_old_ratio']
            
            # ========== 新增核心指标 4: NearZero_U_Frac ==========
            if 'nearzero_u_frac' in perf_metrics_list[0]:
                log_metrics['Contribution/NearZero_U_Frac'] = perf_metrics_list[0]['nearzero_u_frac']
                # D1) 分桶统计（绝对阈值）- 核心机制证据
                if 'nearzero_u_frac_new' in perf_metrics_list[0]:
                    log_metrics['Contribution/NearZero_U_Frac_New'] = perf_metrics_list[0]['nearzero_u_frac_new']
                if 'nearzero_u_frac_old' in perf_metrics_list[0]:
                    log_metrics['Contribution/NearZero_U_Frac_Old'] = perf_metrics_list[0]['nearzero_u_frac_old']
                # 分桶统计（相对阈值）
                if 'nearzero_u_frac_new_ratio' in perf_metrics_list[0]:
                    log_metrics['Contribution/NearZero_U_Frac_New_Ratio'] = perf_metrics_list[0]['nearzero_u_frac_new_ratio']
                if 'nearzero_u_frac_old_ratio' in perf_metrics_list[0]:
                    log_metrics['Contribution/NearZero_U_Frac_Old_Ratio'] = perf_metrics_list[0]['nearzero_u_frac_old_ratio']
            
            # ========== 新增核心指标 5: WeightShare（数据贡献占比）==========
            if 'weight_share_old' in perf_metrics_list[0]:
                log_metrics['Contribution/Weight_Share_Old'] = perf_metrics_list[0]['weight_share_old']
            if 'weight_share_new' in perf_metrics_list[0]:
                log_metrics['Contribution/Weight_Share_New'] = perf_metrics_list[0]['weight_share_new']
            
            # ========== 新增：Structured Advantage 诊断 ==========
            if 'adv_struct_loss' in perf_metrics_list[0]:
                log_metrics['AdvStruct/Loss'] = perf_metrics_list[0]['adv_struct_loss']
                log_metrics['AdvStruct/Weight_Entropy'] = perf_metrics_list[0]['adv_w_entropy']
                log_metrics['AdvStruct/Weight_Std'] = perf_metrics_list[0]['adv_w_std']
                log_metrics['AdvStruct/Weight_Max'] = perf_metrics_list[0]['adv_w_max']
                
                # Part 3: 新增诊断指标（AdvStruct 专属）
                if 'adv_w_corr_abslogrho' in perf_metrics_list[0]:
                    log_metrics['AdvStruct/adv_w_corr_abslogrho'] = perf_metrics_list[0]['adv_w_corr_abslogrho']
                if 'adv_w_weighted_abslogrho' in perf_metrics_list[0]:
                    log_metrics['AdvStruct/adv_w_weighted_abslogrho'] = perf_metrics_list[0]['adv_w_weighted_abslogrho']
                if 'adv_w_ent_violation' in perf_metrics_list[0]:
                    log_metrics['AdvStruct/adv_w_ent_violation'] = perf_metrics_list[0]['adv_w_ent_violation']
                if 'adv_w_ent_pen' in perf_metrics_list[0]:
                    log_metrics['AdvStruct/adv_w_ent_pen'] = perf_metrics_list[0]['adv_w_ent_pen']
            
            # B1) Per-dim abslogrho（通用诊断，不依赖 AdvStruct）
            if 'abslogrho_mean' in perf_metrics_list[0]:
                log_metrics['Ratio/AbsLogRho_Mean'] = perf_metrics_list[0]['abslogrho_mean']
            for d in range(ACTION_DIM):
                key = f'abslogrho_perdim_{d}'
                if key in perf_metrics_list[0]:
                    log_metrics[f'PerDim/AbsLogRho_Dim{d}'] = perf_metrics_list[0][key]
            
            # Part 4: AuxAdv logs
            aux_mse = perf_metrics_list[0].get("aux_adv_mse", None)
            if aux_mse is not None:
                log_metrics['AuxAdv/MSE'] = float(np.mean([pm.get("aux_adv_mse", 0.0) for pm in perf_metrics_list]))
                log_metrics['AuxAdv/Corr'] = float(np.mean([pm.get("aux_adv_corr", 0.0) for pm in perf_metrics_list]))
                log_metrics['AuxAdv/PairAbsShare'] = float(np.mean([pm.get("aux_pair_abs_share", 0.0) for pm in perf_metrics_list]))
                log_metrics['AuxAdv/PairAbsMean'] = float(np.mean([pm.get("aux_pair_abs_mean", 0.0) for pm in perf_metrics_list]))
                log_metrics['AuxAdv/UniAbsMean'] = float(np.mean([pm.get("aux_uni_abs_mean", 0.0) for pm in perf_metrics_list]))
                # B2) Delta Corr & R²
                if 'aux_delta_corr' in perf_metrics_list[0]:
                    log_metrics['AuxAdv/DeltaCorr_FullVsUniOnly'] = float(np.mean([pm.get("aux_delta_corr", 0.0) for pm in perf_metrics_list]))
                if 'aux_r_squared' in perf_metrics_list[0]:
                    log_metrics['AuxAdv/R_Squared'] = float(np.mean([pm.get("aux_r_squared", 0.0) for pm in perf_metrics_list]))
                if 'aux_topk_pair_share' in perf_metrics_list[0]:
                    log_metrics['AuxAdv/TopKPairShare'] = float(np.mean([pm.get("aux_topk_pair_share", 0.0) for pm in perf_metrics_list]))
                # B2) 成功/关键状态 vs 失败状态的 pair 强度
                if 'aux_pair_high_adv' in perf_metrics_list[0]:
                    log_metrics['AuxAdv/PairAbsMean_HighAdv'] = float(np.mean([pm.get("aux_pair_high_adv", 0.0) for pm in perf_metrics_list]))
                if 'aux_pair_low_adv' in perf_metrics_list[0]:
                    log_metrics['AuxAdv/PairAbsMean_LowAdv'] = float(np.mean([pm.get("aux_pair_low_adv", 0.0) for pm in perf_metrics_list]))
            
            # 3.5 ESS (Effective Sample Size，向后兼容)
            if 'ess' in perf_metrics_list[0]:
                log_metrics['ESS/ESS'] = perf_metrics_list[0]['ess']
                log_metrics['ESS/ESS_Norm'] = perf_metrics_list[0]['ess_norm']
            
            # B1) TailContribution (旧数据利用：top 1% |logρ| 样本贡献占比)
            if 'tail_contribution' in perf_metrics_list[0]:
                log_metrics['Contribution/TailContribution'] = perf_metrics_list[0]['tail_contribution']

            log_metrics['Rollout/Average_Return'] = avg_return
            log_metrics['Rollout/Average_Episode_Length'] = avg_ep_len
            log_metrics['Rollout/Average_Success_Rate'] = avg_success_rate
            log_metrics['Rollout/Success_Count'] = success_count
            
            log_metrics['Eval/Average_Return'] = eval_avg_return
            log_metrics['Eval/Average_Episode_Length'] = eval_avg_ep_len
            log_metrics['Eval/Average_Success_Rate'] = eval_avg_success_rate
            log_metrics['Eval/Success_Count'] = eval_success_count
            
            # ========== A1) 泛化一致性：Train-Eval Gap（核心证据）==========
            if avg_return > 0 and eval_avg_return > 0:
                gap_absolute = avg_return - eval_avg_return
                gap_relative = gap_absolute / (abs(avg_return) + 1e-8)
                log_metrics['Gap/RolloutMinusEval_Absolute'] = gap_absolute
                log_metrics['Gap/RolloutMinusEval_Relative'] = gap_relative

            log_metrics['System/Replay_Buffer_Size_Total'] = total_buffer_size
            log_metrics['System/Total_Episodes_Processed'] = total_episodes
            log_metrics['System/Total_Env_Steps'] = total_env_steps
            log_metrics['System/Avg_Step_Time'] = avg_step_time
            log_metrics['System/Eval_Total_Episodes_Processed'] = eval_total_episodes
            log_metrics['System/Eval_Total_Env_Steps'] = eval_env_steps
            log_metrics['System/Eval_Avg_Step_Time'] = eval_avg_step_time
            log_metrics['System/Active_Rollout_Actors'] = global_stats.get("active_actor_count", 0)
            log_metrics['System/Total_Samples_Produced'] = global_stats.get("total_samples_produced", 0)

            for env_name, env_stats in all_stats.items():
                if env_name.startswith("eval_"):
                    tag_prefix = f"Eval/{env_name.replace('eval_', '')}"
                    log_metrics[f'{tag_prefix}/Average_Return'] = env_stats['avg_return']
                    log_metrics[f'{tag_prefix}/Average_Episode_Length'] = env_stats['avg_ep_len']
                    log_metrics[f'{tag_prefix}/Success_Rate'] = env_stats['avg_success_rate']
                    log_metrics[f'{tag_prefix}/Total_Episodes'] = env_stats['total_episodes']
                else:
                    tag_prefix = f"Rollout/{env_name}"
                    log_metrics[f'{tag_prefix}/Average_Return'] = env_stats['avg_return']
                    log_metrics[f'{tag_prefix}/Average_Episode_Length'] = env_stats['avg_ep_len']
                    log_metrics[f'{tag_prefix}/Success_Rate'] = env_stats['avg_success_rate']
                    log_metrics[f'{tag_prefix}/Total_Episodes'] = env_stats['total_episodes']

            for k, v in log_metrics.items():
                writer.add_scalar(k, v, global_step)
            swanlab.log(log_metrics, step=global_step)
            diag_img = perf_metrics_list[0].get("diag_old_new_prob_image", None)
            if diag_img is not None:
                diag_corr = perf_metrics_list[0].get("diag_old_new_prob_corr", float("nan"))
                try:
                    swanlab.log({
                        "Diag/Old_vs_New_Prob_Scatter": swanlab.Image(
                            diag_img,
                            caption=f"step={global_step}, corr={diag_corr:.4f}"
                        )
                    }, step=global_step)
                except Exception as e:
                    print(f"[Warn] SwanLab 图像记录失败: {e}")

            last_log_time = current_time
            last_log_global_step = global_step

    print(f"\n成功完成 {TRAIN_ITERS} 次训练与同步循环！")
    writer.close()
    ray.shutdown()


if __name__ == "__main__":
    main()