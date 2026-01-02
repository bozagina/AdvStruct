import os
os.environ["MUJOCO_GL"] = "osmesa"           # 强制软件渲染
os.environ["PYOPENGL_PLATFORM"] = "osmesa"   # 保险起见，给 PyOpenGL 也指明
# 设置临时文件目录，避免磁盘I/O瓶颈
os.environ["TMPDIR"] = "/dev/shm"
# 为了让 Ray 能看到所有可用的 GPU，我们在脚本开头设置。
os.environ["CUDA_VISIBLE_DEVICES"] = "1, 2, 3"
# 防止 transformers 库的 tokenizer 并行化警告
# os.environ["TOKENIZERS_PARALLELISM"] = "false"

import time
import random
import asyncio
from collections import deque, defaultdict
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass
from datetime import datetime
import math

import numpy as np

import ray
import torch
import torch.distributions
from torch.distributions import kl
import deepspeed
import torch.distributed as distributed 
from torch.utils.tensorboard import SummaryWriter

# Optional logging dependencies
try:
    import swanlab  # type: ignore
    SWANLAB_AVAILABLE = True
except Exception:
    swanlab = None  # type: ignore
    SWANLAB_AVAILABLE = False

# OpenVLA 组件与常量
# zzq1120 单独从openvla_utils取出这两个方法
from experiments.robot.sole_utils import (
    get_processor,
)
from rl.metaworld_env import MetaWorldWrapperDiscrete
# from prismatic.vla.constants import NUM_ACTIONS_CHUNK
# Meta-World 的动作维度是 4，不是 LIBERO 的 7
ACTION_DIM = 4
from experiments.robot.libero.libero_utils import GenerateConfig
# from rl.actor_critic_model_discrete import ActorCritic
# from rl.policies.cnn_actor_critic import CNNActorCritic
from rl.policies.mlp_actor_critic import MLPActorCritic
from rl.utils import prepare_one_obs
# 训练/推理通信（保持接口不变）
from ds_com import TrainerActorCom, InferenceActorCom
from rl.com_utils import find_free_port

# ================================================================
# 0. 超参数与配置
# ================================================================
# Meta-World benchmark 标识（用于日志与归一化 key）
BENCHMARK = "metaworld_mt1"

# 分布式系统参数
NUM_TRAINER_GPUS = 2
NUM_INFERENCE_ACTORS = 1
# rollout_workers数量越多，replay buffer中的数据越新鲜
NUM_ROLLOUT_WORKERS = 20
NUM_EVAL_WORKERS = 10
ROLLOUT_LOCAL_BUF = 64
INFERENCE_BATCH = 16
INFERENCE_TIMEOUT_MS = 300
REPLAY_CAPACITY = 1000
TRAIN_BATCH_SIZE = 512
ACCUMULATION_STEPS = 1
TRAIN_ITERS = 30000

# Checkpoint
CKPT_DIR = f"/cpfs01/liuwei_workspace/models/finetune_rl"
CKPT_EVERY_STEPS = 5000   # 每 N 个训练步保存一次

# PPO
GAMMA = 0.99
LAMBDA = 0.95
CLIP_EPS = 0.2
VF_COEF = 0.5
ENT_COEF = 0.01 # 1203 zzq
KL_COEF = 0.1

# 奖励缩放（Meta-World 奖励很大，需要缩小以稳定训练）
REWARD_SCALE = 0.01

# ================================================================
# 学习率调度参数
# ================================================================
VALUE_LR = 1e-3  # 提高 value LR 以更快适应大的 target 值
POLICY_LR = 3e-5  # 同时适当提高 policy LR（MLP 模型可以用更大的 LR）
VALUE_WARMUP_STEPS = 500
POLICY_WARMUP_STEPS = 500
POLICY_TRAIN_START_STEP = 500 # 策略网络从第500个 *更新步* 开始训练

# 日志
MOVING_AVG_WINDOW = 1000
LOG_INTERVAL_SECONDS = 10

# 通信组
BROADCAST_GROUP_NAME = "trainer_to_inference_broadcast"

# OpenVLA 加载配置
USE_BF16: bool = True
TORCH_DTYPE = torch.bfloat16 if USE_BF16 else torch.float32

# ================================================================
# 数据结构 更新经验数据结
# ================================================================
@dataclass
class Experience:
    obs: Dict[str, torch.Tensor]            # prepare_one_obs 的结果（CPU tensors）
    action_token: np.ndarray                # 采样的离散动作 token (shape: [ACTION_DIM,])
    advantage: float
    behaviour_logits: np.ndarray            # 行为策略的 logits (shape: [ACTION_DIM, VOCAB_SIZE])
    value_target: float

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
        all_returns, all_lengths, all_step_times = [], [], []
        total_episodes_processed = 0
        total_env_steps = 0
        
        eval_returns, eval_lengths, eval_step_times = [], [], []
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
            else:
                total_episodes_processed += env_data["total_episodes_processed"]
                total_env_steps += env_data["total_env_steps"]
                all_returns.extend(env_data["episode_returns"])
                all_lengths.extend(env_data["episode_lengths"])
                all_step_times.extend(env_data["step_times"])

        per_env_stats["_global_rollout_"] = {
            "avg_return": np.mean(all_returns) if all_returns else 0.0,
            "avg_ep_len": np.mean(all_lengths) if all_lengths else 0.0,
            "avg_step_time": np.mean(all_step_times) if all_step_times else 0.0,
            "total_episodes_processed": total_episodes_processed,
            "total_env_steps": total_env_steps,
            "total_samples_produced": self.total_samples_produced,
            "active_actor_count": self.get_active_actor_count()
        }
        per_env_stats["_global_eval_"] = {
            "avg_return": np.mean(eval_returns) if eval_returns else 0.0,
            "avg_ep_len": np.mean(eval_lengths) if eval_lengths else 0.0,
            "avg_step_time": np.mean(eval_step_times) if eval_step_times else 0.0,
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
    def __init__(self, capacity=REPLAY_CAPACITY):
        self.buffer = deque(maxlen=capacity)
        print(f"[ReplayBufferActor] 初始化完成，容量: {capacity}", flush=True)

    def add_batch(self, batch: List[Experience]):
        self.buffer.extend(batch)

    def size(self):
        return len(self.buffer)
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        # obs 是 prepare_one_obs 的字典，不能 stack，保持 list 返回
        obs_list = [b.obs for b in batch]
        action_token = np.stack([b.action_token for b in batch])
        adv = np.asarray([b.advantage for b in batch], np.float32)
        logits_old = np.stack([b.behaviour_logits for b in batch])
        v_targ = np.asarray([b.value_target for b in batch], np.float32)
        return obs_list, action_token, adv, logits_old, v_targ

class BaseWorkerActor:
    """rollout 和 eval worker 的共享逻辑。"""
    def __init__(self, infer, replay, wid, stats_actor, benchmark_name=BENCHMARK):
        self.infer = infer
        self.replay = replay
        self.stats_actor = stats_actor
        self.benchmark_name = benchmark_name
        # from rl.libero_env import LiberoEnvWrapper
        # 修改成使用metaworld环境
        # from rl.metaworld_env import MetaWorldEnvWrapper
        from rl.metaworld_env import MetaWorldWrapperDiscrete

        self.num_tasks = 1
        # print(f"BaseWorker {wid}: 正在初始化 {self.num_tasks} 个 Libero 环境...")
        print(f"BaseWorker {wid}: 正在初始化 {self.num_tasks} 个 MetaWorld 环境...")
        # self.envs = [
        #     LiberoEnvWrapper(
        #         benchmark_name=self.benchmark_name,
        #         task_id=i,
        #         image_size=224,
        #         render_mode="rgb_array"
        #     ) for i in range(self.num_tasks)]
        self.envs = [
            MetaWorldWrapperDiscrete(
                env_name="reach-v3",
                bins=256
            ) for _ in range(self.num_tasks)]
        print(f"BaseWorker {wid}: 环境初始化完成。")
        
        self.env = None
        self.current_env_idx = -1
        self.wid = wid
        self.task_description = "test: task_description"
        self.current_env_name = "test: current_env_name"
        # self.task_description = self.env.task_description
        # self.current_env_name = self.env.get_name() TODO 到时候加上

@ray.remote
class RolloutWorkerActor(BaseWorkerActor):
    def __init__(self, infer, replay, wid, stats_actor, benchmark_name=BENCHMARK):
        super().__init__(infer, replay, wid, stats_actor, benchmark_name)
        self.env_outcome = [deque(maxlen=100) for _ in range(self.num_tasks)]
        self.local_buffer = []

    def _reset_and_select_env(self, seed: Optional[int] = None) -> Tuple[Dict, Dict]:
        failure_counts = np.array([sum(history) for history in self.env_outcome])
        env_weights = failure_counts + 1
        probabilities = env_weights / np.sum(env_weights)
        self.current_env_idx = np.random.choice(self.num_tasks, p=probabilities)
        self.env = self.envs[self.current_env_idx]
        obs, info = self.env.reset(seed=seed)
        return obs, info

    def run(self):
        try:
            current_seed = int(time.time() * 1000) + self.wid + os.getpid()
            obs, info = self._reset_and_select_env(seed=current_seed)
            reward_sum, time_start, step_count_total = 0.0, time.time(), 0
            while True:
                inputs_t = obs
                action_env, action_token, logits, value = ray.get(self.infer.request.remote(inputs_t, deterministic=False))
                done = False
                # for i in range(len(action_env)):
                #     single_action = action_env[i]
                #     nxt, r, term, trunc, info = self.env.step(single_action)
                #     reward_sum += r
                #     chunk_reward += r * REWARD_SCALE
                #     step_count_total += 1
                #     if term or trunc: done = True; break
                # zzq1205目前的action_env是单个动作，直接使用
                nxt, r, term, trunc, info = self.env.step(action_env)
                reward_sum += r
                reward_scaled = r * REWARD_SCALE
                step_count_total += 1
                if term or trunc: done = True; break
                self.local_buffer.append((inputs_t, action_token, reward_scaled, logits, value))
                obs = nxt

                if done:
                    step_time = (time.time() - time_start) / max(step_count_total, 1)
                    success = float(info.get('is_success', 0.0))
                    self.env_outcome[self.current_env_idx].append(1.0 - success)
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
                    if self.local_buffer: self._process_traj(self.local_buffer, 0.0)
                    self.local_buffer.clear()
                    current_seed = int(time.time() * 1000) + self.wid + os.getpid()
                    obs, info = self._reset_and_select_env(seed=current_seed)
                    time_start, step_count_total = time.time(), 0
                elif len(self.local_buffer) == ROLLOUT_LOCAL_BUF + 1:
                    _, _, _, _, bootstrap_val = self.local_buffer[-1]
                    self._process_traj(self.local_buffer[:-1], bootstrap_val)
                    self.local_buffer = [self.local_buffer[-1]]
        except Exception as e: import traceback; print(f"[ERROR] RolloutWorker {self.wid} run() 崩溃: {e}", flush=True); traceback.print_exc(); raise

    def _process_traj(self, traj_segment, bootstrap_val):
        rets, advs = [], []
        gae = 0.0
        for i in reversed(range(len(traj_segment))):
            _, _, r, _, v = traj_segment[i]
            nv = bootstrap_val if i == len(traj_segment) - 1 else traj_segment[i+1][4]
            delta = r + GAMMA * nv - v
            gae = delta + GAMMA * LAMBDA * gae
            advs.append(gae)
            rets.append(gae + v)
        advs.reverse(); rets.reverse()
        advs_np = np.array(advs, dtype=np.float32)

        batch: List[Experience] = []
        for i, (s, a_token, _, logits, _) in enumerate(traj_segment):
            batch.append(
                Experience(
                    obs=s,
                    action_token=a_token.astype(np.int64), # token 是整数
                    advantage=float(advs_np[i]),
                    behaviour_logits=logits.astype(np.float32),
                    value_target=float(rets[i]),
                )
            )
        self.replay.add_batch.remote(batch)

@ray.remote
class EvaluationWorkerActor(BaseWorkerActor):
    def __init__(self, infer, wid, stats_actor, benchmark_name=BENCHMARK):
        super().__init__(infer, None, wid, stats_actor, benchmark_name)
        print(f"EvaluationWorker {self.wid}: 环境初始化完成。")

    def _reset_and_select_env(self, seed: Optional[int] = None) -> Tuple[Dict, Dict]:
        self.current_env_idx = (self.current_env_idx + 1) % self.num_tasks
        self.env = self.envs[self.current_env_idx]
        obs, info = self.env.reset(seed=seed)
        # self.task_description = self.env.task_description
        # self.current_env_name = self.env.get_name()
        self.task_description = "test: task_description"
        self.current_env_name = "test: current_env_name"
        return obs, info

    def run(self):
        try:
            current_seed = int(time.time() * 1000) + os.getpid() + random.randint(0, 10000)
            obs, info = self._reset_and_select_env(seed=current_seed)
            while True:
                reward_sum, time_start, step_count_total, done = 0.0, time.time(), 0, False
                while not done:
                    inputs_t = obs
                    action_env, _, _, _ = ray.get(self.infer.request.remote(inputs_t, deterministic=True)) # Debug 先改成随机策略
                    # for i in range(len(action_env)):
                    #     single_action = action_env[i]
                    #     obs, r, term, trunc, info = self.env.step(single_action)
                    #     reward_sum += r; step_count_total += 1
                    #     if term or trunc: done = True; break
                    # zzq1205目前的action_env是单个动作，直接使用
                    obs, r, term, trunc, info = self.env.step(action_env)
                    reward_sum += r
                    step_count_total += 1
                    if term or trunc: done = True; break
                step_time = (time.time() - time_start) / max(step_count_total, 1)
                success = float(info.get('is_success', 0.0))
                self.stats_actor.add_episode_return.remote(
                    f"eval_{self.current_env_name}",
                    reward_sum,
                    step_time,
                    step_count_total,
                    success,
                    actor_id=None,
                    step_num=step_count_total,
                )
                current_seed = int(time.time() * 1000) + os.getpid() + random.randint(0, 10000)
                obs, info = self._reset_and_select_env(seed=current_seed)
        except Exception as e: import traceback; print(f"[ERROR] EvaluationWorker {self.wid} run() 崩溃: {e}", flush=True); traceback.print_exc(); raise


# ================================================================
# 3. 推理器 (InferenceActor)
# ================================================================
@ray.remote(num_gpus=1)
class InferenceActor(InferenceActorCom):
    def __init__(self, actor_id, stats_actor):
        super().__init__()
        self.actor_id = actor_id
        print(f"InferenceActor {actor_id}: 正在加载 MLP ActorCritic...")
        self.model = MLPActorCritic(
            torch_dtype=TORCH_DTYPE,
            state_dim=39,  # Meta-World 状态维度
            action_dim=ACTION_DIM,  # 4
            n_action_bins=256
        )
        self.model.cuda()
        self.model.eval()
        self.stats_actor = stats_actor

        self.batch_size = INFERENCE_BATCH
        self.timeout_sec = INFERENCE_TIMEOUT_MS / 1000.0
        self.requests, self.promises = [], []
        self.last_process_time = time.time()

        loop = asyncio.get_event_loop()
        self._bg_task = loop.create_task(self._loop())
        self._bg_task.add_done_callback(self._on_bg_task_done)
        print(f"InferenceActor {self.actor_id} 初始化于 GPU: {ray.get_gpu_ids()} (批次超时: {INFERENCE_TIMEOUT_MS}ms)")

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

    async def request(self, inputs_t: Dict[str, torch.Tensor], deterministic: bool = False):
        loop = asyncio.get_event_loop()
        fut = loop.create_future()
        self.requests.append((inputs_t, deterministic))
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
            
            inputs_list = [r[0] for r in requests_to_process]
            deterministic_flags = [r[1] for r in requests_to_process]
            t_loop_start = time.time()
            try:
                
                inputs_batch = self.model.prepare_inputs_batch(inputs_list)
                with torch.inference_mode():
                    # 1. 前向传播获取 logits 和 value
                    action_logits, value = self.model(inputs_batch)

                    # 2. 后处理以采样动作 tokens 和离散动作
                    _, action_tokens, discrete_actions = self.model.post_process(action_logits, deterministic=deterministic_flags)
                    
                    # action_tokens 的形状是 (B, ACTION_DIM) - torch.Tensor
                    # discrete_actions 的形状是 (B, ACTION_DIM) - np.ndarray，范围 [0, n_action_bins-1]
                    action_tokens_np = action_tokens.cpu().numpy()

                    # action_logits 的形状是 (B, ACTION_DIM, VocabSize)
                    logits = action_logits.to(torch.float32).cpu().numpy()
                    
                    values = value.to(torch.float32).cpu().numpy()

                # 为每个请求返回单个样本的数据
                for i in range(len(promises_to_process)):
                    # discrete_actions[i] 是单个样本的离散动作，需要转换为 list[int] 格式
                    discrete_action_i = discrete_actions[i].tolist()  # (ACTION_DIM,) -> list[int]
                    action_token_i = action_tokens_np[i]  # (ACTION_DIM,)
                    logits_i = logits[i]  # (ACTION_DIM, VocabSize)
                    value_i = values[i]  # scalar
                    
                    promises_to_process[i].set_result((
                        discrete_action_i,     # 离散动作 list[int]，可直接传给 MetaWorldWrapperDiscrete.step()
                        action_token_i,        # 离散动作 token (ACTION_DIM,)
                        logits_i,              # 对应的 logits (ACTION_DIM, VocabSize)
                        value_i                # 价值估计 (scalar)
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
    
    def forward_test(self):
        return  # TODO 测试用，后续删除 
        import pickle
        with open("experiments/robot/libero/sample_libero_spatial_observation.pkl", "rb") as file:
            observation = pickle.load(file)
        inputs_t = prepare_one_obs(self.cfg, self.processor, observation, observation['task_description'], TORCH_DTYPE)
        inputs_batch = self.model.prepare_inputs_batch([inputs_t])
        with torch.no_grad():
            action_logits, value = self.model(inputs_batch)
        return action_logits, value
    

# ================================================================
# 4. 训练器 (TrainerActor)
# ================================================================
@ray.remote(num_gpus=1)
class TrainerActor(TrainerActorCom):
    def __init__(self, rank, world_size, replay_buffer):
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        self.replay_buffer = replay_buffer
        self.model = None
        self.optimizer = None
        self.base_model = None
        self.data_dtype = None
        self.next_ready_batch: Optional[Tuple] = None
        self.data_fetching_task = None
        self.super_batch_size = TRAIN_BATCH_SIZE * ACCUMULATION_STEPS
        self.global_step = 0

        print(f"TrainerActor Rank {self.rank} 初始化于 GPU: {ray.get_gpu_ids()}")

    def get_model_keys(self):
        if self.model is None:
            print("模型尚未初始化。请先调用 setup_deepspeed_group()。")
            return {}
        module = self.model.module if hasattr(self.model, "module") else self.model
        sd = module.state_dict()
        res = {k: float(v.abs().sum().item()) for k, v in sd.items()}
        return res

    def get_node_ip(self):
        return ray.util.get_node_ip_address()

    def setup_deepspeed_group(self, master_addr, master_port):
        os.environ["RANK"] = str(self.rank)
        os.environ["WORLD_SIZE"] = str(self.world_size)
        os.environ["MASTER_ADDR"] = master_addr
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["LOCAL_RANK"] = "0"
        deepspeed.init_distributed(dist_backend="nccl")

        print(f"Trainer {self.rank}: 正在加载 MLP ActorCritic...")
        model = MLPActorCritic(
            torch_dtype=TORCH_DTYPE,
            state_dim=39,  # Meta-World 状态维度
            action_dim=ACTION_DIM,  # 4
            n_action_bins=256
        )
        self.base_model = model

        # 参数分组（与之前代码一致）
        param_groups = self.base_model.get_parameter_groups()
        optimizer_params = [
            {"params": pg["params"], "name": pg["name"], "lr": POLICY_LR if pg["name"] == "policy" else VALUE_LR}
            for pg in param_groups
        ]
        
        ds_config = {
            "train_micro_batch_size_per_gpu": TRAIN_BATCH_SIZE,
            "gradient_accumulation_steps": ACCUMULATION_STEPS,
            "optimizer": {"type": "AdamW", "params": {}},
            "bf16": {"enabled": USE_BF16},
            "zero_optimization": {
                "stage": 2, "allgather_partitions": True, "allgather_bucket_size": 5e8,
                "reduce_scatter": True, "reduce_bucket_size": 5e8, "overlap_comm": True,
                "contiguous_gradients": True
            },
            "gradient_clipping": 1.0,
        }

        if ds_config.get("bf16", {}).get("enabled", False): self.data_dtype = torch.bfloat16
        else: self.data_dtype = torch.float32

        self.model, self.optimizer, _, _ = deepspeed.initialize(model=model, config=ds_config, model_parameters=optimizer_params)
        print(f"TrainerActor Rank {self.rank}: DeepSpeed 训练组 (ZeRO-2) 初始化完成。")

        self.data_fetching_task = asyncio.get_event_loop().create_task(self._data_fetching_loop())

        n_total = sum(p.numel() for p in model.parameters())
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"总参数量: {n_total:,}, 可训练参数量: {n_trainable:,}")

    async def save_agent(self, ckpt_dir: str, step: int):
        """
        只在 rank-0 上调用。调用 ActorCritic 内部的 save_model
        """
        os.makedirs(ckpt_dir, exist_ok=True)
        self.base_model.save_model(ckpt_dir, epoch=step)
        print(f"[Trainer {self.rank}] 已保存 checkpoint -> {ckpt_dir}/agent_lora_epoch_{step}, agent_extra_layers_epoch_{step}.pt")

    def _get_current_lr(self, current_step: int, peak_lr: float, warmup_steps: int, total_steps: int, start_step: int = 0) -> float:
        if current_step < start_step: return 0.0
        effective_step = current_step - start_step
        if effective_step < warmup_steps: return peak_lr * (effective_step / warmup_steps)
        progress = (effective_step - warmup_steps) / (total_steps - start_step - warmup_steps)
        progress = min(progress, 1.0)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return peak_lr * cosine_decay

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

                t_sample_start = time.time()
                obs_list, action_token_np, adv_np, logits_old_np, v_targ_np = \
                    await self.replay_buffer.sample.remote(self.super_batch_size)
                sample_time = time.time() - t_sample_start

                t_prep_start = time.time()
                inputs_batch = self.base_model.prepare_inputs_batch(obs_list)

                device = next(self.model.parameters()).device
                act_token_t = torch.tensor(action_token_np, dtype=torch.long, device=device) # Tokens 是 long 类型
                adv_t = torch.tensor(adv_np, dtype=torch.float32, device=device)
                logits_old_t = torch.tensor(logits_old_np, dtype=torch.float32, device=device)
                v_targ_t = torch.tensor(v_targ_np, dtype=torch.float32, device=device)
                prep_time = time.time() - t_prep_start

                self.next_ready_batch = {
                    'inputs_batch': inputs_batch,
                    'act_token': act_token_t,
                    'advantage': adv_t,
                    'logits_old': logits_old_t,
                    'value_target': v_targ_t,
                    'sample_time': sample_time,
                    'prep_time': prep_time
                }

            except Exception as e:
                print(f"Trainer {self.rank}: 数据采样失败: {e}。将在3秒后重试。")
                await asyncio.sleep(3)

    async def run_training_epoch(self) -> Tuple[float, float, float, float, Dict[str, float], int]:
        # 默认情况下，本次迭代的数据等待时间为 0（只有在需要等待时才会更新）
        data_wait_time = 0.0

        if self.next_ready_batch is None:
            print(f"Trainer {self.rank}: 等待初始超级批次...")
            t_wait_data_start = time.time()
            while self.next_ready_batch is None:
                await asyncio.sleep(0.02) # zzq 1202
            data_wait_time = time.time() - t_wait_data_start
            print(f"Trainer {self.rank}: 初始数据已收到，开始第一个训练周期。数据等待时间: {data_wait_time:.3f}s")

        current_lrs = {}
        value_lr = self._get_current_lr(self.global_step, VALUE_LR, VALUE_WARMUP_STEPS, TRAIN_ITERS)
        policy_lr = self._get_current_lr(self.global_step, POLICY_LR, POLICY_WARMUP_STEPS, TRAIN_ITERS, start_step=POLICY_TRAIN_START_STEP)
        
        for param_group in self.optimizer.param_groups:
            if param_group['name'] == 'value': param_group['lr'] = value_lr; current_lrs['value'] = value_lr
            elif param_group['name'] == 'policy': param_group['lr'] = policy_lr; current_lrs['policy'] = policy_lr

        current_batch = self.next_ready_batch
        self.next_ready_batch = None
        
        inputs_batch = current_batch['inputs_batch']
        act_token_t = current_batch['act_token']
        adv_t = current_batch['advantage']
        logits_old_t = current_batch['logits_old']
        v_targ_t = current_batch['value_target']
        policy_sample_time = current_batch['sample_time']
        policy_prep_time = current_batch['prep_time']

        # 修正std 归一化（消融1）
        # 计算本地统计量
        local_sum = adv_t.sum()
        local_sq_sum = (adv_t * adv_t).sum()
        local_count = torch.tensor([adv_t.numel()], device=adv_t.device, dtype=torch.float32)

        # 使用分布式all_reduce获取全局统计量
        stats_tensor = torch.stack([local_sum, local_sq_sum, local_count.squeeze(0)])
        distributed.all_reduce(stats_tensor, op=distributed.ReduceOp.SUM)

        global_sum, global_sq_sum, global_count = stats_tensor[0], stats_tensor[1], stats_tensor[2]
        global_mean = global_sum / torch.clamp(global_count, min=1.0)
        global_var = torch.clamp(global_sq_sum / torch.clamp(global_count, min=1.0) - global_mean * global_mean, min=1e-12)
        global_std = torch.sqrt(global_var)

        epoch_losses, epoch_p_losses, epoch_v_losses, epoch_e_losses, epoch_kl_losses = [], [], [], [], []
        epoch_ent, epoch_kl_divs = [], []   
        
        num_updates_in_epoch = self.super_batch_size // TRAIN_BATCH_SIZE
        t_policy_train_start = time.time()
        
        for i in range(num_updates_in_epoch):
            start = i * TRAIN_BATCH_SIZE; end = start + TRAIN_BATCH_SIZE
            mini_inputs = {k: v[start:end] for k, v in inputs_batch.items()}
            
            mini_act_token = act_token_t[start:end]
            mini_adv = adv_t[start:end]
            mini_logits_old = logits_old_t[start:end]
            mini_v_targ = v_targ_t[start:end]
            
            # 使用全局统计量进行归一化
            normalized_adv = (mini_adv - global_mean) / (global_std + 1e-8)
            # 前向
            action_logits, value = self.model.forward(mini_inputs)
            value = value.to(torch.float32)

            # 价值损失 (不变)
            value_loss = VF_COEF * torch.mean((value - mini_v_targ) ** 2)
            
            if self.global_step < POLICY_TRAIN_START_STEP:
                loss = value_loss
                policy_loss = torch.tensor(0.0, device=loss.device)
                ent_loss = torch.tensor(0.0, device=loss.device)
                kl_loss = torch.tensor(0.0, device=loss.device) 
                kl_div = 0.0
                ent = torch.tensor(0.0, device=loss.device)
            else:
                # 策略与熵损失 (离散版本)
                dist = torch.distributions.Categorical(logits=action_logits)
                logp = dist.log_prob(mini_act_token) # 对动作维度求和

                with torch.no_grad():
                    dist_old = torch.distributions.Categorical(logits=mini_logits_old)
                    logp_old = dist_old.log_prob(mini_act_token)

                kl_div_tensor = kl.kl_divergence(dist_old, dist)
                kl_div = torch.mean(kl_div_tensor).item() # 作为指标
                kl_loss = KL_COEF * torch.mean(kl_div_tensor) # 作为损失

                ratio = torch.exp(logp - logp_old)
                adv_unsqueezed = normalized_adv.unsqueeze(dim=-1).unsqueeze(dim=-1)
                surr1 = ratio * adv_unsqueezed
                surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * adv_unsqueezed
                policy_loss = -torch.mean(torch.min(surr1, surr2))
                ent = torch.mean(dist.entropy())
                print(f"[Debug]ent: {ent}, ent.dtype: {ent.dtype}")
                ent_loss = -ENT_COEF * ent
                
                loss = policy_loss + value_loss + ent_loss + kl_loss

            self.model.backward(loss)
            self.model.step()
            epoch_losses.append(loss.item())
            epoch_p_losses.append(policy_loss.item())
            epoch_v_losses.append(value_loss.item())
            epoch_e_losses.append(ent_loss.item())
            epoch_kl_losses.append(kl_loss.item())
            epoch_ent.append(ent.item())
            epoch_kl_divs.append(kl_div)
            if self.model.is_gradient_accumulation_boundary():
                self.global_step += 1

        avg_loss = np.mean(epoch_losses)
        avg_p_loss = np.mean(epoch_p_losses)
        avg_v_loss = np.mean(epoch_v_losses)
        avg_e_loss = np.mean(epoch_e_losses)
        avg_kl_loss = np.mean(epoch_kl_losses)
        avg_ent = np.mean(epoch_ent)
        avg_kl_div = np.mean(epoch_kl_divs)

        perf_metrics = {
            "policy_sample_time": policy_sample_time,
            "policy_prep_time": policy_prep_time,
            "policy_train_time": time.time() - t_policy_train_start,
            "data_wait_time": data_wait_time
        }

        return avg_loss, avg_p_loss, avg_v_loss, avg_e_loss, avg_kl_loss, current_lrs, self.global_step, avg_ent, avg_kl_div, perf_metrics

# ================================================================
# 5. 主逻辑
# ================================================================

def log_scalar(writer, swanlab_run, tag, value, step):
    """同时记录到 TensorBoard 和 SwanLab"""
    writer.add_scalar(tag, value, step)
    if swanlab_run is not None:
        try:
            swanlab_run.log({tag: value}, step=step)
        except Exception as e:
            print(f"SwanLab 记录失败 ({tag}): {e}")

def main():
    # CNN 模型不需要预训练 checkpoint
    # if not os.path.exists(PRETRAINED_CHECKPOINT):
    #     print(f"错误: OpenVLA checkpoint 路径 '{PRETRAINED_CHECKPOINT}' 不存在。请更新 PRETRAINED_CHECKPOINT。")
    #     return

    os.environ["RAY_DEDUP_LOGS"] = "0"
    # 允许 Ray 使用磁盘存储（绕过 /dev/shm 大小检查）
    os.environ["RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE"] = "1"
    # 使用自定义 Ray 临时目录（避免 /dev/shm 4GB 限制）
    ray_tmp_dir = '/2025233147/zzq/ray_tmp'
    os.makedirs(ray_tmp_dir, exist_ok=True)
    object_store_size_gb = 64
    object_store_memory_bytes = int(object_store_size_gb * 1024 * 1024 * 1024)
    print(f"正在初始化 Ray，并为对象存储分配 {object_store_size_gb} GB 内存（使用目录: {ray_tmp_dir}）...")
    ray.init(ignore_reinit_error=True, _temp_dir=ray_tmp_dir, object_store_memory=object_store_memory_bytes)

    log_dir = f"runs/MetaWorld/{BENCHMARK}/MLP_DS_PPO_DISCRETE_{int(time.time())}"
    writer = SummaryWriter(log_dir)
    stats_actor = StatsActor.remote(window_size=MOVING_AVG_WINDOW)
    print(f"TensorBoard 日志将保存在: {log_dir}")

    # 初始化 SwanLab
    swanlab_run = None
    if SWANLAB_AVAILABLE:
        try:
            exp_name = f"metaworld_mlp_ds_ppo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            swanlab_run = swanlab.init(
                project="metaworld_rl_training",
                experiment_name=exp_name,
                description=f"MetaWorld MLP DeepSpeed PPO Training - {BENCHMARK}",
                config={
                    "benchmark": BENCHMARK,
                    "num_trainer_gpus": NUM_TRAINER_GPUS,
                    "num_inference_actors": NUM_INFERENCE_ACTORS,
                    "num_rollout_workers": NUM_ROLLOUT_WORKERS,
                    "num_eval_workers": NUM_EVAL_WORKERS,
                    "rollout_local_buf": ROLLOUT_LOCAL_BUF,
                    "inference_batch": INFERENCE_BATCH,
                    "replay_capacity": REPLAY_CAPACITY,
                    "train_batch_size": TRAIN_BATCH_SIZE,
                    "accumulation_steps": ACCUMULATION_STEPS,
                    "train_iters": TRAIN_ITERS,
                    "gamma": GAMMA,
                    "lambda": LAMBDA,
                    "clip_eps": CLIP_EPS,
                    "vf_coef": VF_COEF,
                    "ent_coef": ENT_COEF,
                    "kl_coef": KL_COEF,
                    "reward_scale": REWARD_SCALE,
                    "value_lr": VALUE_LR,
                    "policy_lr": POLICY_LR,
                    "value_warmup_steps": VALUE_WARMUP_STEPS,
                    "policy_warmup_steps": POLICY_WARMUP_STEPS,
                    "policy_train_start_step": POLICY_TRAIN_START_STEP,
                    "action_dim": ACTION_DIM,
                    "use_bf16": USE_BF16,
                },
            )
            print(f"SwanLab 初始化成功: {exp_name}")
        except Exception as e:
            print(f"SwanLab 初始化失败: {e}")


    print("--- 步骤 1: 创建 Actors ---")
    replay_buffers = [ReplayBufferActor.remote(capacity=REPLAY_CAPACITY) for _ in range(NUM_TRAINER_GPUS)]
    trainer_group = [
        TrainerActor.remote(rank=i, world_size=NUM_TRAINER_GPUS, replay_buffer=replay_buffers[i])
        for i in range(NUM_TRAINER_GPUS)
    ]
    inference_pool = [InferenceActor.remote(actor_id=i, stats_actor=stats_actor) for i in range(NUM_INFERENCE_ACTORS)]
    rollout_workers = [
        RolloutWorkerActor.remote(
            inference_pool[i % NUM_INFERENCE_ACTORS],
            replay_buffers[i % NUM_TRAINER_GPUS], i, stats_actor,
        ) for i in range(NUM_ROLLOUT_WORKERS)
    ]
    eval_workers = [
        EvaluationWorkerActor.remote(
            inference_pool[i % NUM_INFERENCE_ACTORS], f"eval_{i}", stats_actor
        ) for i in range(NUM_EVAL_WORKERS)
    ]
    print(f"已创建 {NUM_ROLLOUT_WORKERS} 个 Rollout workers 和 {NUM_EVAL_WORKERS} 个 Evaluation workers。")

    print("\n--- 步骤 2: 建立独立的 DeepSpeed 训练组 ---")
    # zzq 1125 通信组，使用find_free_port
    train_group_port = find_free_port()

    broadcast_group_port = find_free_port()
    while broadcast_group_port == train_group_port:
        broadcast_group_port = find_free_port()
    trainer_master_addr = ray.get(trainer_group[0].get_node_ip.remote())
    train_setup_tasks = [actor.setup_deepspeed_group.remote(trainer_master_addr, train_group_port) for actor in trainer_group]
    ray.get(train_setup_tasks)
    print("DeepSpeed 训练组建立完成。")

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
    # 打印前几十个，或计算哈希对比
    if len(train_sig) != len(infer_sig):
        raise RuntimeError(f"训练器与推理器的广播签名长度不匹配: {len(train_sig)} vs {len(infer_sig)}")
    for i, (a, b) in enumerate(zip(train_sig, infer_sig)):
        if a != b:
            raise RuntimeError(f"First mismatch at idx: {i}, trainer: {a}, inference: {b}")
    forward_test_tasks = [inf.forward_test.remote() for inf in inference_pool]
    ray.get(forward_test_tasks)
    print("推理器前向测试完成 (广播前)。")
    
    broadcast_task = trainer_group[0].broadcast_weights.remote(BROADCAST_GROUP_NAME)
    receive_tasks = [inf.receive_and_update_weights.remote(BROADCAST_GROUP_NAME) for inf in inference_pool]
    ray.get([broadcast_task] + receive_tasks)
    print("初始权重已广播到所有推理器。")

    forward_test_tasks = [inf.forward_test.remote() for inf in inference_pool]
    ray.get(forward_test_tasks)
    print("推理器前向测试完成 (广播后)。")

    print("\n--- 步骤 4: 启动 Rollout Workers 进行数据收集 ---")
    for w in rollout_workers: w.run.remote()
    for w in eval_workers: w.run.remote()

    print("\n--- 步骤 5: 等待远程经验池填充初始数据 ---")
    min_buffer_size_for_start = TRAIN_BATCH_SIZE * ACCUMULATION_STEPS
    assert min_buffer_size_for_start < REPLAY_CAPACITY, "初始填充量必须小于回放池总容量"
    while not all(size >= min_buffer_size_for_start for size in ray.get([rb.size.remote() for rb in replay_buffers])):
        sizes = ray.get([rb.size.remote() for rb in replay_buffers])
        print(f"等待所有经验池填充初始数据 (目标: {min_buffer_size_for_start})... (当前大小: {sizes})")
        time.sleep(5)
    print("远程经验池已准备好，训练器将按需获取数据。")

    print("\n--- 步骤 6: 开始主训练与同步循环 ---")
    start_time = time.time()
    last_log_time = time.time()
    last_log_global_step = 0
    global_step = 0
    while global_step < TRAIN_ITERS:
        t_train_start = time.time()
        train_tasks = [trainer.run_training_epoch.remote() for trainer in trainer_group]
        results = ray.get(train_tasks)
        _, _, _, _, _, _, global_step, _, _, _ = results[0]
        train_time = time.time() - t_train_start

        t_sync_start = time.time()
        broadcast_task = trainer_group[0].broadcast_weights.remote(BROADCAST_GROUP_NAME)
        receive_tasks = [inf.receive_and_update_weights.remote(BROADCAST_GROUP_NAME) for inf in inference_pool]
        ray.get([broadcast_task] + receive_tasks)
        sync_time = time.time() - t_sync_start

        if global_step > 0 and global_step % CKPT_EVERY_STEPS == 0:
            ray.get(trainer_group[0].save_agent.remote(CKPT_DIR, global_step))

        current_time = time.time()
        if current_time - last_log_time > LOG_INTERVAL_SECONDS:
            # 统计本次日志写入耗时
            t_log_start = time.time()

            all_stats = ray.get(stats_actor.get_stats.remote())

            elapsed_log_time = current_time - last_log_time
            steps_since_last_log = global_step - last_log_global_step
            training_speed_steps_per_sec = steps_since_last_log / elapsed_log_time if elapsed_log_time > 0 else 0.0

            timing_stats = all_stats.pop("_timings_", {})
            global_stats = all_stats.pop("_global_rollout_")
            eval_stats = all_stats.pop("_global_eval_")
            avg_return = global_stats["avg_return"]
            avg_ep_len = global_stats["avg_ep_len"]
            total_episodes = global_stats["total_episodes_processed"]
            total_env_steps = global_stats["total_env_steps"]
            avg_step_time = global_stats["avg_step_time"]

            eval_avg_return = eval_stats["avg_return"]
            eval_avg_ep_len = eval_stats["avg_ep_len"]
            eval_total_episodes = eval_stats["total_episodes_processed"]
            eval_env_steps = eval_stats["total_env_steps"]
            eval_avg_step_time = eval_stats["avg_step_time"]


            total_losses, p_losses, v_losses, e_losses, kl_losses, lrs_list, _, ents, avg_kl_divs, perf_metrics_list = zip(*results)
            current_lrs = lrs_list[0]

            elapsed_time = current_time - start_time
            total_buffer_size = sum(ray.get([rb.size.remote() for rb in replay_buffers]))

            print(f"更新步 {global_step}/{TRAIN_ITERS} | 时间: {elapsed_time:.1f}s | "
                  f"全局平均奖励: {avg_return:.2f} | 全局平均幕长: {avg_ep_len:.1f} | Eval奖励: {eval_avg_return:.2f} | "
                  f"value loss: {np.mean(v_losses):.4f} | LR(V/P): {current_lrs['value']:.7f}/{current_lrs['policy']:.7f} | "
                  f"Episodes数量: {total_episodes:,} | Step平均时间: {avg_step_time:.3f}s")

            log_scalar(writer, swanlab_run, 'Train/Learning_Rate/Value', current_lrs['value'], global_step)
            log_scalar(writer, swanlab_run, 'Train/Learning_Rate/Policy', current_lrs['policy'], global_step)
            log_scalar(writer, swanlab_run, 'Loss/Total', np.mean(total_losses), global_step)
            log_scalar(writer, swanlab_run, 'Loss/Policy', np.mean(p_losses), global_step)
            log_scalar(writer, swanlab_run, 'Loss/Value', np.mean(v_losses), global_step)
            log_scalar(writer, swanlab_run, 'Loss/Entropy', np.mean(e_losses), global_step)
            log_scalar(writer, swanlab_run, 'Loss/KL', np.mean(kl_losses), global_step)

            log_scalar(writer, swanlab_run, 'Metrics/Entropy', np.mean(ents), global_step)
            log_scalar(writer, swanlab_run, 'Metrics/KL_Divergence', np.mean(avg_kl_divs), global_step)
            log_scalar(writer, swanlab_run, 'Metrics/Training_Speed_Steps_per_Sec', training_speed_steps_per_sec, global_step)
            for metric_name, metric_value in timing_stats.items():
                log_scalar(writer, swanlab_run, f'Performance/{metric_name}', metric_value, global_step)
            avg_policy_sample_time = np.mean([pm["policy_sample_time"] for pm in perf_metrics_list])
            avg_policy_prep_time = np.mean([pm["policy_prep_time"] for pm in perf_metrics_list])
            avg_policy_train_time = np.mean([pm["policy_train_time"] for pm in perf_metrics_list])
            avg_data_wait_time = np.mean([pm.get("data_wait_time", 0.0) for pm in perf_metrics_list])
            log_scalar(writer, swanlab_run, 'Performance/data_wait_time', avg_data_wait_time, global_step)
            log_scalar(writer, swanlab_run, 'Performance/policy_sample_time', avg_policy_sample_time, global_step)
            log_scalar(writer, swanlab_run, 'Performance/policy_prep_time', avg_policy_prep_time, global_step)
            log_scalar(writer, swanlab_run, 'Performance/policy_train_time', avg_policy_train_time, global_step)
            log_scalar(writer, swanlab_run, 'Performance/train_time', train_time, global_step)
            log_scalar(writer, swanlab_run, 'Performance/sync_time', sync_time, global_step)
            log_scalar(writer, swanlab_run, 'Performance/train_time_total', time.time() - t_train_start, global_step)

            log_scalar(writer, swanlab_run, 'Rollout/_Global/Average_Return', avg_return, global_step)
            log_scalar(writer, swanlab_run, 'Rollout/_Global/Average_Episode_Length', avg_ep_len, global_step)
            log_scalar(writer, swanlab_run, 'Eval/_Global/Average_Return', eval_avg_return, global_step)
            log_scalar(writer, swanlab_run, 'Eval/_Global/Average_Episode_Length', eval_avg_ep_len, global_step)

            log_scalar(writer, swanlab_run, 'System/Replay_Buffer_Size_Total', total_buffer_size, global_step)
            log_scalar(writer, swanlab_run, 'System/Total_Episodes_Processed', total_episodes, global_step)
            log_scalar(writer, swanlab_run, 'System/Total_Env_Steps', total_env_steps, global_step)
            log_scalar(writer, swanlab_run, 'System/Avg_Step_Time', avg_step_time, global_step)
            log_scalar(writer, swanlab_run, 'System/Eval_Total_Episodes_Processed', eval_total_episodes, global_step)
            log_scalar(writer, swanlab_run, 'System/Eval_Total_Env_Steps', eval_env_steps, global_step)
            log_scalar(writer, swanlab_run, 'System/Eval_Avg_Step_Time', eval_avg_step_time, global_step)
            log_scalar(writer, swanlab_run, 'System/Active_Rollout_Actors', global_stats.get("active_actor_count", 0), global_step)
            log_scalar(writer, swanlab_run, 'System/Total_Samples_Produced', global_stats.get("total_samples_produced", 0), global_step)

            for env_name, env_stats in all_stats.items():
                if env_name.startswith("eval_"):
                    tag_prefix = f"Eval/{env_name.replace('eval_', '')}"
                    log_scalar(writer, swanlab_run, f'{tag_prefix}/Average_Return', env_stats['avg_return'], global_step)
                    log_scalar(writer, swanlab_run, f'{tag_prefix}/Average_Episode_Length', env_stats['avg_ep_len'], global_step)
                    log_scalar(writer, swanlab_run, f'{tag_prefix}/Success_Rate', env_stats['avg_success_rate'], global_step)
                    log_scalar(writer, swanlab_run, f'{tag_prefix}/Total_Episodes', env_stats['total_episodes'], global_step)
                else:
                    tag_prefix = f"Rollout/{env_name}"
                    log_scalar(writer, swanlab_run, f'{tag_prefix}/Average_Return', env_stats['avg_return'], global_step)
                    log_scalar(writer, swanlab_run, f'{tag_prefix}/Average_Episode_Length', env_stats['avg_ep_len'], global_step)
                    log_scalar(writer, swanlab_run, f'{tag_prefix}/Success_Rate', env_stats['avg_success_rate'], global_step)
                    log_scalar(writer, swanlab_run, f'{tag_prefix}/Total_Episodes', env_stats['total_episodes'], global_step)

            # 记录本次日志写入耗时（完整覆盖 stats 计算 + 所有 writer 写入）
            log_time = time.time() - t_log_start
            log_scalar(writer, swanlab_run, 'Performance/log_time', log_time, global_step)

            last_log_time = current_time
            last_log_global_step = global_step

    print(f"\n成功完成 {TRAIN_ITERS} 次训练与同步循环！")
    writer.close()
    if swanlab_run is not None:
        try:
            swanlab_run.finish()
            print("SwanLab 已关闭")
        except Exception as e:
            print(f"SwanLab 关闭失败: {e}")
    ray.shutdown()


if __name__ == "__main__":
    main()