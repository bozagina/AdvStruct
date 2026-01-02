# import os
# from typing import Dict, Tuple, List

import gymnasium as gym
import numpy as np
# from gymnasium import spaces
# import random
# from prismatic.vla.constants import ACTION_DIM as ACT_DIM


# # 为了在无头服务器上渲染
# os.environ.setdefault("MUJOCO_GL", "osmesa")
# os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
# class MetaWorldEnvWrapper(gym.Env):
#     """
#     将单个 Meta-World 任务封装为 Gymnasium 环境。
    
#     注意：Meta-World 原生是低维状态向量（39维）+ 4维连续动作，不是图像输入。
    
#     - obs: (39,) float32 状态向量
#     - action: (4,) float32 连续动作
#     - reset(seed) -> obs, info
#     - step(action) -> obs, reward, terminated, truncated, info
#     """

#     def __init__(
#         self,
#         benchmark_name: str,
#         task_id: int,
#         image_size: int = 224,  # 保留参数以兼容，但不使用
#         model_family: str = "openvla",
#         render_mode: str = "rgb_array",
#         num_steps_wait: int = 0,
#     ):
#         super().__init__()

#         self.benchmark_name = benchmark_name
#         self.task_id = task_id
#         self.model_family = model_family
#         self.render_mode = render_mode
#         self.num_steps_wait = num_steps_wait
    
#         # 导入 metaworld 以注册 Gymnasium 命名空间（Meta-World/MT1）
#         import metaworld  # noqa: F401

#         # 创建底层 Meta-World 环境（MT1 单任务）
#         # Meta-World 原生就是低维状态，不需要图像
#         self.env = gym.make(
#             "Meta-World/MT1",
#             env_name="reach-v3",
#             render_mode="rgb_array",  # 保留 render_mode 以备需要可视化
#             camera_name="corner",
#         )

#         # 用一次 reset 推断低维状态维度
#         initial = self.env.reset()
#         if isinstance(initial, tuple) and len(initial) == 2:
#             obs_raw, _ = initial
#         else:
#             obs_raw, _ = initial, {}
#         state = np.asarray(obs_raw, dtype=np.float32).reshape(-1)
#         self._state_dim = state.shape[0]

#         # 定义 observation_space / action_space
#         # Meta-World 观测就是低维状态向量
#         self.observation_space = spaces.Box(
#             low=-np.inf,
#             high=np.inf,
#             shape=(self._state_dim,),
#             dtype=np.float32,
#         )
#         self.action_space = self.env.action_space  # (4,) 连续动作

#         # episode 相关
#         self.max_episode_steps = 200
#         self.step_count = 0

#     def _prepare_obs(self, obs_raw: np.ndarray) -> np.ndarray:
#         """将底层 env 的观测转换为策略使用的格式。"""
#         # Meta-World 原生观测就是低维状态向量，直接返回
#         return np.asarray(obs_raw, dtype=np.float32).reshape(-1)

#     def reset(self, seed: int | None = None, options: Dict | None = None) -> Tuple[np.ndarray, Dict]:
#         """重置环境到一个新的 episode。"""
#         super().reset(seed=seed)
#         kwargs = {}
#         if seed is not None:
#             kwargs["seed"] = seed
#         if options is not None:
#             kwargs["options"] = options

#         initial = self.env.reset(**kwargs)
#         if isinstance(initial, tuple) and len(initial) == 2:
#             obs_raw, _ = initial
#         else:
#             obs_raw, _ = initial, {}

#         self.step_count = 0
#         observation = self._prepare_obs(obs_raw)
#         info = {"task_description": self.task_description, "is_success": False}
#         return observation, info

#     def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
#         """在环境中执行一个动作。"""
#         result = self.env.step(action)
#         if len(result) == 5:
#             obs_raw, reward, terminated, truncated, info = result
#         else:
#             # 兼容 4 元组返回
#             obs_raw, reward, terminated, info = result
#             truncated = False

#         self.step_count += 1
#         if self.step_count >= self.max_episode_steps:
#             truncated = True

#         observation = self._prepare_obs(obs_raw)

#         # Meta-World 中通常在 info["success"] 中给出是否成功
#         success = bool(info.get("success", False))
#         info = dict(info)  # 拷贝一份，避免修改底层 env 的字典
#         info["is_success"] = success
#         info["task_description"] = self.task_description

#         return observation, float(reward), bool(terminated), bool(truncated), info

#     def render(self) -> np.ndarray:
#         """返回当前环境的 RGB 图像（用于可视化/调试）。"""
#         if self.render_mode == "rgb_array":
#             return self.env.render()
#         raise ValueError(f"不支持的渲染模式: {self.render_mode}")

#     def close(self):
#         self.env.close()

#     def get_name(self) -> str:
#         """返回当前任务的名称。"""
#         return f"{self.env_name} (ID: {self.task_id})"


class MetaWorldWrapper(gym.Env):
    def __init__(self, env_name):
        super().__init__()
        # self.env = gym.make(
        #     "Meta-World/MT1",
        #     env_name="reach-v3",
        #     render_mode="rgb_array",  # 保留 render_mode 以备需要可视化
        #     camera_name="corner",
        # )
        import metaworld
        self.env = gym.make(
            "Meta-World/MT1",
            env_name=env_name,
            render_mode="rgb_array",  # 保留 render_mode 以备需要可视化
            camera_name="corner",
        )
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space
        # self.observation_space = gym.spaces.Box(low=0, high=255, shape=shape+(3,), dtype=np.uint8)
        
        self.env_name = env_name

    def reset(self, **kwargs):
        obs, info = self.env.reset()
        # image = self.env.render()
        # info["life_loss"] = False
        # info["intruction"] = METAWORLD_INSTRUCTIONS[self.env_name]
        return obs, info

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        # image = self.env.render()
        # info["life_loss"] = False
        # info["intruction"] = METAWORLD_INSTRUCTIONS[self.env_name]
        # if self.sparse:
        #     reward = info['success']
        return obs, reward, done, truncated, info

class MetaWorldWrapperDiscrete(gym.Env):
    """
    将离散动作 token 映射为 Meta-World 连续动作，并在 success 时主动终止。
    修复 reward hacking：让“拖时间更亏、成功更划算”。
    """
    def __init__(
        self,
        env_name,
        seed,
        bins=256,
        success_terminates=True,
        max_steps=500,
        # ===== anti-hacking knobs =====
        time_cost=0.01,              # 每步时间成本（推荐启用）
        success_bonus=10.0,          # 成功额外奖励（与 time_cost 配套）
        use_remaining_step_bonus=True,  # 是否改用“剩余步数补偿”方案，默认使用
        remaining_step_coeff=0.02,   # 每剩余一步补偿系数，最大约 coeff*500
    ):
        super().__init__()
        import metaworld
        self.env = gym.make(
            "Meta-World/MT1",
            env_name=env_name,
            render_mode="rgb_array",
            camera_name="corner",
        )
        self.action_space = gym.spaces.MultiDiscrete([bins] * self.env.action_space.shape[0])
        self.observation_space = self.env.observation_space
        self.env_name = env_name
        self.bins = bins
        self.action_space_low = self.env.action_space.low
        self.action_space_high = self.env.action_space.high
        self.seed = seed
        self.success_terminates = success_terminates

        self.max_steps = int(max_steps)
        self.time_cost = float(time_cost)
        self.success_bonus = float(success_bonus)
        self.use_remaining_step_bonus = bool(use_remaining_step_bonus)
        self.remaining_step_coeff = float(remaining_step_coeff)

        self._t = 0  # step counter inside an episode

    def reset(self, seed=None):
        if seed is None:
            seed = self.seed
        obs, info = self.env.reset(seed=seed)
        info = dict(info)
        info["success"] = bool(info.get("success", False))
        self._t = 0
        return obs, info

    def action_to_continuous(self, actions: np.ndarray) -> np.ndarray:
        actions = np.asarray(actions, dtype=np.float32)
        return self.action_space_low + (self.action_space_high - self.action_space_low) * actions / (self.bins - 1)

    def step(self, actions):
        self._t += 1

        continuous_actions = self.action_to_continuous(actions)
        obs, reward, done, truncated, info = self.env.step(continuous_actions)

        success = bool(info.get("success", False))

        # ===== anti-hacking reward shaping =====
        # 1) 时间成本：拖得越久越亏
        reward = float(reward) - self.time_cost

        # 2) 成功补偿：保证成功比“苟满500步”更划算
        if success:
            if self.use_remaining_step_bonus:
                # 方案B：越早成功越赚
                remaining = max(self.max_steps - self._t, 0)
                reward += self.remaining_step_coeff * float(remaining)
            else:
                # 方案A：固定成功奖励
                reward += self.success_bonus

            if self.success_terminates:
                done = True

        info = dict(info)
        info["success"] = success
        info["t"] = self._t  # 可选：用于日志/诊断
        return obs, reward, done, truncated, info
if __name__ == "__main__":
    wrapper = MetaWorldWrapperDiscrete(env_name="reach-v3")
    obs, info = wrapper.reset()
    print(obs)
    print(info)
    while True:
        action = wrapper.action_space.sample()
        # action = random.randint(0, wrapper.bins - 1, size=wrapper.env.action_space.shape[0])
        # action = np.random.randint(0, wrapper.bins, size=wrapper.env.action_space.shape[0])
        print(f"action: {action}")
        obs, reward, done, truncated, info = wrapper.step(action)
        print(f"obs.shape: {obs.shape}, obs.min: {obs.min()}, obs.max: {obs.max()}")
        print(f"reward: {reward}")
        print(f"done: {done}")
        print(f"truncated: {truncated}")
        print(f"info: {info}")
        if truncated or done:
            break

