# 在 ds_meta.py 与 ds_metaworld_ppo_mlp.py 中集成 V-trace 的修改说明

## 0. 文档目的

当前两份脚本（`ds_meta.py` 和 `ds_metaworld_ppo_mlp.py`）实现的是PPO + GAE 风格的训练流程：

- 优势函数（advantage）和 value target 在 Rollout 端（Worker） 用 GAE 直接算好；
- Trainer 端 仅使用：
    - 旧策略行为信息（`behaviour_logits` 或 `behaviour_mu`）
    - 已经算好的 `advantage` / `value_target`
- 来做 PPO 的 clipped policy loss + value loss + entropy loss。

在异步 / policy lag 较大的设置下，这样是近 on-policy 的，没做真正的 off-policy 修正。

本说明文档的目标是：

在不推翻 PPO 训练框架的前提下，将 V-trace 算子 集成进当前两份脚本，使得：

- 优势 & value target 不再在 rollout 端用 GAE 计算，而是在 Trainer 端用 V-trace 从行为策略 μ 和当前策略 π 的 logprob 计算；
- PPO 仍然保持 clipped surrogate + entropy 的形式，只是把内部的 advantage / value target 换成 V-trace 版本。

## 1. 总体算法背景

### 1.1 当前实现：PPO + GAE 的数据流

两份脚本的套路高度类似：

**Rollout / Inference 端：**

1.  用当前 **行为策略网络** 计算动作分布（离散 logits 或高斯 μ、σ）和 value。
2.  从分布中采样动作，环境 step 得到 reward / done。
3.  用 GAE(λ) 在 rollout 端直接计算：
    - `advantage_t`
    - `value_target_t`（lambda return）
4.  将：
    - `obs_t`
    - `action_t` / `action_token_t`
    - `advantage_t`
    - `behaviour_logits` 或 `behaviour_mu`
    - `value_target_t`
5.  打包成 `Experience`，塞入 `ReplayBufferActor`。

**ReplayBufferActor：**

- 内部是一个 flat transition buffer（`deque[Experience]`）；
- `sample(batch_size)` 直接随机采样一批 step，打散了时间结构。

**TrainerActor：**

1.  从 ReplayBuffer 取出：
    - 观测 `obs`
    - 动作 `action` / `action_token`
    - `advantage`
    - 旧策略参数（`behaviour_logits` 或 `behaviour_mu`）
    - `value_target`
2.  用当前模型计算：
    - 新策略的 logprob `logp`
    - 新 value `V(s)`
3.  使用 PPO 目标：
    - **policy loss**：clipped surrogate (`ratio = exp(logp - logp_old)`)
    - **value loss**：`(V - value_target)^2`
    - **entropy loss**：`- H(πθ)`

### 1.2 目标：在 PPO 中引入 V-trace

V-trace 的核心是：在存在 policy lag / off-policy 采样的情况下，用 **截断的重要性权重 ρ** 构造更稳定的：

- **value target**：`vs_t`
- **policy gradient advantage**：`pg_adv_t`

我们要做的是：

- 把 GAE-based advantage / return 替换成 V-trace 生成的 `pg_adv` / `vs`；
- 把 “advantage/target 的计算地点” 从 Rollout 端挪到 Trainer 端；
- 保留 PPO 的 clip ratio 机制和 entropy 正则。

## 2. ds_metaworld_ppo_mlp.py 代码结构拆解

这是你目前主要在用的 MLP + 离散动作版本。

### 2.1 Experience 与 ReplayBufferActor

```python
@dataclass
class Experience:
    obs: np.ndarray            # 状态向量 (state_dim,)
    action_token: np.ndarray   # 离散动作 token (shape: [ACTION_DIM,])
    advantage: float           # GAE 计算好的 advantage
    behaviour_logits: np.ndarray  # 行为策略 logits (shape: [ACTION_DIM, N_ACTION_BINS])
    value_target: float        # GAE + V 计算的 return

class ReplayBufferActor:
    def __init__(self, capacity=REPLAY_CAPACITY):
        self.buffer = deque(maxlen=capacity)

    def add_batch(self, batch: List[Experience]):
        self.buffer.extend(batch)

    def size(self):
        return len(self.buffer)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        obs_list = np.stack([b.obs for b in batch])           # (B, state_dim)
        action_token = np.stack([b.action_token for b in batch])
        adv = np.asarray([b.advantage for b in batch], np.float32)
        logits_old = np.stack([b.behaviour_logits for b in batch])
        v_targ = np.asarray([b.value_target for b in batch], np.float32)
        return obs_list, action_token, adv, logits_old, v_targ
```

**特点：**

- buffer 是按单步样本存储（扁平），没有 trajectory / sequence 的概念；
- Trainer 取到的是打散的 step：`adv` 与 `v_targ` 已经是 rollout 端算好的。

### 2.2 RolloutWorkerActor

核心逻辑（简化版）：

```python
@ray.remote
class RolloutWorkerActor(BaseWorkerActor):
    def __init__(self, ..., infer, replay, ...):
        ...
        self.local_buffer = []

    def run(self):
        ...
        while True:
            action_env, action_token, logits, value = \
                ray.get(self.infer.request.remote(obs, deterministic=False))

            nxt, r, term, trunc, info = self.env.step(action_token)
            chunk_reward = r * REWARD_SCALE
            done = term or trunc

            self.local_buffer.append((obs, action_token, chunk_reward, logits, value))
            obs = nxt

            if done:
                self._process_traj(self.local_buffer, bootstrap_val=0.0)
                self.local_buffer.clear()
                obs, info = self._reset_and_select_env(...)
            elif len(self.local_buffer) == ROLLOUT_LOCAL_BUF + 1:
                _, _, _, _, bootstrap_val = self.local_buffer[-1]
                self._process_traj(self.local_buffer[:-1], bootstrap_val)
                self.local_buffer = [self.local_buffer[-1]]
```

`_process_traj` 当前是一个 GAE(λ) 计算器：

```python
def _process_traj(self, traj_segment, bootstrap_val):
    rets, advs = [], []
    gae = 0.0
    for i in reversed(range(len(traj_segment))):
        _, _, r, _, v = traj_segment[i]
        nv = bootstrap_val if i == len(traj_segment) - 1 else traj_segment[i+1]
        delta = r + GAMMA * nv - v
        gae = delta + GAMMA * LAMBDA * gae
        advs.append(gae)
        rets.append(gae + v)
    advs.reverse(); rets.reverse()

    batch: List[Experience] = []
    for i, (s, a_token, _, logits, _) in enumerate(traj_segment):
        batch.append(
            Experience(
                obs=s,
                action_token=a_token.astype(np.int64),
                advantage=float(advs[i]),
                behaviour_logits=logits.astype(np.float32),
                value_target=float(rets[i]),
            )
        )
    self.replay.add_batch.remote(batch)
```

> 也就是说：`advantage` / `value_target` 完全在 `RolloutWorker` 侧完成。

### 2.3 InferenceActor

你之前贴过核心逻辑（`MLPActorCriticDiscrete` 输出 `action_logits`, `value`，后处理得到 `action_tokens` 和 `discrete_actions`，把离散动作 token 转为连续动作给环境）。

关键输出目前是：

- `actions_env[i]`,        # 连续动作
- `action_tokens[i]`,      # 离散 token
- `logits[i]`,             # 行为 logits
- `values[i]`              # 行为 value

**缺失一项 V-trace 很需要的：行为策略 log-prob `logp_mu`。**

### 2.4 TrainerActor

关键部分：

`_data_fetching_loop` 从 replay 拉数据：

```python
obs_np, action_token_np, adv_np, logits_old_np, v_targ_np = \
    await self.replay_buffer.sample.remote(self.super_batch_size)
...
self.next_ready_batch = {
    'obs': obs_t,
    'act_token': act_token_t,
    'advantage': adv_t,
    'logits_old': logits_old_t,
    'value_target': v_targ_t,
    ...
}
```

`run_training_epoch`：

- 用 `advantage` 做全局归一化；
- 对每个 mini-batch 前向：

```python
action_logits, value = self.model(mini_obs)
dist = torch.distributions.Categorical(logits=action_logits)
logp = dist.log_prob(mini_act_token)

with torch.no_grad():
    dist_old = torch.distributions.Categorical(logits=mini_logits_old)
    logp_old = dist_old.log_prob(mini_act_token)

ratio = torch.exp(logp - logp_old)
...
policy_loss = -torch.mean(torch.min(surr1, surr2))
value_loss = VF_COEF * torch.mean((value - mini_v_targ) ** 2)
ent = torch.mean(dist.entropy())
ent_loss = -ENT_COEF * ent
loss = policy_loss + value_loss + ent_loss + kl_loss
```

整体就是 PPO+GAE，advantage 和 target 来自 `ReplayBuffer`，Trainer 只负责做 PPO surrogate 优化。

## 3. ds_meta.py 代码结构拆解（像素输入 + 高斯策略版本）

`ds_meta.py` 的结构与上面类似，只是：

- 环境是像素观测（`obs`: `(64, 64, 3)`）；
- `ActorCritic` 输出的是 **连续高斯策略**（`μ`, `logσ`） + `value`；
- `Experience` 和 `ReplayBufferActor` 定义稍有不同。

### 3.1 Experience 与 ReplayBufferActor

```python
class Experience:
    """用于在ReplayBuffer中存储一条经验的数据结构。"""
    obs: np.ndarray          # 观测 (64, 64, 3), uint8
    action: np.ndarray       # 动作
    advantage: float         # 优势值 (GAE)
    behaviour_mu: np.ndarray # 产生动作的策略均值
    value_target: float      # return

class ReplayBufferActor:
    def __init__(self, capacity=REPLAY_CAPACITY):
        self.buffer = deque(maxlen=capacity)
    def add_batch(self, batch):
        self.buffer.extend(batch)
    def size(self):
        return len(self.buffer)
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        obs = np.stack([b.obs for b in batch]) 
        act = np.stack([b.action for b in batch])
        adv = np.asarray([b.advantage for b in batch], np.float32)
        mu_old = np.stack([b.behaviour_mu for b in batch])
        v_targ = np.asarray([b.value_target for b in batch], np.float32)
        return obs, act, adv, mu_old, v_targ```

`TrainerActor` 侧逻辑类似：读 `adv` / `v_targ` / `behaviour_mu`，然后做 PPO 高斯策略的 ratio + clip。

## 4. V-trace 集成的整体设计

### 4.1 核心思路

1.  不再在 `RolloutWorker` 端计算 advantage / value target（GAE）；
2.  在 `ReplayBuffer` 中不再只存 flat transitions，而是存 **“trajectory 段 / sequence”**：
    - 至少包含：`obs_t`, `action_t`, `reward_t`, `discount_t`, `behaviour_logp_t`；
    - 外加段末的 bootstrap 信息：`bootstrap_obs` 或 `done`。
3.  在 **Trainer** 端：
    - 用当前策略网络重算：
        - `logp_pi_t = log πθ(a_t | s_t)`
        - `V_t = Vθ(s_t)`
        - `bootstrap_value = Vθ(s_T)`
    - 用 V-trace 算出：
        - `vs_t`：value target（给 critic）
        - `pg_adv_t`：policy gradient advantage（给 actor）
4.  在 PPO 的 surrogate 里：
    - `adv` 换成 `pg_adv_t`（归一化后）
    - `value_target` 换成 `vs_t`
    - `ratio = exp(logp_pi - logp_mu)`（与 V-trace 中 ρ 共用）
5.  仍保留：
    - PPO clip 目标；
    - entropy 正则；
    - （可选）KL penalty（若你仍存了旧 logits / 分布）。

### 4.2 重要设计选择

-   **行为信息存什么？**
    -   **离散版**：直接存 **行为策略对选中动作的 log-prob `logp_mu`**（标量），不再存整张 `logits`。
    -   **连续高斯版**：可以在采样时算好行为 logprob 并存为标量；或者存 `(mu, log_std)` 并在训练时用固定 std 重新算 logprob（但严格来说不如直接存 `logp_mu` 简洁）。
-   **ReplayBuffer 改造程度：**
    -   最理想：引入 `add_trajectory(...)` + `sample_sequences(B,T)`，明确地返回 `[B,T,...]`；
    -   如果暂时不想彻底改造，可以先在简单脚本上改，确认 V-trace 正常，再迁移回大工程。

## 5. 针对 ds_metaworld_ppo_mlp.py 的具体修改步骤

下面按模块列出 **「要做的事 + 建议代码形态」**。

### 5.1 修改 InferenceActor：计算并返回行为 log-prob（`logp_mu`）

**现状：**

返回 `(actions_env, action_tokens, logits, values)`，没有 `logp_mu`。

**目标：**

在 GPU 上，根据 `action_logits` 和 `action_tokens` 计算：

每个样本的联合 logprob：
$$
\log \mu(a|s) = \sum_{d=1}^{D} \log \mu(a^{(d)}|s)
$$
把 `logp_mu` 一并返回（以及可选 entropy）。

**修改示意：**

```python
with torch.inference_mode():
    action_logits, value = self.model(inputs_batch)
    dist, action_tokens, discrete_actions = self.model.post_process(
        action_logits, deterministic=deterministic_flags
    )

    # 计算行为策略联合 log-prob: [B] 标量
    logp_mu = dist.log_prob(action_tokens)     # 若 shape 为 [B, ACTION_DIM]
    if logp_mu.dim() == 2:
        logp_mu = logp_mu.sum(dim=-1)          # -> [B]

    # 可选：行为策略熵（用于统计）
    entropy = dist.entropy()
    if entropy.dim() == 2:
        entropy = entropy.sum(dim=-1)          # -> [B]

    actions_env = ...  # 原有映射逻辑
    action_tokens_np = action_tokens.cpu().numpy()
    logits_np = action_logits.cpu().numpy()
    values_np = value.cpu().numpy()
    logp_mu_np = logp_mu.cpu().numpy()
    entropy_np = entropy.cpu().numpy()
...

for i in range(len(promises_to_process)):
    promises_to_process[i].set_result((
        actions_env[i],        # 连续动作
        action_tokens_np[i],   # 离散 token
        logits_np[i],          # （后续可移除）
        values_np[i],
        logp_mu_np[i],         # 新增：行为 log-prob
        entropy_np[i],         # 可选
    ))
```

后续会用 `logp_mu` 填充 `Experience`，不再依赖 rollout 端自身算 GAE。

### 5.2 修改 Experience 与 ReplayBufferActor：改为存原始 transition/轨迹

**现状：**

```python
@dataclass
class Experience:
    obs: np.ndarray
    action_token: np.ndarray
    advantage: float
    behaviour_logits: np.ndarray
    value_target: float
```

ReplayBuffer 是扁平采样的。

**目标：**

-   将 `Experience` 改为存 **原始 transition 信息 + 行为 logp**；
-   `ReplayBuffer` 提供 sequence 级别的采样接口，例如 `sample_sequences(num_traj)`。

**建议新字段：**

```python
@dataclass
class Experience:
    obs: np.ndarray             # s_t
    action_token: np.ndarray    # a_t (shape: [ACTION_DIM])
    reward: float               # r_t (已经 * REWARD_SCALE)
    discount: float             # gamma * (1 - done_t)
    behaviour_logp: float       # log μ(a_t | s_t)
    # （可选：也可以加 episode_id / t / next_obs，方便更复杂逻辑）
```

**ReplayBuffer 新接口示意：**

```python
class ReplayBufferActor:
    def __init__(self, capacity=REPLAY_CAPACITY):
        # 存的是 trajectory 列表，每个元素为 (traj: List[Experience], done: bool)
        self.buffer = deque(maxlen=capacity)

    def add_trajectory(self, traj: List[Experience], done: bool):
        self.buffer.append((traj, done))

    def size(self):
        # 如果你仍然希望按 “step 数量” 衡量大小，可以：
        return sum(len(traj) for traj, _ in self.buffer)

    def sample_sequences(self, num_traj: int):
        traj_batch = random.sample(self.buffer, num_traj)

        # 假设每条 traj 长度一致（因为你用 ROLLOUT_LOCAL_BUF 控制），否则需要 pad + mask
        obs_list = [np.stack([e.obs for e in traj]) for traj, _ in traj_batch]              # [B, T, state_dim]
        act_list = [np.stack([e.action_token for e in traj]) for traj, _ in traj_batch]     # [B, T, ACTION_DIM]
        rew_list = [np.array([e.reward for e in traj], np.float32) for traj, _ in traj_batch]
        disc_list = [np.array([e.discount for e in traj], np.float32) for traj, _ in traj_batch]
        logp_mu_list = [np.array([e.behaviour_logp for e in traj], np.float32) for traj, _ in traj_batch]

        obs = np.stack(obs_list)          # [B, T, state_dim]
        actions = np.stack(act_list)      # [B, T, ACTION_DIM]
        rewards = np.stack(rew_list)      # [B, T]
        discounts = np.stack(disc_list)   # [B, T]
        logp_mu = np.stack(logp_mu_list)  # [B, T]
        dones = np.array([done for _, done in traj_batch], np.float32)   # [B]

        return obs, actions, rewards, discounts, logp_mu, dones```

> 如果你希望兼容老接口，可以暂时保留 `add_batch` / `sample`，但是 V-trace 一定要用新的 `add_trajectory` / `sample_sequences`。

### 5.3 修改 RolloutWorkerActor：不再算 GAE，只打包 trajectory

**现状：**

- `local_buffer` 里存 `(obs, action_token, reward, logits, value)`；
- `_process_traj` 里计算 GAE 和 return -> `Experience(advantage, value_target)`。

**目标：**

- `local_buffer` 改为存 `(obs, action_token, reward, logp_mu, discount)`；
- `_process_traj` 只负责把一段 trajectory 转为 `List[Experience]`，调用 `replay.add_trajectory`。

**示意修改：**

`run()` 中收集数据：

```python
# inference 返回中加入 logp_mu
action_env, action_token, logits, value, logp_mu, entropy = \
    ray.get(self.infer.request.remote(obs, deterministic=False))

nxt, r, term, trunc, info = self.env.step(action_token)
chunk_reward = r * REWARD_SCALE
done = term or trunc
discount = GAMMA * (0.0 if done else 1.0)

self.local_buffer.append((obs, action_token, chunk_reward, logp_mu, discount))
obs = nxt
```

`_process_traj` 改为：

```python
def _process_traj(self, traj_segment, done: bool):
    batch: List[Experience] = []
    for (s, a_token, r, logp_mu, discount) in traj_segment:
        batch.append(
            Experience(
                obs=s,
                action_token=a_token.astype(np.int64),
                reward=float(r),
                discount=float(discount),
                behaviour_logp=float(logp_mu),
            )
        )
    self.replay.add_trajectory.remote(batch, done)
```

`run()` 中调用 `_process_traj` 时，传入 `done`：

```python
if done:
    self._process_traj(self.local_buffer, done=True)
    self.local_buffer.clear()
    obs, info = self._reset_and_select_env(...)
    ...
elif len(self.local_buffer) == ROLLOUT_LOCAL_BUF + 1:
    # 这里 segment 是 truncated，但不终止 episode
    self._process_traj(self.local_buffer[:-1], done=False)
    self.local_buffer = [self.local_buffer[-1]]
```

> 这里的分段逻辑与 V-trace 完全兼容：每个 segment 内部是固定长度 T，末尾还有一帧 bootstrap obs（保留在下一段的第一帧）。

### 5.4 修改 TrainerActor._data_fetching_loop：按序列取数据

**现状：**

```python
obs_np, action_token_np, adv_np, logits_old_np, v_targ_np = \
    await self.replay_buffer.sample.remote(self.super_batch_size)
...
self.next_ready_batch = {
    'obs': obs_t,
    'act_token': act_token_t,
    'advantage': adv_t,
    'logits_old': logits_old_t,
    'value_target': v_targ_t,
    ...
}
```

**目标：**

-   使用新的 `sample_sequences(num_traj)` 接口；
-   保存序列张量 `obs_seq`, `action_seq`, `reward_seq`, `discount_seq`, `logp_mu_seq`。

**示意修改：**

```python
async def _data_fetching_loop(self):
    ...
    while True:
        ...
        # 改为：按 trajectory 数量采样，比如 super_batch_size 表示总 step 数
        # 假设每段长度 T_fixed，则 num_traj = super_batch_size // T_fixed
        num_traj = self.super_batch_size // ROLLOUT_LOCAL_BUF

        obs_np, action_np, rew_np, disc_np, logp_mu_np, done_np = \
            await self.replay_buffer.sample_sequences.remote(num_traj)
        sample_time = time.time() - t_sample_start

        device = next(self.model.parameters()).device
        obs_t = torch.tensor(obs_np, dtype=torch.float32, device=device)          # [B,T, state_dim]
        act_token_t = torch.tensor(action_np, dtype=torch.long, device=device)    # [B,T, ACTION_DIM]
        rew_t = torch.tensor(rew_np, dtype=torch.float32, device=device)          # [B,T]
        disc_t = torch.tensor(disc_np, dtype=torch.float32, device=device)        # [B,T]
        logp_mu_t = torch.tensor(logp_mu_np, dtype=torch.float32, device=device)  # [B,T]

        self.next_ready_batch = {
            'obs_seq': obs_t,
            'act_seq': act_token_t,
            'rew_seq': rew_t,
            'disc_seq': disc_t,
            'logp_mu_seq': logp_mu_t,
            'sample_time': sample_time,
            'prep_time': prep_time,
        }
```

> 具体的 `num_traj` 和 `ROLLOUT_LOCAL_BUF` 怎么对齐，可以根据你当前 segment 长度设置精细调整，整体思路是：Trainer 拿到序列形状 `[B,T,...]` 的 batch。

### 5.5 修改 TrainerActor.run_training_epoch：使用 V-trace 产出 vs & pg_adv + PPO clip

**步骤概览：**

1.  从 `current_batch` 中拿到 `[B,T,...]` 的序列；
2.  转成 time-major `[T,B,...]`；
3.  用当前模型计算：
    -   `action_logits[t,b]`
    -   `values[t,b]`
    -   `bootstrap_value[b]`
    -   `logp_pi[t,b]`（注意多维离散动作的联合 logprob）；
4.  计算 `log_rhos = logp_pi - logp_mu`；
5.  调用 `vtrace_from_log_rhos` 得到：
    -   `vs[t,b]`（value target）
    -   `pg_adv[t,b]`（advantage）；
6.  对 `pg_adv` 做全局归一化；
7.  用 PPO 的 `ratio = exp(log_rhos)` 和 clip 做 policy loss；
8.  Value loss 用 `(value - vs)^2`，entropy loss 用 `-H(π)`。

**V-trace helper 函数（放在 TrainerActor 内部）：**

```python
@torch.no_grad()
def vtrace_from_log_rhos(log_rhos, discounts, rewards, values, bootstrap_value,
                         clip_rho=1.0, clip_c=1.0, clip_pg_rho=1.0):
    """
    log_rhos: [T,B]
    discounts: [T,B]
    rewards: [T,B]
    values: [T,B]
    bootstrap_value: [B]
    """
    rhos = torch.exp(log_rhos)
    clipped_rhos = torch.clamp(rhos, max=clip_rho)
    cs = torch.clamp(rhos, max=clip_c)

    values_tp1 = torch.cat([values[1:], bootstrap_value.unsqueeze(0)], dim=0)  # [T,B]
    deltas = clipped_rhos * (rewards + discounts * values_tp1 - values)       # [T,B]

    acc = torch.zeros_like(bootstrap_value)  # [B]
    vs_minus_v = []
    for t in reversed(range(values.shape)):
        acc = deltas[t] + discounts[t] * cs[t] * acc
        vs_minus_v.append(acc)
    vs_minus_v = torch.stack(list(reversed(vs_minus_v)), dim=0)   # [T,B]
    vs = vs_minus_v + values

    vs_tp1 = torch.cat([vs[1:], bootstrap_value.unsqueeze(0)], dim=0)
    pg_rhos = torch.clamp(rhos, max=clip_pg_rho)
    pg_adv = pg_rhos * (rewards + discounts * vs_tp1 - values)

    return vs, pg_adv
```

**在 `run_training_epoch` 内使用：**

```python
obs_seq = current_batch['obs_seq']          # [B,T, state_dim]
act_seq = current_batch['act_seq']          # [B,T, ACTION_DIM]
rew_seq = current_batch['rew_seq']          # [B,T]
disc_seq = current_batch['disc_seq']        # [B,T]
logp_mu_seq = current_batch['logp_mu_seq']  # [B,T]

# 转成 time-major
obs_tm = obs_seq.transpose(0, 1).contiguous()       # [T,B,state_dim]
act_tm = act_seq.transpose(0, 1).contiguous()       # [T,B,ACTION_DIM]
rew_tm = rew_seq.transpose(0, 1).contiguous()       # [T,B]
disc_tm = disc_seq.transpose(0, 1).contiguous()     # [T,B]
logp_mu_tm = logp_mu_seq.transpose(0, 1).contiguous() # [T,B]

# 用当前模型计算 logits & value
action_logits, value = self.model(obs_tm[:-1])          # logits: [T,B,ACTION_DIM,n_bins]? value: [T,B,1]
value = value.squeeze(-1)                               # [T,B]
bootstrap_value = self.model(obs_tm[-1]).squeeze(-1) # [B]

# 多维离散动作的联合 logprob：对 ACTION_DIM 求和
cat = torch.distributions.Categorical(logits=action_logits)  # batch_shape [T,B,ACTION_DIM]
logp_pi_per_dim = cat.log_prob(act_tm)                       # [T,B,ACTION_DIM]
logp_pi = logp_pi_per_dim.sum(dim=-1)                        # [T,B]

# V-trace
log_rhos = logp_pi - logp_mu_tm                              # [T,B]
vs, pg_adv = vtrace_from_log_rhos(log_rhos, disc_tm, rew_tm, value, bootstrap_value)

# advantage 归一化（可用你现在的 all_reduce 逻辑）
adv = pg_adv
adv_mean = adv.mean()
adv_std = adv.std().clamp_min(1e-8)
adv_norm = (adv - adv_mean) / adv_std

# PPO ratio + clip
ratio = torch.exp(log_rhos)                                  # [T,B]
ratio_clip = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS)
surr1 = ratio * adv_norm
surr2 = ratio_clip * adv_norm
policy_loss = -torch.mean(torch.min(surr1, surr2))

value_loss = VF_COEF * torch.mean((value - vs.detach()) ** 2)

entropy = cat.entropy().sum(dim=-1).mean()   # [T,B,ACTION_DIM] -> sum over ACTION_DIM -> mean over T,B
ent_loss = -ENT_COEF * entropy

loss = policy_loss + value_loss + ent_loss   # KL loss 可选
```

> 这里你可以继续保留原先全局 std 归一化 adv 的方式（用 `all_reduce` 聚合），只需把 `adv` 换成 `pg_adv` 即可。

## 6. 针对 ds_meta.py 的修改建议（高斯策略版）

`ds_meta.py` 的结构和数据路径与 `ds_metaworld_ppo_mlp.py` 类似，只是：

-   动作是连续向量 `action`；
-   行为策略信息用 `behaviour_mu`（旧策略的均值）存储；
-   Trainer 中用高斯分布做 PPO ratio。

改造思路与上文完全一致：

**Inference / Rollout 端：**

1.  在 actor 侧计算行为策略对选动作的 log-prob：
    $$
    \log \mu(a_t|s_t) = \sum_{i} \log \mathcal{N}(a_t^{(i)}; \mu^{(i)}, \sigma^{(i)})
    $$
2.  将 `behaviour_mu` 替换 / 补充为 `behaviour_logp`（标量）；
3.  在 `Experience` 中存：
    -   `obs`, `action`, `reward`, `discount`, `behaviour_logp`
4.  `_process_traj` 不再计算 GAE / return，而是把一段 trajectory 打包成 `List[Experience]` + `done` 传入 ReplayBuffer。

**ReplayBufferActor：**

-   与离散版一样，引入 trajectory 级别接口 `add_trajectory` / `sample_sequences`；
-   返回 `obs_seq`, `act_seq`, `rew_seq`, `disc_seq`, `logp_mu_seq`。

**TrainerActor：**

-   `_data_fetching_loop` 用 `sample_sequences`；
-   `run_training_epoch` 中：
    1.  用当前 `ActorCritic` 计算：
        -   当前策略的 `mu_pi`, `log_std_pi`，进而计算 `logp_pi`；
        -   当前 `value`；
        -   `bootstrap_value`；
    2.  计算 `log_rhos = logp_pi - logp_mu`（与离散版相同）；
    3.  调用同一个 `vtrace_from_log_rhos`；
    4.  使用 `vs` 和 `pg_adv` 进入 PPO 的 ratio + clip + value loss 逻辑。

由于 `ds_meta.py` 目前的实现细节你已经非常熟悉，这部分可以视作「照着 MLP 版的 V-trace 接入方案，把所有 `advantage`/`value_target`/`behaviour_mu` 的使用点替换成 `logp_mu` + V-trace」——代码结构类似，不再逐行展开。

## 7. 建议的落地顺序与调试要点

1.  先在 `ds_metaworld_ppo_mlp.py` 上完成一轮 V-trace 改造：
    -   保证 compile & run；
    -   检查：
        -   replay 中 `logp_mu` 分布是否合理；
        -   `ratio = exp(log_rhos)` 的统计（mean/std）；
        -   训练时 `vs` 与 `value` 的曲线是否合理（不爆炸）。
2.  在保证 MLP 离散版收敛正常后，再迁移同样的修改模式到 `ds_meta.py`：
    -   高斯策略的 logprob 是唯一的区别；
    -   其余数据结构 / ReplayBuffer / Trainer 逻辑高度一致。

**调试建议：**

-   先在本地关掉 DeepSpeed / 多卡，只跑单机单卡，确保 V-trace 的数学逻辑正确；
-   在 Trainer 中打印几个 step 的：
    -   `rhos`/`clipped_rhos` 的 histogram；
    -   `vs` - `values` 的均值/方差；
    -   `pg_adv` 的统计；
-   逐步恢复原有的 ZeRO-2、accumulation 步数等设定。