#!/usr/bin/env python3
"""独立、单文件的 ReBRAC-GMM：用像素示范训练 Robomimic CAN。

快速使用：
    python clean/rebrac_can.py train
    python clean/rebrac_can.py train --policy-family deterministic
    python clean/rebrac_can.py train --resume runs/<run>/checkpoints/last.pt
    python clean/rebrac_can.py eval --checkpoint runs/<run>/checkpoints/best.pt
    python clean/rebrac_can.py self-test

本文件不调用 d3rlpy 的算法、继承层次、工厂或训练循环。它直接展开数据、网络、
ReBRAC 损失、评测、TensorBoard、best/last checkpoint 和恢复逻辑，便于逐行研究。

论文依据：Tarasov et al., "Revisiting the Minimalist Approach to Offline
Reinforcement Learning" (ReBRAC, arXiv:2305.09836)，尤其是公式(3)(4)及附录B。
论文原算法为确定性 TD3 actor：actor/critic 都使用3个隐藏层，LayerNorm只用于
critic，actor/critic 分别使用 beta1/beta2 行为正则，Q 项按 TD3+BC 归一化。

本任务的明确实现选择：
  1. 默认 policy-family=gmm 是针对 PH 人类多模态示范的研究扩展，名称为
     ReBRAC-GMM，不能冒充论文原算法；deterministic 分支保留原始MSE公式。
  2. GMM actor 对各分量均值的 min(Q1,Q2) 按混合概率求期望；行为项为每动作维
     平均NLL。target按混合概率采样，评测默认执行最高概率分量均值且不加分量噪声。
  3. 默认batch=1024是CAN稀疏终止奖励适配；论文对Adroit/V-D4RL使用256。
  4. 视觉采用冻结ImageNet ResNet18，不是论文V-D4RL从零训练的CNN；两个相机
     共享骨干，训练特征只缓存到RAM，checkpoint携带一份骨干。
  5. 官方代码存在论文公式未写出的Monte-Carlo return下界；默认关闭，仅由
     --mc-return-lower-bound显式开启。
  6. 评测每个episode按seed重新创建Robosuite环境，因为仅reset(seed=...)不能
     重置Robosuite 1.5内部default_rng。

失败实验诊断与最小修复（2026-12-12）：
  - 原默认配置在CAN PH上训练到45k时，15k/30k/45k三次各10局评测全部0成功；
    Q_min从-5.67继续跌到-12.18，而任务真实折扣回报应在[0,1]附近。
  - 根因不是奖励或next-action错位，而是随机GMM分量与确定性ReBRAC critic MSE
    冲突：随机抽一个分量再与当前单条示范动作比较，合法但不同的模式也被罚。
    critic行为距离约4.3～7.1，旧critic_beta=0.1每步扣0.43～0.71，经Bellman递推
    后主导稀疏终止奖励，导致Q整体成为大负数。
  - GMM只用NLL约束actor。某一分量覆盖示范即可让NLL很好，其他分量均值仍可
    被错误Q拉走；标准差又大量顶到旧上限0.5。训练/验证动作MSE约0.4～0.8，闭环
    却随机执行未经筛选的分量，因此漂亮的负NLL不等于可执行动作正确。
  - 本轮稳健配置：critic_beta从0.1改为0，完全关闭critic侧正则；actor_beta从
    0.1提高到1.0；component_max_std从0.5降到0.2；mixture_entropy_coef从0.01
    改为0；评测从随机分量改为最高概率分量均值；MC return lower bound仍关闭。
    GMM结构、NLL公式、target分量采样和其他ReBRAC公式保持不变。此时算法更准确地
    说是“GMM actor版TD3+BC”，并非严格原版TD3+BC（原版actor是确定性的）。
  - 若未来既保留GMM又保留critic正则，严格BRAC应另训behavior GMM，再比较策略
    与行为分布（如MMD或Monte-Carlo KL）；不能继续把随机分量和单条动作做L2。

产物放在项目 runs/；每个run只保留best.pt和last.pt。本脚本checkpoint包含网络、
目标网络、优化器、视觉骨干、scaler、RNG和数据身份，只加载自己生成的可信文件。
"""

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import signal
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Independent, MixtureSameFamily, Normal


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = Path('/home/bison/robomimic/datasets/can/ph/image_v15.hdf5')
CAMERAS = ('agentview_image', 'robot0_eye_in_hand_image')
PROPRIO = ('robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos')
FEATURE_DIM = 1033
ACTION_DIM = 7
FORMAT = 'clean-rebrac-gmm-can-v1'
WEIGHTS = 'ResNet18_Weights.IMAGENET1K_V1'


# -------------------- 随机性、数值检查和原子文件 --------------------
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def rng_state():
    return {
        'python': random.getstate(), 'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] and torch.cuda.is_initialized():
        if len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA设备数量改变，不能精确恢复RNG')
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


@contextmanager
def isolated_rng():
    state = rng_state()
    try:
        yield
    finally:
        restore_rng(state)


def require_finite(value, name):
    if not torch.isfinite(value).all():
        raise FloatingPointError(f'{name}存在NaN/Inf')


def gradient_norm(module):
    grads = [p.grad.detach() for p in module.parameters() if p.grad is not None]
    for grad in grads:
        require_finite(grad, 'gradient')
    if not grads:
        return 0.0
    return float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.tmp')
    try:
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.tmp')
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint.get('format') != FORMAT:
        raise ValueError(
            f"checkpoint格式为{checkpoint.get('format')!r}，只接受{FORMAT!r}"
        )
    return checkpoint


# -------------------- 冻结的官方ImageNet视觉和RAM特征缓存 --------------------
def make_visual(device, pretrained):
    from torchvision.models import ResNet18_Weights, resnet18
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights if pretrained else None)
    model.fc = nn.Identity()
    model.requires_grad_(False).eval()
    return model.to(device), weights.transforms()


@torch.no_grad()
def encode_images(visual, transform, images, proprio, device):
    features = []
    for image in images:
        image = np.asarray(image)
        if image.ndim == 3:
            image = image[None]
        if image.dtype != np.uint8 or image.shape[-1] != 3:
            raise ValueError('视觉输入必须是NHWC uint8 RGB')
        tensor = torch.as_tensor(
            np.ascontiguousarray(image.transpose(0, 3, 1, 2)), device=device
        )
        features.append(visual(transform(tensor)))
    low_dim = torch.as_tensor(proprio, dtype=torch.float32, device=device)
    if low_dim.ndim == 1:
        low_dim = low_dim[None]
    return torch.cat([*features, low_dim], -1).cpu().numpy().astype(np.float32)


def names_in(file, split):
    return [
        item.decode() if isinstance(item, bytes) else str(item)
        for item in file[f'mask/{split}'][()]
    ]


def dataset_identity(path):
    import h5py
    path = Path(path).expanduser().resolve()
    stat = path.stat()
    with h5py.File(path, 'r') as file:
        groups = {name: names_in(file, name) for name in ('train', 'valid')}
        if set(groups['train']) & set(groups['valid']):
            raise ValueError('train/valid示范名单重叠')
    digest = hashlib.sha256(json.dumps(groups, sort_keys=True).encode()).hexdigest()
    return {
        'path': str(path), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
        'split_sha256': digest,
    }


def discounted_returns(rewards, gamma):
    result = np.empty_like(rewards, dtype=np.float32)
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running = float(rewards[index]) + gamma * running
        result[index] = running
    return result


def cache_dataset(path, split, visual, transform, device, gamma, show_progress):
    """按episode读图并缓存特征；显式next index，绝不跨示范连接。"""
    import h5py
    from tqdm.auto import tqdm
    observations, actions, rewards, dones, next_indices, returns = [], [], [], [], [], []
    offset = 0
    with h5py.File(path, 'r') as file:
        env_meta = json.loads(file['data'].attrs['env_args'])
        if env_meta['env_name'] != 'PickPlaceCan':
            raise ValueError('本脚本只接受PickPlaceCan数据')
        names = names_in(file, split)
        if not names:
            raise ValueError(f'mask/{split}为空')
        iterator = tqdm(
            names, desc=f'缓存{split}视觉特征', disable=not show_progress,
            file=sys.stdout, dynamic_ncols=True,
        )
        for name in iterator:
            demo = file[f'data/{name}']
            terminal = np.flatnonzero(demo['dones'][()])
            if not len(terminal):
                raise ValueError(f'{name}没有terminal')
            count = int(terminal[0]) + 1
            reward = np.asarray(demo['rewards'][:count], dtype=np.float32).reshape(-1)
            if not (np.all(reward[:-1] == 0) and reward[-1] == 1):
                raise ValueError(f'{name}不是成功稀疏示范')
            action = np.asarray(demo['actions'][:count], dtype=np.float32)
            if action.shape != (count, ACTION_DIM) or not np.isfinite(action).all():
                raise ValueError(f'{name}动作形状或有限值错误')
            if np.abs(action).max() > 1.0001:
                raise ValueError(f'{name}动作超出[-1,1]')
            encoded, obs = [], demo['obs']
            for start in range(0, count, 64):
                stop = min(start + 64, count)
                images = [obs[key][start:stop] for key in CAMERAS]
                proprio = np.concatenate(
                    [obs[key][start:stop] for key in PROPRIO], axis=-1
                )
                encoded.append(
                    encode_images(visual, transform, images, proprio, device)
                )
            observations.append(np.concatenate(encoded))
            actions.append(action)
            rewards.append(reward[:, None])
            returns.append(discounted_returns(reward, gamma)[:, None])
            done = np.zeros((count, 1), dtype=np.float32)
            done[-1] = 1
            dones.append(done)
            nxt = np.arange(offset + 1, offset + count + 1)
            nxt[-1] = offset + count - 1
            next_indices.append(nxt)
            offset += count
    data = {
        'obs': np.concatenate(observations), 'actions': np.concatenate(actions),
        'rewards': np.concatenate(rewards), 'dones': np.concatenate(dones),
        'next_indices': np.concatenate(next_indices),
        'mc_returns': np.concatenate(returns),
    }
    if not all(np.isfinite(value).all() for value in data.values()):
        raise ValueError('缓存数据存在NaN/Inf')
    return data, env_meta


def fit_scaler(data):
    return {
        'mean': data['obs'].mean(0, dtype=np.float64).astype(np.float32),
        'std': data['obs'].std(0, dtype=np.float64).astype(np.float32),
        'eps': 1e-3,
    }


def normalize(observations, scaler, device):
    value = torch.as_tensor(observations, dtype=torch.float32, device=device)
    mean = torch.as_tensor(scaler['mean'], device=device)
    std = torch.as_tensor(scaler['std'], device=device)
    return (value - mean) / (std + scaler['eps'])


def batch_from_indices(data, indices, scaler, device):
    next_obs = data['obs'][data['next_indices'][indices]].copy()
    next_obs[data['dones'][indices, 0] == 1] = 0
    return {
        'obs': normalize(data['obs'][indices], scaler, device),
        'actions': torch.as_tensor(data['actions'][indices], device=device),
        'rewards': torch.as_tensor(data['rewards'][indices], device=device),
        'next_obs': normalize(next_obs, scaler, device),
        'next_actions': torch.as_tensor(
            data['actions'][data['next_indices'][indices]], device=device
        ),
        'dones': torch.as_tensor(data['dones'][indices], device=device),
        'mc_returns': torch.as_tensor(data['mc_returns'][indices], device=device),
    }


# -------------------- 三层ReBRAC网络：LayerNorm只用于critic --------------------
def hidden_mlp(input_dim, hidden, layers, layer_norm):
    modules = []
    width = input_dim
    for _ in range(layers):
        modules.extend([nn.Linear(width, hidden), nn.ReLU()])
        if layer_norm:
            modules.append(nn.LayerNorm(hidden))
        width = hidden
    return nn.Sequential(*modules)


class DeterministicActor(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden, layers):
        super().__init__()
        self.trunk = hidden_mlp(obs_dim, hidden, layers, False)
        self.output = nn.Linear(hidden, action_dim)

    def forward(self, obs):
        return self.output(self.trunk(obs)).tanh()


class GMMActor(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden, layers, components,
                 min_std, max_std):
        super().__init__()
        self.action_dim = action_dim
        self.components = components
        self.min_logstd, self.max_logstd = math.log(min_std), math.log(max_std)
        self.trunk = hidden_mlp(obs_dim, hidden, layers, False)
        self.means = nn.Linear(hidden, action_dim * components)
        self.logstds = nn.Linear(hidden, action_dim * components)
        self.logits = nn.Linear(hidden, components)

    def parameters_for(self, obs):
        feature = self.trunk(obs)
        means = self.means(feature).reshape(-1, self.components, self.action_dim).tanh()
        logstds = self.logstds(feature).reshape_as(means).clamp(
            self.min_logstd, self.max_logstd
        )
        logits = self.logits(feature)
        return means, logstds.exp(), logits

    def forward(self, obs):
        means, stds, logits = self.parameters_for(obs)
        return MixtureSameFamily(
            Categorical(logits=logits), Independent(Normal(means, stds), 1)
        )


class Critic(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden, layers):
        super().__init__()
        self.trunk = hidden_mlp(obs_dim + action_dim, hidden, layers, True)
        self.output = nn.Linear(hidden, 1)

    def forward(self, obs, action):
        return self.output(self.trunk(torch.cat([obs, action], -1)))


def make_agent(config, device):
    if config['policy_family'] == 'gmm':
        actor = GMMActor(
            config['obs_dim'], config['action_dim'], config['hidden'],
            config['hidden_layers'], config['mixture_components'],
            config['component_min_std'], config['component_max_std'],
        ).to(device)
    else:
        actor = DeterministicActor(
            config['obs_dim'], config['action_dim'], config['hidden'],
            config['hidden_layers'],
        ).to(device)
    critics = nn.ModuleList([
        Critic(config['obs_dim'], config['action_dim'], config['hidden'],
               config['hidden_layers']).to(device)
        for _ in range(2)
    ])
    target_actor = copy.deepcopy(actor).requires_grad_(False).eval()
    target_critics = copy.deepcopy(critics).requires_grad_(False).eval()
    return {
        'actor': actor, 'critics': critics,
        'target_actor': target_actor, 'target_critics': target_critics,
        'actor_optim': torch.optim.Adam(actor.parameters(), lr=config['actor_lr']),
        'critic_optim': torch.optim.Adam(critics.parameters(), lr=config['critic_lr']),
    }


def min_q(critics, obs, action):
    return torch.minimum(critics[0](obs, action), critics[1](obs, action))


def component_q(critics, obs, means):
    batch, count, action_dim = means.shape
    repeated = obs[:, None, :].expand(-1, count, -1).reshape(batch * count, -1)
    values = min_q(critics, repeated, means.reshape(batch * count, action_dim))
    return values.reshape(batch, count)


@torch.no_grad()
def select_component_mean(actor, obs, selection='sample', component_noise=False):
    if isinstance(actor, DeterministicActor):
        return actor(obs)
    means, stds, logits = actor.parameters_for(obs)
    if selection == 'sample':
        indices = Categorical(logits=logits).sample()
    elif selection == 'top':
        indices = logits.argmax(-1)
    else:
        raise ValueError(f'未知GMM分量选择方式: {selection}')
    row = torch.arange(len(obs), device=obs.device)
    action = means[row, indices]
    if component_noise:
        action = action + torch.randn_like(action) * stds[row, indices]
    return action.clamp(-1, 1)


@torch.no_grad()
def sync_target(target, online, tau):
    for target_param, param in zip(target.parameters(), online.parameters()):
        target_param.mul_(1 - tau).add_(param, alpha=tau)
    for target_buffer, buffer in zip(target.buffers(), online.buffers()):
        target_buffer.copy_(buffer)


# -------------------- ReBRAC / ReBRAC-GMM 损失与更新 --------------------
def actor_terms(agent, obs, actions, config):
    """返回actor总损失及可解释分项；critic参数不在actor optimizer中。"""
    actor, critics = agent['actor'], agent['critics']
    if isinstance(actor, GMMActor):
        distribution = actor(obs)
        means, _, logits = actor.parameters_for(obs)
        probabilities = logits.softmax(-1)
        q_components = component_q(critics, obs, means)
        q_policy = (probabilities * q_components).sum(-1, keepdim=True)
        # joint log_prob 是7维动作的联合密度；除以维数让beta尺度不依赖动作维数。
        behavior = -distribution.log_prob(actions).mean() / actions.shape[-1]
        entropy = Categorical(logits=logits).entropy().mean()
        effective = entropy.exp()
        top_probability = probabilities.max(-1).values.mean()
        std = distribution.component_distribution.base_dist.scale
        diagnostics = {
            'mixture_entropy': entropy, 'mixture_effective_components': effective,
            'mixture_top_probability': top_probability,
            'component_std': std.mean(), 'component_std_min': std.min(),
            'component_std_max': std.max(),
        }
    else:
        policy_action = actor(obs)
        q_policy = min_q(critics, obs, policy_action)
        # 论文公式使用动作向量平方距离的和，而不是逐维mean。
        behavior = (policy_action - actions).square().sum(-1).mean()
        entropy = behavior.new_zeros(())
        diagnostics = {}
    q_scale = q_policy.abs().mean().detach().clamp_min(config['q_normalization_eps'])
    q_lambda = 1.0 / q_scale
    q_objective = -q_lambda * q_policy.mean()
    entropy_bonus = config['mixture_entropy_coef'] * entropy
    loss = q_objective + config['actor_beta'] * behavior - entropy_bonus
    return loss, {
        'actor_q_objective': q_objective,
        'actor_behavior_loss': behavior,
        'actor_behavior_term': config['actor_beta'] * behavior,
        'actor_entropy_bonus': entropy_bonus,
        'actor_q_mean': q_policy.mean(),
        'actor_q_lambda': q_lambda,
        **diagnostics,
    }


@torch.no_grad()
def critic_target(agent, batch, config, fixed_noise=None, fixed_next_action=None):
    next_action = (
        fixed_next_action if fixed_next_action is not None
        else select_component_mean(
            agent['target_actor'], batch['next_obs'], 'sample'
        )
    )
    noise = (
        fixed_noise if fixed_noise is not None
        else torch.randn_like(next_action) * config['target_noise']
    )
    noise = noise.clamp(-config['noise_clip'], config['noise_clip'])
    smoothed = (next_action + noise).clamp(-1, 1)
    next_q = min_q(agent['target_critics'], batch['next_obs'], smoothed)
    critic_bc = (smoothed - batch['next_actions']).square().sum(-1, keepdim=True)
    regularized_q = next_q - config['critic_beta'] * critic_bc
    target = batch['rewards'] + config['gamma'] * (1 - batch['dones']) * regularized_q
    if config['mc_return_lower_bound']:
        target = torch.maximum(target, batch['mc_returns'])
    return target, {
        'target_q_before_regularization': next_q.mean(),
        'critic_behavior_loss': critic_bc.mean(),
        'critic_behavior_term': config['critic_beta'] * critic_bc.mean(),
        'target_action_abs_mean': smoothed.abs().mean(),
        'target_noise_abs_mean': noise.abs().mean(),
    }


def update(agent, batch, config, step):
    """一次完整update：每步critic；每policy_interval步actor和所有target。"""
    critics = agent['critics']
    target, target_metrics = critic_target(agent, batch, config)
    q1 = critics[0](batch['obs'], batch['actions'])
    q2 = critics[1](batch['obs'], batch['actions'])
    critic_loss_1 = (q1 - target).square().mean()
    critic_loss_2 = (q2 - target).square().mean()
    critic_loss = critic_loss_1 + critic_loss_2
    require_finite(critic_loss, 'critic_loss')
    agent['critic_optim'].zero_grad(set_to_none=True)
    critic_loss.backward()
    critic_grad = gradient_norm(critics)
    agent['critic_optim'].step()

    metrics = {
        'critic_loss': critic_loss.item(),
        'critic_loss_q1': critic_loss_1.item(),
        'critic_loss_q2': critic_loss_2.item(),
        'critic_grad_norm': critic_grad,
        'q1_mean': q1.mean().item(), 'q2_mean': q2.mean().item(),
        'q_min_mean': torch.minimum(q1, q2).mean().item(),
        'q_disagreement': (q1 - q2).abs().mean().item(),
        'td_target_mean': target.mean().item(),
        'td_abs_error': (
            (q1 - target).abs().mean() + (q2 - target).abs().mean()
        ).mul(.5).item(),
        **{name: value.item() for name, value in target_metrics.items()},
    }

    if step % config['policy_interval'] == 0:
        # 保留Q对动作的导数，但冻结critic权重，避免actor backward累计无用critic梯度。
        # requires_grad=False不会切断输入action的计算图。
        for parameter in critics.parameters():
            parameter.grad = None
            parameter.requires_grad_(False)
        try:
            actor_loss, terms = actor_terms(
                agent, batch['obs'], batch['actions'], config
            )
            require_finite(actor_loss, 'actor_loss')
            agent['actor_optim'].zero_grad(set_to_none=True)
            actor_loss.backward()
            actor_grad = gradient_norm(agent['actor'])
            agent['actor_optim'].step()
        finally:
            for parameter in critics.parameters():
                parameter.requires_grad_(True)
        assert all(parameter.grad is None for parameter in critics.parameters())
        sync_target(agent['target_actor'], agent['actor'], config['tau'])
        sync_target(agent['target_critics'], critics, config['tau'])
        metrics.update({
            'actor_loss': actor_loss.item(), 'actor_grad_norm': actor_grad,
            **{name: value.item() for name, value in terms.items()},
        })
    for module in (agent['actor'], critics):
        for parameter in module.parameters():
            require_finite(parameter, 'updated parameter')
    return metrics


@torch.no_grad()
def choose_action(agent, obs, selection='top', component_noise=False):
    return select_component_mean(
        agent['actor'], obs, selection, component_noise
    )


@torch.no_grad()
def diagnose(agent, data, scaler, device):
    ids = np.linspace(0, len(data['obs']) - 1, min(256, len(data['obs'])), dtype=int)
    obs = normalize(data['obs'][ids], scaler, device)
    actions = torch.as_tensor(data['actions'][ids], device=device)
    actor = agent['actor']
    if isinstance(actor, GMMActor):
        distribution = actor(obs)
        predicted = distribution.mean.clamp(-1, 1)
        nll = -distribution.log_prob(actions).mean() / actions.shape[-1]
        means, _, logits = actor.parameters_for(obs)
        q_policy = (
            logits.softmax(-1) * component_q(agent['critics'], obs, means)
        ).sum(-1)
    else:
        predicted = actor(obs)
        nll = predicted.new_zeros(())
        q_policy = min_q(agent['critics'], obs, predicted)[:, 0]
    mse = (predicted - actions).square().mean(0)
    q_data = min_q(agent['critics'], obs, actions)[:, 0]
    shuffled = obs.clone()
    shuffled[:, :1024] = shuffled.flip(0)[:, :1024]
    q_shuffled = min_q(agent['critics'], shuffled, actions)[:, 0]
    result = {
        'action_mse': mse.mean().item(), 'action_nll_per_dim': nll.item(),
        'q_data_mean': q_data.mean().item(),
        'q_policy_mean': q_policy.mean().item(),
        'q_policy_minus_data': (q_policy - q_data).mean().item(),
        'q_visual_shuffle_delta': (q_shuffled - q_data).abs().mean().item(),
    }
    result.update({f'action_mse_dim{index}': value for index, value in enumerate(mse.tolist())})
    return result


# -------------------- 真正独立seed的Robosuite闭环评测 --------------------
def create_env(env_meta, gui, seed):
    from robomimic.utils import env_utils, obs_utils
    obs_utils.initialize_obs_modality_mapping_from_dict(
        {'rgb': list(CAMERAS), 'low_dim': list(PROPRIO)}
    )
    metadata = copy.deepcopy(env_meta)
    metadata['env_kwargs'].update(
        camera_names=['agentview', 'robot0_eye_in_hand'],
        camera_heights=84, camera_widths=84, camera_depths=False, seed=seed,
    )
    return env_utils.create_env_from_metadata(
        env_meta=metadata, render=gui, render_offscreen=True, use_image_obs=True
    )


def close_env(env):
    underlying = getattr(env, 'env', env)
    if hasattr(underlying, 'close'):
        underlying.close()


def features_from_env(observation, visual, transform, device):
    return encode_images(
        visual, transform, [observation[key] for key in CAMERAS],
        np.concatenate([observation[key] for key in PROPRIO]), device,
    )


def evaluate(agent, visual, transform, scaler, env_meta, config, device,
             episodes, seed, gui=False, video_path=None, show_progress=True):
    from tqdm.auto import tqdm
    outcomes, writer, env = [], None, None
    with isolated_rng():
        try:
            if video_path is not None:
                import imageio.v2 as imageio
                video_path = Path(video_path).expanduser().resolve()
                video_path.parent.mkdir(parents=True, exist_ok=True)
                writer = imageio.get_writer(
                    str(video_path), fps=20, codec='libx264', macro_block_size=None
                )
            iterator = tqdm(
                range(episodes), desc='闭环评测', disable=not show_progress,
                file=sys.stdout, dynamic_ncols=True,
            )
            for episode in iterator:
                episode_seed = seed + episode
                seed_everything(episode_seed)
                if env is not None:
                    close_env(env)
                env = create_env(env_meta, gui, episode_seed)
                observation = env.reset()
                success = False
                for step in range(config['horizon']):
                    feature = features_from_env(
                        observation, visual, transform, device
                    )
                    normalized = normalize(feature, scaler, device)
                    action = choose_action(
                        agent, normalized, config['eval_component_selection'],
                        config['eval_component_noise'],
                    )[0]
                    observation, _, _, _ = env.step(action.cpu().numpy())
                    success = bool(env.is_success()['task'])
                    if gui:
                        env.render(mode='human')
                    if writer is not None:
                        writer.append_data(observation[CAMERAS[0]])
                    if success:
                        break
                outcome = {
                    'seed': episode_seed, 'success': success,
                    'steps': step + 1, 'return': float(success),
                }
                outcomes.append(outcome)
                iterator.set_postfix(
                    success=f'{np.mean([x["success"] for x in outcomes]):.1%}',
                    last_steps=step + 1,
                )
                if not show_progress:
                    print(
                        f'Episode {episode + 1}/{episodes}: {outcome}', flush=True
                    )
        finally:
            if writer is not None:
                writer.close()
            if env is not None:
                close_env(env)
    return {
        'success_rate': float(np.mean([item['success'] for item in outcomes])),
        'mean_return': float(np.mean([item['return'] for item in outcomes])),
        'mean_length': float(np.mean([item['steps'] for item in outcomes])),
        'episodes': outcomes,
    }


# -------------------- TensorBoard、best/last与完整恢复 --------------------
def agent_state(agent):
    return {
        name: value.state_dict()
        for name, value in agent.items()
        if hasattr(value, 'state_dict')
    }


def restore_agent(agent, state):
    for name, value in state.items():
        agent[name].load_state_dict(value)


def make_payload(agent, visual, scaler, config, env_meta, identity, run_dir,
                 step, sums, counts, best_score, history, status):
    return {
        'format': FORMAT, 'config': config, 'agent': agent_state(agent),
        'visual': visual.state_dict(), 'scaler': scaler, 'env_meta': env_meta,
        'dataset_identity': identity, 'run_dir': str(run_dir), 'step': step,
        'epoch_metric_sums': dict(sums), 'epoch_metric_counts': dict(counts),
        'best_score': best_score, 'evaluation_history': history,
        'rng': rng_state(), 'status': status,
    }


class Artifacts:
    def __init__(self, directory, config, enable_tensorboard, resume_step=None):
        self.directory = Path(directory)
        self.checkpoints = self.directory / 'checkpoints'
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        self.writer = None
        if enable_tensorboard:
            from tensorboardX import SummaryWriter
            kwargs = {} if resume_step is None else {'purge_step': resume_step + 1}
            self.writer = SummaryWriter(
                logdir=str(self.directory),
                filename_suffix=f'.pid{os.getpid()}.{time.time_ns()}', **kwargs,
            )
            self.writer.add_text(
                'offline/configuration',
                json.dumps(config, ensure_ascii=False, indent=2), resume_step or 0,
            )
            self.writer.add_text(
                'offline/algorithm_notes', json.dumps({
                    'algorithm': 'ReBRAC-GMM' if config['policy_family'] == 'gmm' else 'ReBRAC',
                    'paper_actor': 'deterministic; GMM is an explicit CAN PH extension',
                    'actor_regularizer': 'GMM NLL/action_dim or deterministic squared distance sum',
                    'critic_regularizer': 'disabled when critic_beta=0; sampled-action MSE otherwise',
                    'eval_component_selection': config['eval_component_selection'],
                    'layer_norm': 'critic hidden layers only',
                    'visual': WEIGHTS + ', frozen, two shared-camera passes',
                    'mc_return_lower_bound': config['mc_return_lower_bound'],
                }, ensure_ascii=False, indent=2), resume_step or 0,
            )

    def scalars(self, prefix, metrics, step):
        if self.writer is not None:
            for name, value in metrics.items():
                self.writer.add_scalar(f'{prefix}/{name}', value, step)
            self.writer.flush()

    def save_best(self, payload, score):
        if not math.isfinite(score) or score <= payload['best_score']:
            return False
        payload['best_score'] = score
        atomic_torch_save(self.checkpoints / 'best.pt', payload)
        return True

    def save_last(self, payload):
        atomic_torch_save(self.checkpoints / 'last.pt', payload)
        if not (self.checkpoints / 'best.pt').exists():
            atomic_torch_save(self.checkpoints / 'best.pt', payload)

    def close(self):
        if self.writer is not None:
            self.writer.close()


def config_from_args(args):
    names = (
        'steps_per_epoch', 'batch_size', 'hidden', 'hidden_layers',
        'actor_lr', 'critic_lr', 'actor_beta', 'critic_beta', 'gamma', 'tau',
        'target_noise', 'noise_clip', 'policy_interval', 'q_normalization_eps',
        'policy_family', 'mixture_components', 'component_min_std',
        'component_max_std', 'mixture_entropy_coef',
        'eval_component_selection', 'eval_component_noise',
        'mc_return_lower_bound', 'eval_episodes', 'eval_seed', 'horizon',
        'seed', 'threads',
    )
    return {
        **{name: getattr(args, name) for name in names},
        'obs_dim': FEATURE_DIM, 'action_dim': ACTION_DIM, 'weights': WEIGHTS,
    }


def resolve_config(config):
    config = dict(config)
    required = {
        'steps_per_epoch': 15000, 'batch_size': 1024, 'hidden': 256,
        'hidden_layers': 3, 'actor_lr': 1e-4, 'critic_lr': 3e-4,
        'actor_beta': 1.0, 'critic_beta': 0.0, 'gamma': .99, 'tau': .005,
        'target_noise': .2, 'noise_clip': .5, 'policy_interval': 2,
        'q_normalization_eps': 1e-6, 'policy_family': 'gmm',
        'mixture_components': 5, 'component_min_std': .03,
        'component_max_std': .2, 'mixture_entropy_coef': 0.0,
        # 旧checkpoint没有此字段时保持旧的随机评测语义；新CLI显式写入top。
        'eval_component_selection': 'sample', 'eval_component_noise': False,
        'mc_return_lower_bound': False,
        'eval_episodes': 10, 'eval_seed': 1000, 'horizon': 400,
        'seed': 1, 'threads': 2, 'obs_dim': FEATURE_DIM,
        'action_dim': ACTION_DIM, 'weights': WEIGHTS,
    }
    for name, value in required.items():
        config.setdefault(name, value)
    if config['policy_family'] not in ('gmm', 'deterministic'):
        raise ValueError('policy_family必须为gmm或deterministic')
    if config['eval_component_selection'] not in ('top', 'sample'):
        raise ValueError('eval_component_selection必须为top或sample')
    if not 0 < config['gamma'] <= 1 or not 0 < config['tau'] <= 1:
        raise ValueError('gamma和tau必须在(0,1]')
    if not 0 < config['component_min_std'] < config['component_max_std']:
        raise ValueError('GMM std范围错误')
    for name in ('actor_beta', 'critic_beta', 'mixture_entropy_coef'):
        if not math.isfinite(config[name]) or config[name] < 0:
            raise ValueError(f'{name}必须是非负有限数')
    if config['policy_family'] == 'deterministic' and config['mixture_entropy_coef']:
        # 该项在确定性分支没有意义，拒绝静默忽略。
        raise ValueError('deterministic消融必须显式设置--mixture-entropy-coef 0')
    return config


def metadata(config, identity, run_dir, step, best, history, status, runtime):
    return {
        'algorithm': 'clean_rebrac_gmm' if config['policy_family'] == 'gmm' else 'clean_rebrac',
        'task': 'can-ph-pixel', 'format': FORMAT, 'run_id': run_dir.name,
        'config': config, 'dataset': identity, 'step': step,
        'best_score': best if math.isfinite(best) else None,
        'best_is_evaluated': math.isfinite(best), 'status': status,
        'evaluation_history': history, 'runtime': runtime,
        'versions': {
            'python': platform.python_version(), 'torch': torch.__version__,
            'numpy': np.__version__,
        },
        'visual': {
            'weights': WEIGHTS, 'frozen': True, 'feature_cache': 'RAM only',
            'camera_order': list(CAMERAS),
            'transform': 'official Resize256/CenterCrop224/ImageNet normalization',
        },
    }


def averaged_metrics(sums, counts):
    return {name: sums[name] / counts[name] for name in sums}


def train(args):
    from tqdm.auto import tqdm
    resumed = load_checkpoint(args.resume) if args.resume else None
    if resumed:
        if resumed['status'] == 'failed':
            raise ValueError('failed checkpoint可能是半更新状态，拒绝续训')
        config = resolve_config(resumed['config'])
        for name in config:
            option = '--' + name.replace('_', '-')
            if option in args.explicit_options and hasattr(args, name):
                if getattr(args, name) != config[name]:
                    raise ValueError(f'resume不允许改变{name}')
        data_path = args.dataset or Path(resumed['dataset_identity']['path'])
        run_dir = Path(resumed['run_dir'])
        if not run_dir.is_dir():
            raise ValueError('恢复训练要求原run目录存在')
        if resumed['step'] >= args.steps:
            raise ValueError('--steps是目标总步数，必须大于checkpoint step')
    else:
        config = resolve_config(config_from_args(args))
        data_path = args.dataset or DEFAULT_DATA
        timestamp = datetime.now().astimezone().strftime('%Y%m%d-%H%M%S')
        prefix = 'clean_rebrac_gmm' if config['policy_family'] == 'gmm' else 'clean_rebrac'
        run_dir = ROOT / 'runs' / (
            f'{prefix}_can-ph-pixel_pid{os.getpid()}_{timestamp}'
        )
        run_dir.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(config['threads'])
    identity = dataset_identity(data_path)
    if resumed and identity != resumed['dataset_identity']:
        raise ValueError('数据身份或train/valid分组变化，拒绝恢复')
    seed_everything(config['seed'])
    visual, transform = make_visual(args.device, pretrained=resumed is None)
    if resumed:
        visual.load_state_dict(resumed['visual'])
    agent = make_agent(config, args.device)
    if resumed:
        restore_agent(agent, resumed['agent'])
    train_data, env_meta = cache_dataset(
        data_path, 'train', visual, transform, args.device, config['gamma'],
        not args.no_progress,
    )
    valid_data, _ = cache_dataset(
        data_path, 'valid', visual, transform, args.device, config['gamma'],
        not args.no_progress,
    )
    scaler = resumed['scaler'] if resumed else fit_scaler(train_data)
    step = resumed['step'] if resumed else 0
    sums = resumed.get('epoch_metric_sums', {}) if resumed else {}
    counts = resumed.get('epoch_metric_counts', {}) if resumed else {}
    best = resumed['best_score'] if resumed else -math.inf
    history = resumed['evaluation_history'] if resumed else []
    if resumed:
        restore_rng(resumed['rng'])
    artifacts = Artifacts(
        run_dir, config, not args.no_tensorboard, step if resumed else None
    )
    runtime = {
        'device': args.device, 'target_total_steps': args.steps,
        'tensorboard_enabled': not args.no_tensorboard,
        'evaluation_enabled': not args.no_evaluation,
        'progress_enabled': not args.no_progress,
    }
    atomic_json(
        run_dir / 'metadata.json',
        metadata(config, identity, run_dir, step, best, history, 'running', runtime),
    )
    print(
        f'Run: {run_dir}\n训练transitions: {len(train_data["obs"])}; '
        f'验证transitions: {len(valid_data["obs"])}\n'
        f'policy={config["policy_family"]}, batch={config["batch_size"]}, '
        f'actor/critic lr={config["actor_lr"]}/{config["critic_lr"]}, '
        f'beta={config["actor_beta"]}/{config["critic_beta"]}', flush=True,
    )
    status, stop = 'failed', [False]
    previous_sigint = signal.getsignal(signal.SIGINT)

    def request_stop(signum, frame):
        stop[0] = True

    signal.signal(signal.SIGINT, request_stop)
    try:
        while step < args.steps and not stop[0]:
            epoch_end = min(
                args.steps,
                ((step // config['steps_per_epoch']) + 1) * config['steps_per_epoch'],
            )
            progress = tqdm(
                total=epoch_end - step, desc=f'Epoch {step // config["steps_per_epoch"] + 1}',
                disable=args.no_progress, unit='update', file=sys.stdout,
                dynamic_ncols=True,
            )
            while step < epoch_end and not stop[0]:
                indices = np.random.randint(
                    len(train_data['obs']), size=config['batch_size']
                )
                batch = batch_from_indices(train_data, indices, scaler, args.device)
                metrics = update(agent, batch, config, step)
                step += 1
                for name, value in metrics.items():
                    sums[name] = sums.get(name, 0.0) + value
                    counts[name] = counts.get(name, 0) + 1
                progress.update(1)
                if step % 100 == 0:
                    progress.set_postfix(
                        critic=f'{metrics["critic_loss"]:.3g}',
                        actor=f'{metrics.get("actor_loss", float("nan")):.3g}',
                        q=f'{metrics["q_min_mean"]:.3g}',
                    )
            progress.close()
            if step == epoch_end:
                means = averaged_metrics(sums, counts)
                artifacts.scalars('offline', means, step)
                with isolated_rng():
                    artifacts.scalars(
                        'diagnostics/train',
                        diagnose(agent, train_data, scaler, args.device), step,
                    )
                    artifacts.scalars(
                        'diagnostics/valid',
                        diagnose(agent, valid_data, scaler, args.device), step,
                    )
                print(
                    f'update={step}: critic={means["critic_loss"]:.6g}, '
                    f'actor={means.get("actor_loss", float("nan")):.6g}, '
                    f'Q={means["q_min_mean"]:.5g}', flush=True,
                )
                sums, counts = {}, {}
                if not args.no_evaluation:
                    result = evaluate(
                        agent, visual, transform, scaler, env_meta, config,
                        args.device, config['eval_episodes'], config['eval_seed'],
                        show_progress=not args.no_progress,
                    )
                    score = result['success_rate']
                    history.append({'step': step, **result})
                    artifacts.scalars('offline', {
                        'success_rate': score,
                        'evaluation': result['mean_return'],
                        'eval_episode_length': result['mean_length'],
                    }, step)
                    payload = make_payload(
                        agent, visual, scaler, config, env_meta, identity, run_dir,
                        step, sums, counts, best, history, 'running',
                    )
                    if artifacts.save_best(payload, score):
                        best = score
                        print(f'New best: {score:.1%} at update={step}', flush=True)
                atomic_json(
                    run_dir / 'metadata.json',
                    metadata(
                        config, identity, run_dir, step, best, history,
                        'running', runtime,
                    ),
                )
        status = 'interrupted' if stop[0] else 'completed'
    finally:
        active_error = sys.exc_info()[0] is not None
        try:
            payload = make_payload(
                agent, visual, scaler, config, env_meta, identity, run_dir,
                step, sums, counts, best, history, status,
            )
            artifacts.save_last(payload)
            atomic_json(
                run_dir / 'metadata.json',
                metadata(
                    config, identity, run_dir, step, best, history,
                    status, runtime,
                ),
            )
        except Exception as error:
            print(f'最终保存失败: {error}', file=sys.stderr)
            if not active_error:
                raise
        finally:
            artifacts.close()
            signal.signal(signal.SIGINT, previous_sigint)
    print(f'{status}: {run_dir / "checkpoints"}', flush=True)


def eval_command(args):
    checkpoint = load_checkpoint(args.checkpoint)
    config = resolve_config(checkpoint['config'])
    if args.horizon is not None:
        config['horizon'] = args.horizon
    if args.eval_component_noise is not None:
        config['eval_component_noise'] = args.eval_component_noise
    if args.eval_component_selection is not None:
        config['eval_component_selection'] = args.eval_component_selection
    torch.set_num_threads(args.threads)
    visual, transform = make_visual(args.device, pretrained=False)
    visual.load_state_dict(checkpoint['visual'])
    agent = make_agent(config, args.device)
    restore_agent(agent, checkpoint['agent'])
    result = evaluate(
        agent, visual, transform, checkpoint['scaler'], checkpoint['env_meta'],
        config, args.device, args.episodes, args.seed, args.gui,
        args.video_path, not args.no_progress,
    )
    print('\nEvaluation summary')
    print(f'Success rate: {result["success_rate"]:.1%}')
    print(f'Mean return: {result["mean_return"]:.3f}')
    print(f'Mean episode length: {result["mean_length"]:.1f}')
    print(json.dumps(result, indent=2, ensure_ascii=False))


# -------------------- CPU数值自测：不下载视觉、不启动MuJoCo --------------------
def self_test():
    torch.set_num_threads(1)
    seed_everything(123)
    base = resolve_config({
        'obs_dim': 5, 'action_dim': 2, 'hidden': 16, 'hidden_layers': 3,
        'batch_size': 4, 'steps_per_epoch': 3, 'policy_family': 'gmm',
        'mixture_components': 3, 'actor_lr': 3e-4, 'critic_lr': 3e-4,
        'actor_beta': .1, 'critic_beta': .2, 'gamma': .9, 'tau': .1,
        'target_noise': .2, 'noise_clip': .5, 'policy_interval': 2,
        'q_normalization_eps': 1e-6, 'component_min_std': .03,
        'component_max_std': .5, 'mixture_entropy_coef': .01,
        'mc_return_lower_bound': False,
    })
    agent = make_agent(base, 'cpu')
    for online_name, target_name in (
        ('actor', 'target_actor'), ('critics', 'target_critics')
    ):
        for online, target in zip(
            agent[online_name].state_dict().values(),
            agent[target_name].state_dict().values(),
        ):
            torch.testing.assert_close(online, target, rtol=0, atol=0)

    obs = torch.randn(4, 5)
    actions = torch.empty(4, 2).uniform_(-1, 1)
    batch = {
        'obs': obs, 'actions': actions, 'rewards': torch.tensor([[0.], [0.], [0.], [1.]]),
        'next_obs': torch.randn(4, 5), 'next_actions': torch.empty(4, 2).uniform_(-1, 1),
        'dones': torch.tensor([[0.], [0.], [0.], [1.]]),
        'mc_returns': torch.tensor([[.3], [.4], [.8], [1.]]),
    }

    # GMM形状、std边界、联合似然和“只采样分量均值”。
    distribution = agent['actor'](obs)
    assert distribution.batch_shape == torch.Size([4])
    assert distribution.event_shape == torch.Size([2])
    std = distribution.component_distribution.base_dist.scale
    assert std.min() >= .03 - 1e-7 and std.max() <= .5 + 1e-7
    means, _, logits = agent['actor'].parameters_for(obs)
    sampled = select_component_mean(agent['actor'], obs, 'sample')
    distances = (sampled[:, None] - means).abs().sum(-1)
    assert (distances.min(-1).values == 0).all()
    top = select_component_mean(agent['actor'], obs, 'top')
    rows = torch.arange(len(obs))
    torch.testing.assert_close(top, means[rows, logits.argmax(-1)])
    manual_log_prob = torch.logsumexp(
        logits.log_softmax(-1)
        + distribution.component_distribution.log_prob(actions[:, None, :]), dim=-1,
    )
    torch.testing.assert_close(distribution.log_prob(actions), manual_log_prob)

    # Actor Q项是各分量min-Q的概率期望；NLL按动作维数归一化。
    loss, terms = actor_terms(agent, obs, actions, base)
    manual_q = (
        logits.softmax(-1) * component_q(agent['critics'], obs, means)
    ).sum(-1, keepdim=True)
    torch.testing.assert_close(terms['actor_q_mean'], manual_q.mean())
    torch.testing.assert_close(
        terms['actor_behavior_loss'], -distribution.log_prob(actions).mean() / 2
    )
    require_finite(loss, 'self-test actor loss')

    # critic beta只改变target行为惩罚；固定next action/noise排除随机差异。
    fixed_action = torch.full((4, 2), .25)
    zero_noise = torch.zeros_like(fixed_action)
    no_penalty = {**base, 'critic_beta': 0.0}
    target_a, _ = critic_target(
        agent, batch, no_penalty, zero_noise, fixed_action
    )
    target_b, target_terms = critic_target(
        agent, batch, base, zero_noise, fixed_action
    )
    expected_difference = (
        base['gamma'] * (1 - batch['dones']) * base['critic_beta']
        * (fixed_action - batch['next_actions']).square().sum(-1, keepdim=True)
    )
    torch.testing.assert_close(target_a - target_b, expected_difference)
    assert target_terms['critic_behavior_loss'] >= 0
    default_target, default_terms = critic_target(
        agent, batch, {**base, 'critic_beta': 0.0}, zero_noise, fixed_action
    )
    torch.testing.assert_close(default_target, target_a)
    torch.testing.assert_close(
        default_terms['critic_behavior_term'], torch.zeros(())
    )

    # MC下界必须只在显式开启时生效。
    bounded, _ = critic_target(
        agent, batch, {**base, 'mc_return_lower_bound': True},
        zero_noise, fixed_action,
    )
    assert torch.all(bounded >= batch['mc_returns'])

    # actor beta只线性改变actor loss，不能污染Q项。
    low_loss, low = actor_terms(agent, obs, actions, {**base, 'actor_beta': .1})
    high_loss, high = actor_terms(agent, obs, actions, {**base, 'actor_beta': .3})
    torch.testing.assert_close(
        high_loss - low_loss, .2 * low['actor_behavior_loss']
    )
    torch.testing.assert_close(low['actor_q_objective'], high['actor_q_objective'])

    # 延迟更新：step0更新actor，step1只更新critic，step2再更新actor。
    before = [p.detach().clone() for p in agent['actor'].parameters()]
    metrics0 = update(agent, batch, base, 0)
    after0 = [p.detach().clone() for p in agent['actor'].parameters()]
    assert 'actor_loss' in metrics0
    assert any(not torch.equal(a, b) for a, b in zip(before, after0))
    metrics1 = update(agent, batch, base, 1)
    assert 'actor_loss' not in metrics1
    assert all(torch.equal(a, b) for a, b in zip(
        after0, agent['actor'].parameters()
    ))
    assert all(math.isfinite(value) for value in {**metrics0, **metrics1}.values())

    # 确定性分支严格使用MSE距离和，无GMM熵。
    deterministic_config = {
        **base, 'policy_family': 'deterministic', 'mixture_entropy_coef': 0.0
    }
    deterministic = make_agent(deterministic_config, 'cpu')
    deterministic_loss, deterministic_terms = actor_terms(
        deterministic, obs, actions, deterministic_config
    )
    predicted = deterministic['actor'](obs)
    torch.testing.assert_close(
        deterministic_terms['actor_behavior_loss'],
        (predicted - actions).square().sum(-1).mean(),
    )
    require_finite(deterministic_loss, 'deterministic actor loss')

    # optimizer、target和RNG必须能逐位恢复并复现下一次更新。
    with tempfile.TemporaryDirectory(prefix='clean-rebrac-selftest-') as directory:
        directory = Path(directory)
        state_path = directory / 'state.pt'
        atomic_torch_save(state_path, {
            'format': FORMAT, 'agent': agent_state(agent), 'rng': rng_state(),
        })
        first = update(agent, batch, base, 2)
        saved = load_checkpoint(state_path)
        restored = make_agent(base, 'cpu')
        restore_agent(restored, saved['agent'])
        restore_rng(saved['rng'])
        second = update(restored, batch, base, 2)
        assert first == second
        for name in ('actor', 'critics', 'target_actor', 'target_critics'):
            for value, expected in zip(
                agent[name].state_dict().values(),
                restored[name].state_dict().values(),
            ):
                torch.testing.assert_close(value, expected, rtol=0, atol=0)
        artifacts = Artifacts(directory / 'run', base, False)
        payload = {'format': FORMAT, 'best_score': -math.inf}
        assert artifacts.save_best(payload, .5)
        assert not artifacts.save_best(payload, .4)
        artifacts.save_last(payload)
        assert sorted(p.name for p in artifacts.checkpoints.iterdir()) == [
            'best.pt', 'last.pt'
        ]
        assert not list((directory / 'run').glob('events.*'))
        artifacts.close()

    try:
        require_finite(torch.tensor(float('nan')), 'synthetic')
    except FloatingPointError:
        pass
    else:
        raise AssertionError('NaN必须立即报错')
    print(
        'SELF-TEST PASS: GMM/确定性actor、期望Q、独立beta、双Q TD、'
        'MC下界、延迟更新、soft target、完整恢复、best/last。'
    )


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('必须为正整数')
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('必须为有限正数')
    return number


def nonnegative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError('必须为非负有限数')
    return number


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest='command', required=True)
    train_parser = commands.add_parser('train', help='离线训练或恢复')
    train_parser.add_argument('--dataset', type=Path)
    train_parser.add_argument('--resume', type=Path)
    train_parser.add_argument('--steps', type=positive_int, default=150000)
    train_parser.add_argument('--steps-per-epoch', type=positive_int, default=15000)
    train_parser.add_argument('--batch-size', type=positive_int, default=1024)
    train_parser.add_argument('--hidden', type=positive_int, default=256)
    train_parser.add_argument('--hidden-layers', type=positive_int, default=3)
    train_parser.add_argument('--actor-lr', type=positive_float, default=1e-4)
    train_parser.add_argument('--critic-lr', type=positive_float, default=3e-4)
    train_parser.add_argument('--actor-beta', type=nonnegative_float, default=1.0)
    train_parser.add_argument(
        '--critic-beta', type=nonnegative_float, default=0.0,
        help='默认0以避免随机GMM分量与单条示范动作L2冲突',
    )
    train_parser.add_argument('--gamma', type=positive_float, default=.99)
    train_parser.add_argument('--tau', type=positive_float, default=.005)
    train_parser.add_argument('--target-noise', type=nonnegative_float, default=.2)
    train_parser.add_argument('--noise-clip', type=nonnegative_float, default=.5)
    train_parser.add_argument('--policy-interval', type=positive_int, default=2)
    train_parser.add_argument('--q-normalization-eps', type=positive_float, default=1e-6)
    train_parser.add_argument(
        '--policy-family', choices=['gmm', 'deterministic'], default='gmm'
    )
    train_parser.add_argument('--mixture-components', type=positive_int, default=5)
    train_parser.add_argument('--component-min-std', type=positive_float, default=.03)
    train_parser.add_argument('--component-max-std', type=positive_float, default=.2)
    train_parser.add_argument('--mixture-entropy-coef', type=nonnegative_float, default=0.0)
    train_parser.add_argument(
        '--eval-component-selection', choices=['top', 'sample'], default='top',
        help='默认执行最高概率GMM分量均值；sample保留旧随机消融',
    )
    train_parser.add_argument(
        '--eval-component-noise', action=argparse.BooleanOptionalAction,
        default=False, help='默认只抽分量并执行均值；开启后再抽分量内部高斯噪声',
    )
    train_parser.add_argument('--mc-return-lower-bound', action='store_true')
    train_parser.add_argument('--eval-episodes', type=positive_int, default=10)
    train_parser.add_argument('--eval-seed', type=int, default=1000)
    train_parser.add_argument('--horizon', type=positive_int, default=400)
    train_parser.add_argument('--seed', type=int, default=1)
    train_parser.add_argument('--no-tensorboard', action='store_true')
    train_parser.add_argument('--no-evaluation', action='store_true')
    train_parser.add_argument('--no-progress', action='store_true')

    eval_parser = commands.add_parser('eval', help='加载本脚本.pt闭环评测')
    eval_parser.add_argument('--checkpoint', required=True, type=Path)
    eval_parser.add_argument('--episodes', type=positive_int, default=50)
    eval_parser.add_argument('--seed', type=int, default=1000)
    eval_parser.add_argument('--horizon', type=positive_int)
    eval_parser.add_argument('--no-progress', action='store_true')
    eval_parser.add_argument(
        '--eval-component-noise', action=argparse.BooleanOptionalAction,
        default=None,
    )
    eval_parser.add_argument(
        '--eval-component-selection', choices=['top', 'sample'], default=None,
    )
    render = eval_parser.add_mutually_exclusive_group()
    render.add_argument('--gui', action='store_true')
    render.add_argument('--video-path', type=Path)
    for subparser in (train_parser, eval_parser):
        subparser.add_argument(
            '--device', default='cuda:0' if torch.cuda.is_available() else 'cpu'
        )
        subparser.add_argument('--threads', type=positive_int, default=2)
    commands.add_parser('self-test', help='CPU数值与恢复自测')

    args = parser.parse_args()
    args.explicit_options = {
        token.split('=')[0] for token in sys.argv[1:] if token.startswith('--')
    }
    if args.command == 'train':
        if args.gamma > 1 or args.tau > 1:
            parser.error('gamma和tau必须<=1')
        if args.component_min_std >= args.component_max_std:
            parser.error('component-min-std必须小于component-max-std')
        if args.policy_family == 'deterministic':
            if '--mixture-entropy-coef' in args.explicit_options and args.mixture_entropy_coef:
                parser.error('deterministic分支的mixture-entropy-coef必须为0')
            args.mixture_entropy_coef = 0.0
    return args


def main():
    args = parse_args()
    if args.command == 'train':
        train(args)
    elif args.command == 'eval':
        eval_command(args)
    else:
        self_test()


if __name__ == '__main__':
    main()

