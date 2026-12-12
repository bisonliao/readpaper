#!/usr/bin/env python3
"""独立、单文件的 CAN 像素 CRR：训练、评测、断点恢复和数值自测。

快速使用（在项目根目录运行；任意 cwd 的产物都写到项目 runs/）：
    python clean/crr_can.py train
    python clean/crr_can.py train --critic-type scalar  # 保留标量MSE消融
    python clean/crr_can.py train --beta 0.003 --component-min-std 0.03 \
        --mixture-entropy-coef 0.01
    python clean/crr_can.py train --weight-type bc    # 同网络监督对照
    python clean/crr_can.py train --resume runs/<run>/checkpoints/last.pt
    python clean/crr_can.py eval --checkpoint runs/<run>/checkpoints/best.pt
    python clean/crr_can.py self-test

无界面环境建议在命令前设置 MUJOCO_GL=egl NUMBA_DISABLE_JIT=1；GUI 评测
不要设置 MUJOCO_GL=egl。评测支持 --gui 或 --video-path（互斥）。
训练 --steps 是目标总更新数，不是恢复后额外步数；resume 限定相同数据和
训练超参数，复用原 run。改变 device 可行，但不保证跨硬件逐位复现。
只保留 best.pt / last.pt；训练 --no-evaluation 时 best 是未评测回退副本。
本脚本的 .pt 保存一份冻结骨干，可独立评测，不兼容 .d3；标准化和环境配置
也在 checkpoint 内，不需要原 HDF5 即可评测。只能加载可信的 .pt。

算法依据：clean/CRR.pdf，Wang et al., CRR, NeurIPS 2020，公式 (1)--(4)、
Algorithm 1、第 5 页 CWP 和§4.2。D3RL只用于交叉检查局部公式，不决定默认。
默认「5分量GMM + 4个残差块MLP + exp权重 + 定期hard target + 无分量噪声CWP」。
默认采用论文引用的D4PG categorical distributional critic；可用
--critic-type scalar保留标量MSE消融。按用户选定范围仍采用冻结ImageNet特征；
论文训练视觉骨干，并在需要历史的任务中使用LSTM，因此不宣称完整复现。

与论文/库实现的明确选择：
  1. 默认critic为51 atoms、support[0,1]的categorical分布；actor advantage和
     CWP只读取期望Q。scalar分支继续使用MSE，默认权重为exp/mean。
  2. 按Algorithm 1使用hard target；正文未给出CAN的N，默认100是工程配置。
  3. 一步更新先actor后critic；权重/target均detach，无Q梯度进入actor。
  4. 按§4.2使用5分量GMM；分量均值tanh、std限幅、环境动作clip为工程选择。
     不对整个GMM做tanh变换，边界+/-1示范有有限的混合高斯似然。
  5. 评测关闭分量内高斯噪声，仍采样混合分量，再按softmax(Q/T)做CWP。
  6. --policy-family gaussian --mlp-type plain等仅供消融，不是默认方案。
  7. hidden=1024、4个残差块取自图3/§4.2；pre-norm块布局、学习率、候选数、
     目标间隔具体值为工程选择，不能伪称来自缺失的补充材料。
  8. 当前CAN稳定化实验默认beta=0.003、GMM分量std下限0.03、mixing熵系数
     0.01。熵项不是论文CRR原始目标；设--mixture-entropy-coef 0可关闭。
     调整旨在减少权重退化为1和分量过早塌缩，并不保证提高成功率。旧checkpoint
     缺少这些字段时，仍使用原std范围exp(-5)～exp(2)和零熵正则。
  9. categorical critic默认51 atoms、support[0,1]，与CAN“只在成功终止时奖励1”
     的折扣回报范围一致。Bellman target用线性categorical projection和交叉熵；
     advantage/CWP只读取分布期望。--critic-type scalar保留原标量Q/MSE路径。
     固定support超出任务Bellman范围时直接报错，不静默截断任务奖励定义。
 10. 新checkpoint格式为v3，与已有v2明确隔离；新版脚本拒绝v2，不做迁移。

外部依赖：torch、numpy；真实像素需要 torchvision、h5py、robomimic/robosuite；
TensorBoard 使用 tensorboardX，视频使用 imageio/ffmpeg。self-test 只需 torch/numpy。
官方 ResNet 源码仍由 torchvision 定义；算法、融合/数据/环境/日志代码在本文件
直接展开，无项目文件导入、算法继承、工厂注册或回调式训练循环。

已知评测结果（best.pt，均使用50个独立seed进行闭环评测）：
  - scalar critic：success_rate = 0.96
  - categorical distributional critic：success_rate = 0.88

本次实验中，scalar critic 比 distributional critic 高8个百分点。50个独立seed
比训练期间每次10局的评测更有参考价值，但这仍是各自单次训练所得best.pt的
结果，不能据此证明scalar critic在其他随机种子、数据集或任务上普遍更优。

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
FEATURE_DIM = 1033  # 512 * 两个相机 + 3位置 + 4四元数 + 2夹爪位置
FORMAT = 'clean-crr-can-v3'
WEIGHTS = 'ResNet18_Weights.IMAGENET1K_V1'


# -------------------- 随机性、序列化与通用数值检查 --------------------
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
        # CPU self-test 不应仅因机器有 GPU 就初始化 CUDA、抢占训练显存。
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] and torch.cuda.is_initialized():
        if len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA 设备数量改变，无法精确恢复随机序列')
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


@contextmanager
def isolated_rng():
    """评测/诊断消耗随机数，但不能改变后续训练 minibatch 或策略采样。"""
    state = rng_state()
    try:
        yield
    finally:
        restore_rng(state)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.tmp')
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_torch_save(path, value):
    """只用一个临时文件替换目标；出错不删除原来有效 checkpoint。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.tmp')
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path):
    # 本脚本 checkpoint 含 Python/NumPy RNG，需要 weights_only=False。
    # pickle 可执行代码，仅加载自己生成、可信来源的文件。
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    actual = checkpoint.get('format')
    if actual != FORMAT:
        raise ValueError(
            f'checkpoint格式为{actual!r}，当前只接受{FORMAT!r}；'
            'v2与v3按设计隔离，请使用对应版本脚本评测旧模型'
        )
    return checkpoint


def require_finite(value, name):
    if not torch.isfinite(value).all():
        raise FloatingPointError(f'{name} 存在 NaN/Inf，停止运行')


def gradient_norm(module):
    grads = [p.grad.detach() for p in module.parameters() if p.grad is not None]
    for grad in grads:
        require_finite(grad, 'gradient')
    if not grads:
        return 0.0
    return float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())


# -------------------- 官方冻结视觉；训练特征只缓存到 RAM --------------------
def make_visual(device, pretrained):
    """只从 torchvision 构造 ResNet，不手写残差块；eval 时不请求下载。"""
    from torchvision.models import ResNet18_Weights, resnet18
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights if pretrained else None)
    model.fc = nn.Identity()  # 保留官方全局平均池化，输出 [B,512]
    model.requires_grad_(False)
    model.eval()
    return model.to(device), weights.transforms()


@torch.no_grad()
def encode_images(visual, transform, images, proprio, device):
    features = []
    for image in images:
        # 文件存 NHWC，环境也转换成 NHWC；统一在这里转 BCHW。
        image = np.asarray(image)
        if image.ndim == 3:
            image = image[None]
        if image.dtype != np.uint8 or image.shape[-1] != 3:
            raise ValueError('输入必须是 NHWC uint8 RGB，不可重复除以255')
        tensor = torch.as_tensor(
            np.ascontiguousarray(image.transpose(0, 3, 1, 2)), device=device
        )
        features.append(visual(transform(tensor)))
    p = torch.as_tensor(proprio, dtype=torch.float32, device=device)
    if p.ndim == 1:
        p = p[None]
    return torch.cat([*features, p], dim=-1).cpu().numpy().astype(np.float32)


def names_in(file, split):
    return [v.decode() if isinstance(v, bytes) else str(v)
            for v in file[f'mask/{split}'][()]]


def dataset_identity(path):
    """低开销恢复检查：路径、大小、mtime 及 train/valid 名单指纹。"""
    import h5py
    path = Path(path).expanduser().resolve()
    stat = path.stat()
    with h5py.File(path, 'r') as file:
        groups = {k: names_in(file, k) for k in ('train', 'valid')}
        if set(groups['train']) & set(groups['valid']):
            raise ValueError('train/valid 示范名单重叠')
    digest = hashlib.sha256(json.dumps(groups, sort_keys=True).encode()).hexdigest()
    return {'path': str(path), 'size': stat.st_size,
            'mtime_ns': stat.st_mtime_ns, 'split_sha256': digest}


def cache_dataset(path, split, visual, transform, device, batch_size=64):
    """逐 episode 分块读图，缓存 float32 特征，不缓存放大后的图像。

    显式 next_indices 防止跨示范。终止 transition 使用自身索引作占位，
    sampler 会将 next_obs 置零，TD target 再由 (1-done) 屏蔽。
    """
    import h5py
    observations, actions, rewards, dones, next_indices = [], [], [], [], []
    offset = 0
    with h5py.File(path, 'r') as file:
        env_meta = json.loads(file['data'].attrs['env_args'])
        if env_meta['env_name'] != 'PickPlaceCan':
            raise ValueError('本脚本限定 PickPlaceCan，不按文件名猜测任务')
        names = names_in(file, split)
        if not names:
            raise ValueError(f'mask/{split} 为空')
        for number, name in enumerate(names):
            demo = file[f'data/{name}']
            terminal = np.flatnonzero(demo['dones'][()])
            if not len(terminal):
                raise ValueError(f'{name} 没有 terminal')
            count = int(terminal[0]) + 1
            r = np.asarray(demo['rewards'][:count], dtype=np.float32).reshape(-1)
            if not (np.all(r[:-1] == 0) and r[-1] == 1):
                raise ValueError(f'{name} 非成功稀疏示范，不能据 dones 杜撰奖励')
            act = np.asarray(demo['actions'][:count], dtype=np.float32)
            if act.shape != (count, 7) or not np.isfinite(act).all():
                raise ValueError(f'{name} 动作维度/有限值错误')
            if np.abs(act).max() > 1.0001:
                raise ValueError(f'{name} 动作超出[-1,1]')
            encoded = []
            obs = demo['obs']
            for start in range(0, count, batch_size):
                stop = min(start + batch_size, count)
                images = [obs[k][start:stop] for k in CAMERAS]
                p = np.concatenate([obs[k][start:stop] for k in PROPRIO], axis=-1)
                encoded.append(encode_images(visual, transform, images, p, device))
            observations.append(np.concatenate(encoded))
            actions.append(act)
            rewards.append(r[:, None])
            done = np.zeros((count, 1), dtype=np.float32)
            done[-1] = 1
            dones.append(done)
            nxt = np.arange(offset + 1, offset + count + 1)
            nxt[-1] = offset + count - 1
            next_indices.append(nxt)
            offset += count
            if number % 20 == 0 or number == len(names) - 1:
                print(f'缓存 {split}: {number + 1}/{len(names)} 条示范', flush=True)
    data = {'obs': np.concatenate(observations), 'actions': np.concatenate(actions),
            'rewards': np.concatenate(rewards), 'dones': np.concatenate(dones),
            'next_indices': np.concatenate(next_indices)}
    if not np.isfinite(data['obs']).all():
        raise ValueError('视觉特征存在 NaN/Inf')
    return data, env_meta


def fit_scaler(data):
    # float64 累计统计，保存为 float32；只允许传 train cache。
    mean = data['obs'].mean(axis=0, dtype=np.float64).astype(np.float32)
    std = data['obs'].std(axis=0, dtype=np.float64).astype(np.float32)
    return {'mean': mean, 'std': std, 'eps': 1e-3}


def normalize(obs, scaler, device):
    x = torch.as_tensor(obs, dtype=torch.float32, device=device)
    mean = torch.as_tensor(scaler['mean'], device=device)
    std = torch.as_tensor(scaler['std'], device=device)
    return (x - mean) / (std + scaler['eps'])


def batch_from_indices(data, indices, scaler, device):
    obs = normalize(data['obs'][indices], scaler, device)
    nxt = data['obs'][data['next_indices'][indices]].copy()
    nxt[data['dones'][indices, 0] == 1] = 0
    return (obs,
            torch.as_tensor(data['actions'][indices], device=device),
            torch.as_tensor(data['rewards'][indices], device=device),
            normalize(nxt, scaler, device),
            torch.as_tensor(data['dones'][indices], device=device))


# -------------------- 最小网络；所有公式直接可见 --------------------
class ResidualBlock(nn.Module):
    """论文图3的残差MLP思想：归一化、非线性、同宽线性、残差捷径。

    这里明确采用 pre-norm 两层残差块；正文没有完整逐层代码，因此不把此
    工程定义宣称为作者代码的逐行复刻。LayerNorm不依赖batch运行统计。
    """
    def __init__(self, hidden):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden),
        )

    def forward(self, x):
        return x + self.layers(x)


def mlp(input_dim, hidden, kind='plain', blocks=4):
    if kind == 'plain':
        return nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(),
                             nn.Linear(hidden, hidden), nn.ReLU())
    return nn.Sequential(
        nn.Linear(input_dim, hidden),
        *[ResidualBlock(hidden) for _ in range(blocks)],
        nn.LayerNorm(hidden), nn.ReLU(),
    )


class Actor(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden=256, policy_family='gaussian',
                 components=5, mlp_type='plain', residual_blocks=4,
                 component_min_std=math.exp(-5), component_max_std=math.exp(2)):
        super().__init__()
        self.body = mlp(obs_dim, hidden, mlp_type, residual_blocks)
        self.policy_family = policy_family
        self.action_dim = action_dim
        self.components = components if policy_family == 'gmm' else 1
        if not (math.isfinite(component_min_std) and
                math.isfinite(component_max_std) and
                0 < component_min_std < component_max_std):
            raise ValueError('GMM component std范围必须有限且0 < min < max')
        self.component_min_logstd = math.log(component_min_std)
        self.component_max_logstd = math.log(component_max_std)
        self.mu = nn.Linear(hidden, action_dim * self.components)
        self.logstd = nn.Linear(hidden, action_dim * self.components)
        if policy_family == 'gmm':
            self.logits = nn.Linear(hidden, self.components)

    def forward(self, obs):
        h = self.body(obs)
        if self.policy_family == 'gaussian':
            return Normal(self.mu(h).tanh(), self.logstd(h).clamp(-20, 2).exp())
        # 正文§4.2：5分量高斯混合，按整个7维动作选择一个分量，不是每维
        # 独立选分量。log_prob通过MixtureSameFamily使用logsumexp稳定计算。
        # 分量均值tanh、可配置std范围和环境动作clip为明确的工程选择；
        # 不是对GMM整体做tanh，也不在似然中使用不存在的tanh Jacobian。
        means = self.mu(h).reshape(-1, self.components, self.action_dim).tanh()
        std = self.logstd(h).reshape_as(means).clamp(
            self.component_min_logstd, self.component_max_logstd
        ).exp()
        return MixtureSameFamily(Categorical(logits=self.logits(h)),
                                 Independent(Normal(means, std), 1))


class ScalarCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden=256, mlp_type='plain',
                 residual_blocks=4):
        super().__init__()
        self.body = mlp(obs_dim + action_dim, hidden, mlp_type, residual_blocks)
        self.value = nn.Linear(hidden, 1)

    def forward(self, obs, action):
        return self.value(self.body(torch.cat([obs, action], dim=-1)))

    def expected_q(self, obs, action):
        return self(obs, action)


class CategoricalCritic(nn.Module):
    """D4PG/C51风格的离散回报分布；actor只读取其期望值。

    输出不是动作分类，而是在固定return support上的categorical logits。
    atoms注册为buffer，随checkpoint保存/迁移device，不进入optimizer。
    """
    def __init__(self, obs_dim, action_dim, hidden=256, mlp_type='plain',
                 residual_blocks=4, num_atoms=51, v_min=0., v_max=1.):
        super().__init__()
        if num_atoms < 2 or not (math.isfinite(v_min) and math.isfinite(v_max)
                                 and v_min < v_max):
            raise ValueError('categorical critic要求atoms>=2且有限v_min<v_max')
        self.body = mlp(obs_dim + action_dim, hidden, mlp_type, residual_blocks)
        self.logits = nn.Linear(hidden, num_atoms)
        self.register_buffer('atoms', torch.linspace(v_min, v_max, num_atoms))

    def forward(self, obs, action):
        return self.logits(self.body(torch.cat([obs, action], dim=-1)))

    def probabilities(self, obs, action):
        return self(obs, action).softmax(-1)

    def expected_q(self, obs, action):
        return (self.probabilities(obs, action) * self.atoms).sum(-1, keepdim=True)


def expected_q(critic, obs, action):
    """统一scalar/distributional接口；callable fallback仅供self-test手算。"""
    if hasattr(critic, 'expected_q'):
        return critic.expected_q(obs, action)
    return critic(obs, action)


@torch.no_grad()
def sample_actions(actor, obs, count, component_noise=True):
    """[B,D] -> [B,N,A]；外部动作范围固定[-1,1]。"""
    distribution = actor(obs)
    if not component_noise:
        if isinstance(distribution, MixtureSameFamily):
            # 论文强调评测关闭分量内部噪声，仍按mixing probabilities选分量。
            # 不能用所有分量均值的加权平均，它可能落在两个不同动作模式之间。
            indices = distribution.mixture_distribution.sample((count,)).transpose(0, 1)
            means = distribution.component_distribution.base_dist.loc
            return means.gather(1, indices[..., None].expand(-1, -1, means.shape[-1]))
        return distribution.mean[:, None, :].expand(-1, count, -1)
    return distribution.sample((count,)).transpose(0, 1).clamp(-1, 1)


def joint_log_prob(distribution, actions):
    if isinstance(distribution, MixtureSameFamily):
        return distribution.log_prob(actions)[:, None]
    return distribution.log_prob(actions).sum(-1, keepdim=True)


def q_candidates(critic, obs, actions):
    batch, count, action_dim = actions.shape
    repeated = obs[:, None, :].expand(-1, count, -1).reshape(batch * count, -1)
    return expected_q(
        critic, repeated, actions.reshape(-1, action_dim)
    ).reshape(batch, count)


@torch.no_grad()
def estimate_advantage(actor, critic, obs, demo_actions, count, kind,
                       candidates=None):
    # 可传入固定候选动作，以便逐项数值对照 D3RL，避免 RNG 差异掩盖公式。
    if candidates is None:
        candidates = sample_actions(actor, obs, count)
    values = q_candidates(critic, obs, candidates)
    baseline = values.mean(1) if kind == 'mean' else values.max(1).values
    return expected_q(critic, obs, demo_actions) - baseline[:, None]


def advantage_weights(advantage, kind, beta, max_weight):
    advantage = advantage.detach()
    if kind == 'bc':
        return torch.ones_like(advantage)
    if kind == 'binary':
        return (advantage > 0).float()
    # 数学上等价 min(exp(A/beta),max_weight)，先 clip log 避免 exp 溢出。
    return (advantage / beta).clamp(max=math.log(max_weight)).exp()


@torch.no_grad()
def td_target(target_actor, target_critic, rewards, next_obs, dones, gamma,
              next_actions=None):
    if next_actions is None:
        next_actions = sample_actions(target_actor, next_obs, 1)[:, 0]
    return rewards + gamma * (1 - dones) * expected_q(
        target_critic, next_obs, next_actions
    )


@torch.no_grad()
def categorical_projection(next_probabilities, rewards, dones, gamma, atoms):
    """把 r + gamma*(1-done)*Z' 线性投影回固定support。

    next_probabilities: [B,N]；rewards/dones: [B,1]；atoms: [N]。
    当投影位置恰好命中atom（lower==upper）时必须把全部质量写入该bin；
    常见的(lower/upper差值)公式若不单独处理，会错误丢失这部分概率。
    """
    if next_probabilities.ndim != 2 or atoms.ndim != 1:
        raise ValueError('categorical projection形状错误')
    if next_probabilities.shape[1] != len(atoms):
        raise ValueError('概率和atoms数量不一致')
    v_min, v_max = atoms[0], atoms[-1]
    delta = (v_max - v_min) / (len(atoms) - 1)
    transformed = rewards + gamma * (1 - dones) * atoms[None, :]
    outside = (transformed < v_min) | (transformed > v_max)
    clipped = transformed.clamp(v_min, v_max)
    positions = (clipped - v_min) / delta
    lower = positions.floor().long().clamp(0, len(atoms) - 1)
    upper = positions.ceil().long().clamp(0, len(atoms) - 1)
    same = lower == upper
    lower_mass = next_probabilities * (upper.float() - positions)
    upper_mass = next_probabilities * (positions - lower.float())
    lower_mass = torch.where(same, next_probabilities, lower_mass)
    upper_mass = torch.where(same, torch.zeros_like(upper_mass), upper_mass)
    projected = torch.zeros_like(next_probabilities)
    projected.scatter_add_(1, lower, lower_mass)
    projected.scatter_add_(1, upper, upper_mass)
    # 浮点误差只做规范化；若投影逻辑丢质量，下面的finite/sum测试会失败。
    projected = projected.clamp_min(0)
    projected /= projected.sum(1, keepdim=True).clamp_min(1e-12)
    clipped_mass = (next_probabilities * outside.float()).sum(1).mean()
    return projected, clipped_mass


@torch.no_grad()
def sync_target(target, online, tau=1.0):
    for target_param, param in zip(target.parameters(), online.parameters()):
        if tau == 1:
            target_param.copy_(param)
        else:
            target_param.mul_(1 - tau).add_(param, alpha=tau)
    for target_buffer, buffer in zip(target.buffers(), online.buffers()):
        target_buffer.copy_(buffer)


def make_agent(config, device):
    actor = Actor(
        config['obs_dim'], config['action_dim'], config['hidden'],
        config.get('policy_family', 'gaussian'), config.get('mixture_components', 5),
        config.get('mlp_type', 'plain'), config.get('residual_blocks', 4),
        # 不用新CLI默认值填充旧checkpoint，避免修改旧模型的概率定义。
        config.get('component_min_std', math.exp(-5)),
        config.get('component_max_std', math.exp(2)),
    ).to(device)
    if config['critic_type'] == 'categorical':
        critic = CategoricalCritic(
            config['obs_dim'], config['action_dim'], config['hidden'],
            config.get('mlp_type', 'plain'), config.get('residual_blocks', 4),
            config['num_atoms'], config['v_min'], config['v_max'],
        ).to(device)
    else:
        critic = ScalarCritic(
            config['obs_dim'], config['action_dim'], config['hidden'],
            config.get('mlp_type', 'plain'), config.get('residual_blocks', 4)
        ).to(device)
    # deepcopy 同步全部初始参数；目标网络从不进入 optimizer，也不需要梯度。
    target_actor = copy.deepcopy(actor).requires_grad_(False).eval()
    target_critic = copy.deepcopy(critic).requires_grad_(False).eval()
    return {'actor': actor, 'critic': critic, 'target_actor': target_actor,
            'target_critic': target_critic,
            'actor_optim': torch.optim.Adam(actor.parameters(), lr=config['actor_lr']),
            'critic_optim': torch.optim.Adam(critic.parameters(), lr=config['critic_lr'])}


def actor_objective(distribution, actions, weights, entropy_coef):
    """优势权重只作用于示范回归；熵项是各状态mixing概率的未加权平均。

    H=-sum_k p_k log p_k，最大log(K)，只涉及混合分量概率，不是高斯微分熵。
    最小化 L = -E[w log pi(a|s)] - lambda H；正lambda鼓励避免单分量塌缩。
    该正则不保证不同分量均值彼此分离，仍须用闭环和分量统计判断效果。
    """
    regression = -(weights.detach() * joint_log_prob(distribution, actions)).mean()
    if isinstance(distribution, MixtureSameFamily):
        entropy = distribution.mixture_distribution.entropy().mean()
    else:
        entropy = regression.new_zeros(())
    bonus = entropy_coef * entropy
    return regression - bonus, regression, entropy, bonus


def update(agent, batch, config, step):
    """按论文Algorithm 1：先actor优势加权回归，再critic TD，最后同步target。"""
    obs, actions, rewards, next_obs, dones = batch
    actor, critic = agent['actor'], agent['critic']
    advantage = estimate_advantage(actor, critic, obs, actions,
                                  config['advantage_samples'], config['advantage_type'])
    weights = advantage_weights(advantage, config['weight_type'],
                                config['beta'], config['max_weight'])
    distribution = actor(obs)
    actor_loss, regression, mixture_entropy, entropy_bonus = actor_objective(
        distribution, actions, weights, config.get('mixture_entropy_coef', 0.0)
    )
    require_finite(actor_loss, 'actor_loss')
    agent['actor_optim'].zero_grad(set_to_none=True)
    actor_loss.backward()
    actor_grad = gradient_norm(actor)
    agent['actor_optim'].step()

    if config['critic_type'] == 'categorical':
        with torch.no_grad():
            next_action = sample_actions(
                agent['target_actor'], next_obs, 1
            )[:, 0]
            next_probs = agent['target_critic'].probabilities(
                next_obs, next_action
            )
            target_probs, clipped_mass = categorical_projection(
                next_probs, rewards, dones, config['gamma'],
                agent['target_critic'].atoms,
            )
        logits = critic(obs, actions)
        log_probs = logits.log_softmax(-1)
        critic_loss = -(target_probs * log_probs).sum(-1).mean()
        probabilities = logits.softmax(-1)
        q = (probabilities * critic.atoms).sum(-1, keepdim=True)
        target = (
            target_probs * agent['target_critic'].atoms
        ).sum(-1, keepdim=True)
    else:
        target = td_target(
            agent['target_actor'], agent['target_critic'], rewards,
            next_obs, dones, config['gamma']
        )
        q = expected_q(critic, obs, actions)
        critic_loss = (q - target).square().mean()
        probabilities = target_probs = None
        clipped_mass = q.new_zeros(())
    require_finite(critic_loss, 'critic_loss')
    agent['critic_optim'].zero_grad(set_to_none=True)
    critic_loss.backward()
    critic_grad = gradient_norm(critic)
    agent['critic_optim'].step()

    # step是0起始索引，完成N次更新后才hard copy；不是第一次更新就复制。
    if config['target_update'] == 'soft' or (step + 1) % config['target_interval'] == 0:
        tau = config['tau'] if config['target_update'] == 'soft' else 1.0
        sync_target(agent['target_actor'], actor, tau)
        sync_target(agent['target_critic'], critic, tau)
    for module in (actor, critic):
        for p in module.parameters():
            require_finite(p, 'updated parameter')
    with torch.no_grad():
        raw = distribution.sample()
        ess = weights.sum().square() / weights.square().sum().clamp_min(1e-12)
        metrics = {
            'actor_loss': actor_loss.item(), 'critic_loss': critic_loss.item(),
            'actor_regression_loss': regression.item(),
            'mixture_entropy_bonus': entropy_bonus.item(),
            'q_mean': q.mean().item(), 'q_std': q.std(unbiased=False).item(),
            'td_target_mean': target.mean().item(),
            'td_abs_error': (q - target).abs().mean().item(),
            'advantage_mean': advantage.mean().item(),
            'advantage_std': advantage.std(unbiased=False).item(),
            'weight_mean': weights.mean().item(),
            'weight_std': weights.std(unbiased=False).item(),
            'weight_max': weights.max().item(),
            'weight_cap_fraction': (
                (advantage / config['beta'] >= math.log(config['max_weight']))
                .float().mean().item() if config['weight_type'] == 'exp' else 0.0
            ),
            'weight_zero_fraction': (weights == 0).float().mean().item(),
            # ESS=0 表示本批权重全0，binary过滤可能出现这种情况，不自动切BC。
            'weight_ess': ess.item(), 'policy_std': distribution.stddev.mean().item(),
            'action_clip_fraction': (raw.abs() > 1).float().mean().item(),
            'actor_grad_norm': actor_grad, 'critic_grad_norm': critic_grad,
        }
        if config['critic_type'] == 'categorical':
            critic_entropy = -(
                probabilities * probabilities.clamp_min(1e-30).log()
            ).sum(-1)
            target_entropy = -(
                target_probs * target_probs.clamp_min(1e-30).log()
            ).sum(-1)
            metrics.update({
                'critic_cross_entropy': critic_loss.item(),
                'critic_distribution_entropy': critic_entropy.mean().item(),
                'target_distribution_entropy': target_entropy.mean().item(),
                'critic_left_edge_mass': probabilities[:, 0].mean().item(),
                'critic_right_edge_mass': probabilities[:, -1].mean().item(),
                'target_left_edge_mass': target_probs[:, 0].mean().item(),
                'target_right_edge_mass': target_probs[:, -1].mean().item(),
                'target_projection_clipped_mass': clipped_mass.item(),
            })
        else:
            metrics['critic_mse'] = critic_loss.item()
        if isinstance(distribution, MixtureSameFamily):
            mixing = distribution.mixture_distribution
            component_std = distribution.component_distribution.base_dist.scale
            metrics['mixture_entropy'] = mixture_entropy.item()
            metrics['mixture_effective_components'] = mixing.entropy().exp().mean().item()
            metrics['mixture_top_probability'] = mixing.probs.max(-1).values.mean().item()
            metrics['component_std'] = component_std.mean().item()
            metrics['component_std_min'] = component_std.min().item()
            metrics['component_std_max'] = component_std.max().item()
        return metrics


@torch.no_grad()
def cwp_probabilities(values, temperature):
    return torch.softmax(values / temperature, dim=1)


@torch.no_grad()
def choose_action(agent, obs, mode, count, temperature, component_noise=False):
    actor = agent['actor']
    if mode == 'mean':
        # mean仅用于显式消融，不是论文的GMM component-mean sampling。
        return actor(obs).mean.clamp(-1, 1)
    actions = sample_actions(actor, obs, 1 if mode == 'sample' else count,
                             component_noise)
    if mode == 'sample':
        return actions[:, 0]
    values = q_candidates(agent['critic'], obs, actions)
    probs = cwp_probabilities(values, temperature)
    index = torch.multinomial(probs, 1)
    return actions[torch.arange(len(obs), device=obs.device), index[:, 0]]


# -------------------- 环境和离线诊断，不用训练环境采集新数据 --------------------
def create_env(env_meta, gui=False, seed=1000):
    from robomimic.utils import obs_utils, env_utils
    # robomimic 根据 modality 映射做 MuJoCo 图像竖直翻转，必须与 HDF5 转换一致。
    obs_utils.initialize_obs_modality_mapping_from_dict(
        {'rgb': list(CAMERAS), 'low_dim': list(PROPRIO)}
    )
    meta = copy.deepcopy(env_meta)
    meta['env_kwargs'].update(camera_names=['agentview', 'robot0_eye_in_hand'],
                              camera_heights=84, camera_widths=84,
                              camera_depths=False, seed=seed)
    return env_utils.create_env_from_metadata(
        env_meta=meta, render=gui, render_offscreen=True, use_image_obs=True
    )


def features_from_env(obs, visual, transform, device):
    return encode_images(visual, transform, [obs[k] for k in CAMERAS],
                         np.concatenate([obs[k] for k in PROPRIO]), device)


def close_env(env):
    underlying = getattr(env, 'env', env)
    if hasattr(underlying, 'close'):
        underlying.close()


def evaluate(agent, visual, transform, scaler, env_meta, config, device,
             episodes, seed, gui=False, video_path=None):
    """固定相同初始 seed，对不同 checkpoint 做可比评测；训练 RNG 不变。"""
    outcomes = []
    writer = None
    with isolated_rng():
        env = None
        try:
            if video_path is not None:
                import imageio.v2 as imageio
                video_path = Path(video_path).expanduser().resolve()
                video_path.parent.mkdir(parents=True, exist_ok=True)
                writer = imageio.get_writer(str(video_path), fps=20,
                                           codec='libx264', macro_block_size=None)
            for episode in range(episodes):
                seed_everything(seed + episode)
                # robosuite 1.5 使用自身 default_rng，而非 np.random 全局RNG。
                # 每局在构造时传seed，使对象摆放/机器人初始化也真正可复现。
                if env is not None:
                    close_env(env)
                    env = None
                env = create_env(env_meta, gui, seed + episode)
                obs = env.reset()
                total = 0.0
                success = False
                for step in range(config['horizon']):
                    features = features_from_env(obs, visual, transform, device)
                    x = normalize(features, scaler, device)
                    action = choose_action(agent, x, config['eval_mode'],
                                           config['cwp_samples'],
                                           config['cwp_temperature'],
                                           config.get('eval_component_noise', False))[0]
                    obs, _, _, _ = env.step(action.cpu().numpy())
                    success = bool(env.is_success()['task'])
                    total += float(success)
                    if gui:
                        env.render(mode='human')
                    if writer is not None:
                        writer.append_data(obs[CAMERAS[0]])
                    if success:
                        break
                result = {'seed': seed + episode, 'success': success,
                          'steps': step + 1, 'return': total}
                outcomes.append(result)
                print(f'Episode {episode + 1}/{episodes}: {result}', flush=True)
        finally:
            if writer is not None:
                writer.close()
            if env is not None:
                close_env(env)
    return {'success_rate': float(np.mean([o['success'] for o in outcomes])),
            'mean_return': float(np.mean([o['return'] for o in outcomes])),
            'mean_length': float(np.mean([o['steps'] for o in outcomes])),
            'episodes': outcomes}


@torch.no_grad()
def diagnose(agent, data, scaler, device):
    # 固定最多256个均匀索引，不改变训练随机采样序列。不把 MSE 当作成功率。
    ids = np.linspace(0, len(data['obs']) - 1, min(256, len(data['obs'])), dtype=int)
    x = normalize(data['obs'][ids], scaler, device)
    actions = torch.as_tensor(data['actions'][ids], device=device)
    distribution = agent['actor'](x)
    mse = (distribution.mean - actions).square().mean(0)
    result = {'action_nll': -joint_log_prob(distribution, actions).mean().item(),
              'action_mse': mse.mean().item()}
    result.update({f'action_mse_dim{i}': v for i, v in enumerate(mse.tolist())})
    shuffled = x.clone()
    shuffled[:, :1024] = shuffled.flip(0)[:, :1024]
    q = expected_q(agent['critic'], x, actions)
    result['q_visual_shuffle_delta'] = (
        expected_q(agent['critic'], shuffled, actions) - q
    ).abs().mean().item()
    return result


# -------------------- best/last、完整状态恢复、TB --------------------
def agent_state(agent):
    return {name: module.state_dict() for name, module in agent.items()}


def restore_agent(agent, state):
    for name, module in agent.items():
        module.load_state_dict(state[name])


def make_payload(agent, visual, scaler, config, env_meta, identity, run_dir,
                 step, sums, count, best_score, history, status):
    return {
        'format': FORMAT, 'config': config, 'agent': agent_state(agent),
        'visual': visual.state_dict(), 'scaler': scaler, 'env_meta': env_meta,
        'dataset_identity': identity, 'run_dir': str(run_dir), 'step': step,
        'epoch': step // config['steps_per_epoch'],
        'epoch_metric_sums': dict(sums), 'epoch_metric_count': count,
        'best_score': best_score, 'evaluation_history': history,
        'rng': rng_state(), 'status': status,
    }


class Artifacts:
    def __init__(self, directory, config, enable_tb, resume_step=None):
        self.directory = Path(directory)
        self.checkpoints = self.directory / 'checkpoints'
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        self.writer = None
        if enable_tb:
            from tensorboardX import SummaryWriter
            kwargs = {} if resume_step is None else {'purge_step': resume_step + 1}
            # tensorboardX 默认文件名只有秒级时间，快速恢复可能覆盖同名event。
            self.writer = SummaryWriter(
                logdir=str(self.directory),
                filename_suffix=f'.pid{os.getpid()}.{time.time_ns()}', **kwargs
            )
            self.writer.add_text('offline/configuration',
                                 json.dumps(config, ensure_ascii=False, indent=2),
                                 resume_step or 0)
            self.writer.add_text('offline/regularization', json.dumps({
                'beta': config.get('beta'),
                'weight_type': config.get('weight_type'),
                'max_weight': config.get('max_weight'),
                'component_min_std': config.get('component_min_std', math.exp(-5)),
                'component_max_std': config.get('component_max_std', math.exp(2)),
                'mixture_entropy_coef': config.get('mixture_entropy_coef', 0.0),
                'actor_objective': 'weighted_NLL - mixture_entropy_coef * H(mixing)',
                'entropy_scope': 'mean per-state categorical entropy, not Gaussian entropy',
                'critic': 'scalar Q, MSE',
                'visual_backbone': 'frozen torchvision ImageNet ResNet18',
            }, ensure_ascii=False, indent=2), resume_step or 0)
            self.writer.add_text('offline/critic', json.dumps({
                'critic_type': config.get('critic_type'),
                'num_atoms': config.get('num_atoms'),
                'support': [config.get('v_min'), config.get('v_max')],
                'scalar_loss': 'mean squared Bellman error',
                'categorical_loss': 'cross entropy after linear Bellman projection',
                'actor_advantage_and_cwp': 'expected return of critic distribution',
                'support_policy': 'fail if dataset Bellman range exceeds support',
            }, ensure_ascii=False, indent=2), resume_step or 0)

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
            # 没有评测时也保留两份，但元数据不能伪称这个副本为评测最优。
            atomic_torch_save(self.checkpoints / 'best.pt', payload)

    def close(self):
        if self.writer is not None:
            self.writer.close()


def config_from_args(args):
    fields = ('steps_per_epoch', 'batch_size', 'hidden', 'actor_lr', 'critic_lr',
              'gamma', 'weight_type', 'advantage_type', 'beta', 'max_weight',
              'advantage_samples', 'cwp_samples', 'cwp_temperature',
              'eval_mode', 'target_update', 'target_interval', 'tau',
              'eval_episodes', 'eval_seed', 'horizon', 'seed', 'threads',
              'policy_family', 'mixture_components', 'mlp_type', 'residual_blocks',
              'eval_component_noise', 'component_min_std', 'component_max_std',
              'mixture_entropy_coef', 'critic_type', 'num_atoms', 'v_min',
              'v_max')
    return {**{field: getattr(args, field) for field in fields},
            'obs_dim': FEATURE_DIM, 'action_dim': 7, 'weights': WEIGHTS}


def resolve_config(config):
    """补齐v3可选字段；v2已在load_checkpoint明确拒绝。"""
    config = dict(config)
    config.setdefault('component_min_std', math.exp(-5))
    config.setdefault('component_max_std', math.exp(2))
    config.setdefault('mixture_entropy_coef', 0.0)
    config.setdefault('critic_type', 'categorical')
    config.setdefault('num_atoms', 51)
    config.setdefault('v_min', 0.0)
    config.setdefault('v_max', 1.0)
    if not (math.isfinite(config['component_min_std']) and
            math.isfinite(config['component_max_std']) and
            0 < config['component_min_std'] < config['component_max_std']):
        raise ValueError('component std必须有限且0 < min < max')
    if not (math.isfinite(config['mixture_entropy_coef']) and
            config['mixture_entropy_coef'] >= 0):
        raise ValueError('mixture entropy系数必须为非负有限值')
    if config.get('policy_family', 'gaussian') != 'gmm' and config['mixture_entropy_coef']:
        raise ValueError('非零mixture entropy正则只适用于GMM，请显式设系数0')
    if config['critic_type'] not in ('categorical', 'scalar'):
        raise ValueError('critic_type必须为categorical或scalar')
    if config['num_atoms'] < 2:
        raise ValueError('num_atoms必须>=2')
    if not (math.isfinite(config['v_min']) and math.isfinite(config['v_max'])
            and config['v_min'] < config['v_max']):
        raise ValueError('critic support必须有限且v_min<v_max')
    return config


def validate_critic_support(data, config, split):
    """固定support不等于reward clipping；任务定义不匹配时立即报错。"""
    if config['critic_type'] != 'categorical':
        return
    rewards, dones = data['rewards'], data['dones']
    lower = rewards + config['gamma'] * (1 - dones) * config['v_min']
    upper = rewards + config['gamma'] * (1 - dones) * config['v_max']
    if lower.min() < config['v_min'] - 1e-6 or (
        upper.max() > config['v_max'] + 1e-6
    ):
        raise ValueError(
            f'{split} Bellman范围[{lower.min()}, {upper.max()}]超出'
            f"[{config['v_min']}, {config['v_max']}]，请显式调整support"
        )


def metadata(config, identity, run_dir, step, best, history, status):
    return {
        'algorithm': 'clean_crr', 'task': 'can-ph-pixel', 'format': FORMAT,
        'run_id': run_dir.name, 'config': config, 'dataset': identity,
        'step': step, 'best_score': best if math.isfinite(best) else None,
        'best_is_evaluated': math.isfinite(best), 'status': status,
        'evaluation_history': history,
        'versions': {'python': platform.python_version(), 'torch': torch.__version__,
                     'numpy': np.__version__},
        'visual': {'weights': WEIGHTS, 'frozen': True, 'feature_cache': 'RAM only',
                   'transform': 'official Resize256/CenterCrop224/ImageNet RGB',
                   'camera_order': list(CAMERAS)},
        'paper_reference': {
            'source': 'clean/CRR.pdf, Algorithm1, Eq1-4, Sec4.2, Fig3',
            'default_policy': '5-component GMM; no within-component eval noise',
            'default_mlp': 'width1024, four explicit pre-norm residual blocks',
            'default_update': 'actor first, critic second; hard target every100',
            'default_critic': 'D4PG categorical, 51 atoms on [0,1]',
            'intentional_variants': ['optional scalar MSE critic',
                                     'frozen ImageNet vision',
                                     'feedforward policy without LSTM'],
            'engineering_choices': ['pre-norm block layout', 'Gaussian parameter bounds',
                                    'CAN hyperparameters not supplied by the PDF',
                                    'optional categorical mixture entropy regularization'],
        },
    }


def train(args):
    device = args.device
    resumed = load_checkpoint(args.resume) if args.resume else None
    if resumed is not None:
        if resumed['status'] == 'failed':
            raise ValueError('failed checkpoint 可能含部分更新，仅用于诊断，不能续训')
        config = resolve_config(resumed['config'])
        # argparse 记录用户显式改动的配置；未指定的默认值不覆盖 checkpoint。
        for key in config:
            if '--' + key.replace('_', '-') in args.explicit_options:
                if hasattr(args, key) and getattr(args, key) != config[key]:
                    raise ValueError(f'resume 不允许改变 {key}')
        data_path = args.dataset or Path(resumed['dataset_identity']['path'])
        run_dir = Path(resumed['run_dir'])
        if not run_dir.is_dir():
            raise ValueError('恢复需要原 run 目录；checkpoint 不是自动的新实验初始化')
        if resumed['step'] >= args.steps:
            raise ValueError('--steps 必须大于已完成更新数（它表示目标总步数）')
    else:
        config = resolve_config(config_from_args(args))
        data_path = args.dataset or DEFAULT_DATA
        stamp = datetime.now().astimezone().strftime('%Y%m%d-%H%M%S')
        run_dir = ROOT / 'runs' / (
            f"clean_crr_can-ph-pixel_{config['critic_type']}_"
            f"{config['weight_type']}_pid{os.getpid()}_{stamp}"
        )
        run_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config['threads'])
    identity = dataset_identity(data_path)
    if resumed and identity != resumed['dataset_identity']:
        raise ValueError('数据身份/分组发生变化，拒绝静默续训')
    seed_everything(config['seed'])
    visual, transform = make_visual(device, pretrained=resumed is None)
    if resumed:
        visual.load_state_dict(resumed['visual'])
    agent = make_agent(config, device)
    if resumed:
        restore_agent(agent, resumed['agent'])
    # 骨干从不被 agent.train() 递归切回 train，优化器中也没有视觉参数。
    train_data, env_meta = cache_dataset(data_path, 'train', visual, transform, device)
    valid_data, _ = cache_dataset(data_path, 'valid', visual, transform, device)
    validate_critic_support(train_data, config, 'train')
    validate_critic_support(valid_data, config, 'valid')
    scaler = resumed['scaler'] if resumed else fit_scaler(train_data)
    step = resumed['step'] if resumed else 0
    sums = resumed['epoch_metric_sums'] if resumed else {}
    count = resumed['epoch_metric_count'] if resumed else 0
    best = resumed['best_score'] if resumed else -math.inf
    history = resumed['evaluation_history'] if resumed else []
    if resumed:
        # 模型构造/特征准备可能耗随机数；准备完成后才恢复训练序列。
        restore_rng(resumed['rng'])
    artifacts = Artifacts(run_dir, config, not args.no_tensorboard,
                          step if resumed else None)
    runtime = {'device': device, 'target_total_steps': args.steps,
               'tensorboard_enabled': not args.no_tensorboard,
               'evaluation_enabled': not args.no_evaluation}
    if artifacts.writer is not None:
        artifacts.writer.add_text(
            'offline/runtime', json.dumps(runtime, ensure_ascii=False, indent=2), step
        )
        artifacts.writer.flush()
    atomic_json(run_dir / 'metadata.json', {
        **metadata(config, identity, run_dir, step, best, history, 'running'),
        'runtime': runtime,
    })
    status = 'failed'
    stop = [False]
    previous_sigint = signal.getsignal(signal.SIGINT)

    def request_stop(signum, frame):
        # Ctrl+C 延迟到完整 optimizer step 结束，避免保存半次更新的状态。
        stop[0] = True

    signal.signal(signal.SIGINT, request_stop)
    print(f'Run: {run_dir}\n训练 transitions: {len(train_data["obs"])}', flush=True)
    try:
        while step < args.steps and not stop[0]:
            ids = np.random.randint(len(train_data['obs']), size=config['batch_size'])
            batch = batch_from_indices(train_data, ids, scaler, device)
            metrics = update(agent, batch, config, step)  # target间隔按0起始计数
            step += 1
            count += 1
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0.0) + value
            if step % config['steps_per_epoch'] == 0 or step == args.steps:
                averaged = {key: value / count for key, value in sums.items()}
                artifacts.scalars('offline', averaged, step)
                with isolated_rng():
                    artifacts.scalars('diagnostics/train',
                                      diagnose(agent, train_data, scaler, device), step)
                    artifacts.scalars('diagnostics/valid',
                                      diagnose(agent, valid_data, scaler, device), step)
                print(f'update={step}: {averaged}', flush=True)
                sums, count = {}, 0
                if not args.no_evaluation:
                    result = evaluate(agent, visual, transform, scaler, env_meta,
                                      config, device, config['eval_episodes'],
                                      config['eval_seed'])
                    score = result['success_rate']
                    history.append({'step': step, **result})
                    artifacts.scalars('offline', {
                        'success_rate': score, 'evaluation': result['mean_return'],
                        'eval_episode_length': result['mean_length'],
                    }, step)
                    payload = make_payload(agent, visual, scaler, config, env_meta,
                                           identity, run_dir, step, sums, count,
                                           best, history, 'running')
                    if artifacts.save_best(payload, score):
                        best = score
                        print(f'New best: {score:.1%} at {step}', flush=True)
                atomic_json(run_dir / 'metadata.json', {
                    **metadata(config, identity, run_dir, step, best, history, 'running'),
                    'runtime': runtime,
                })
        status = 'interrupted' if stop[0] else 'completed'
    finally:
        active_error = sys.exc_info()[0] is not None
        try:
            payload = make_payload(agent, visual, scaler, config, env_meta,
                                   identity, run_dir, step, sums, count,
                                   best, history, status)
            artifacts.save_last(payload)
            atomic_json(run_dir / 'metadata.json', {
                **metadata(config, identity, run_dir, step, best, history, status),
                'runtime': runtime,
            })
        except Exception as error:
            print(f'最终保存失败: {error}', file=sys.stderr)
            if not active_error:
                raise
        finally:
            artifacts.close()
            signal.signal(signal.SIGINT, previous_sigint)
    print(f'{status}: {run_dir / "checkpoints"}', flush=True)


def eval_command(args):
    torch.set_num_threads(args.threads)
    checkpoint = load_checkpoint(args.checkpoint)
    config = resolve_config(checkpoint['config'])
    for name in ('eval_mode', 'cwp_samples', 'cwp_temperature', 'horizon',
                 'eval_component_noise'):
        value = getattr(args, name)
        if value is not None:
            config[name] = value
    visual, transform = make_visual(args.device, pretrained=False)
    visual.load_state_dict(checkpoint['visual'])
    agent = make_agent(config, args.device)
    restore_agent(agent, checkpoint['agent'])
    result = evaluate(agent, visual, transform, checkpoint['scaler'],
                      checkpoint['env_meta'], config, args.device,
                      args.episodes, args.seed, args.gui, args.video_path)
    print(json.dumps(result, indent=2, ensure_ascii=False))


# -------------------- 单文件 CPU self-test，不依赖 D3RL/视觉下载/MuJoCo --------------------
def self_test():
    torch.set_num_threads(1)
    seed_everything(123)
    config = {'obs_dim': 1033, 'action_dim': 2, 'hidden': 8,
              'actor_lr': 3e-4, 'critic_lr': 3e-4, 'gamma': 0.9,
              'weight_type': 'binary', 'advantage_type': 'mean', 'beta': 1.0,
              'max_weight': 20.0, 'advantage_samples': 4, 'target_update': 'soft',
              'tau': 0.1, 'target_interval': 2, 'steps_per_epoch': 3,
              'critic_type': 'scalar', 'num_atoms': 51,
              'v_min': 0.0, 'v_max': 1.0}
    agent = make_agent(config, 'cpu')
    for k in ('actor', 'critic'):
        for p, t in zip(agent[k].parameters(), agent['target_' + k].parameters()):
            torch.testing.assert_close(p, t, rtol=0, atol=0)
    raw = np.random.randn(5, 1033).astype(np.float32)
    data = {'obs': raw, 'actions': np.full((5, 2), 0.2, np.float32),
            'rewards': np.array([[0], [1], [0], [0], [1]], np.float32),
            'dones': np.array([[0], [1], [0], [0], [1]], np.float32),
            'next_indices': np.array([1, 1, 3, 4, 4])}
    scaler = fit_scaler(data)
    batch = batch_from_indices(data, np.arange(5), scaler, 'cpu')
    assert np.all(data['next_indices'][:2] < 2)  # 不越过第一段 episode
    r = torch.tensor([[1.0], [2.0]])
    done = torch.tensor([[1.0], [0.0]])
    target = td_target(None, lambda x, a: torch.full((2, 1), 10.), r,
                       torch.zeros(2, 3), done, .9, torch.zeros(2, 2))
    torch.testing.assert_close(target, torch.tensor([[1.0], [11.0]]))
    # Categorical projection：非整数bin、精确命中atom、terminal与support边界。
    atoms = torch.tensor([0., .5, 1.])
    projected, clipped = categorical_projection(
        torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
        torch.tensor([[.25], [0.], [1.]]),
        torch.tensor([[0.], [0.], [1.]]), 1., atoms,
    )
    torch.testing.assert_close(projected[0], torch.tensor([.5, .5, 0.]))
    torch.testing.assert_close(projected[1], torch.tensor([0., 1., 0.]))
    torch.testing.assert_close(projected[2], torch.tensor([0., 0., 1.]))
    torch.testing.assert_close(projected.sum(1), torch.ones(3))
    assert clipped == 0 and (projected >= 0).all()
    # 越界质量必须被统计并投影到右边界，不能静默丢失。
    edge, clipped = categorical_projection(
        torch.tensor([[0., 0., 1.]]), torch.tensor([[.5]]),
        torch.tensor([[0.]]), 1., atoms,
    )
    torch.testing.assert_close(edge, torch.tensor([[0., 0., 1.]]))
    assert clipped == 1
    # 交叉熵手算及梯度隔离：target分布/target critic无梯度，online critic有。
    cconfig = {**config, 'critic_type': 'categorical', 'num_atoms': 3,
               'v_min': 0., 'v_max': 1.}
    categorical_agent = make_agent(cconfig, 'cpu')
    logits = categorical_agent['critic'](batch[0], batch[1])
    fixed_target = torch.tensor([[.2, .3, .5]]).expand(len(logits), -1)
    manual_ce = -(fixed_target * logits.log_softmax(-1)).sum(-1).mean()
    categorical_agent['critic_optim'].zero_grad(set_to_none=True)
    manual_ce.backward()
    assert any(p.grad is not None for p in categorical_agent['critic'].parameters())
    assert all(p.grad is None for p in categorical_agent['target_critic'].parameters())
    require_finite(manual_ce, 'manual categorical cross entropy')
    adv = torch.tensor([[-1.], [0.], [1.], [1e20]], requires_grad=True)
    torch.testing.assert_close(advantage_weights(adv, 'binary', 1, 20),
                               torch.tensor([[0.], [0.], [1.], [1.]]))
    for mode in ('exp', 'bc'):
        w = advantage_weights(adv, mode, 1, 20)
        assert torch.isfinite(w).all() and not w.requires_grad
    assert advantage_weights(adv, 'exp', 1, 20)[-1] <= 20.00001
    q = lambda o, a: a[:, :1]
    o = torch.zeros(2, 3)
    a = torch.full((2, 1), 2.)
    candidates = torch.tensor([[[1.], [3.]], [[1.], [3.]]])
    for mode, expected in [('mean', 0.), ('max', -1.)]:
        value = estimate_advantage(None, q, o, a, 2, mode, candidates)
        torch.testing.assert_close(value, torch.full((2, 1), expected))
    # 两类critic只要期望Q相同，advantage/CWP接口就产生相同结果。
    class FixedCategorical(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('atoms', torch.tensor([0., .5, 1.]))
        def expected_q(self, obs, action):
            return action[:, :1].clamp(0, 1)
    fixed_categorical = FixedCategorical()
    bounded_actions = torch.tensor([[.2], [.7]])
    fixed_candidates = torch.tensor([[[.1], [.9]], [[.1], [.9]]])
    scalar_fn = lambda obs, action: action[:, :1].clamp(0, 1)
    for mode in ('mean', 'max'):
        scalar_adv = estimate_advantage(
            None, scalar_fn, o, bounded_actions, 2, mode, fixed_candidates
        )
        categorical_adv = estimate_advantage(
            None, fixed_categorical, o, bounded_actions, 2, mode,
            fixed_candidates,
        )
        torch.testing.assert_close(scalar_adv, categorical_adv)
    scalar_q = q_candidates(scalar_fn, o, fixed_candidates)
    categorical_q = q_candidates(fixed_categorical, o, fixed_candidates)
    torch.testing.assert_close(
        cwp_probabilities(scalar_q, 1),
        cwp_probabilities(categorical_q, 1),
    )
    probs = cwp_probabilities(torch.tensor([[0., math.log(3)]]), 1)
    torch.testing.assert_close(probs, torch.tensor([[.25, .75]]))
    # §4.2的GMM：手算混合似然，确认关闭噪声后候选只能是某个分量均值。
    gmm = Actor(1033, 2, hidden=8, policy_family='gmm', components=5,
                mlp_type='residual', residual_blocks=2)
    gx = torch.randn(3, 1033)
    distribution = gmm(gx)
    values = torch.tensor([[1., -1.], [.2, .5], [-1., 1.]])
    components = distribution.component_distribution.base_dist
    expected_logp = torch.logsumexp(
        distribution.mixture_distribution.logits
        + components.log_prob(values[:, None, :]).sum(-1), dim=-1
    )
    torch.testing.assert_close(joint_log_prob(distribution, values)[:, 0],
                               expected_logp)
    # 熵正则的符号/作用域：混合熵最大log(K)，不能误用高斯微分熵。
    plain_loss, regression, entropy, bonus = actor_objective(
        distribution, values, torch.ones(3, 1), 0.0
    )
    torch.testing.assert_close(plain_loss, regression)
    regularized, regression2, entropy2, bonus2 = actor_objective(
        distribution, values, torch.ones(3, 1), 0.01
    )
    torch.testing.assert_close(regularized, regression2 - .01 * entropy2)
    torch.testing.assert_close(bonus2, .01 * entropy2)
    assert entropy >= 0 and entropy <= math.log(5) + 1e-6
    # 只启用熵项时，optimizer应当增加非均匀mixing分布的熵。
    logits = nn.Parameter(torch.tensor([3., 0., -1., -2., -3.]))
    entropy_optim = torch.optim.SGD([logits], lr=0.1)
    before_entropy = Categorical(logits=logits).entropy().item()
    entropy_optim.zero_grad()
    (-.01 * Categorical(logits=logits).entropy()).backward()
    entropy_optim.step()
    assert Categorical(logits=logits).entropy().item() > before_entropy
    # 极端raw logstd仍遵守配置范围；默认变化不允许污染历史checkpoint。
    bounded = Actor(1033, 2, hidden=8, policy_family='gmm',
                    component_min_std=.03, component_max_std=.5)
    with torch.no_grad():
        bounded.logstd.weight.zero_()
        bounded.logstd.bias.fill_(-100.)
        std = bounded(gx).component_distribution.base_dist.scale
        torch.testing.assert_close(std, torch.full_like(std, .03))
        bounded.logstd.bias.fill_(100.)
        std = bounded(gx).component_distribution.base_dist.scale
        torch.testing.assert_close(std, torch.full_like(std, .5))
    legacy_config = resolve_config({**config, 'policy_family': 'gmm'})
    assert legacy_config['component_min_std'] == math.exp(-5)
    assert legacy_config['component_max_std'] == math.exp(2)
    assert legacy_config['mixture_entropy_coef'] == 0
    assert legacy_config['beta'] == config['beta']  # 不悄悄改beta
    sharpened = advantage_weights(torch.tensor([[0.003], [-0.003]]), 'exp', .003, 20)
    torch.testing.assert_close(sharpened, torch.tensor([[math.e], [1 / math.e]]))
    no_noise = sample_actions(gmm, gx, 20, component_noise=False)
    distances = (no_noise[:, :, None, :] - components.loc[:, None, :, :]).abs().sum(-1)
    assert (distances.min(-1).values == 0).all()
    joint_log_prob(distribution, values).sum().backward()
    assert gmm.logits.weight.grad is not None
    assert gmm.mu.weight.grad is not None and gmm.logstd.weight.grad is not None
    gconfig = {**config, 'policy_family': 'gmm', 'mixture_components': 5,
               'mlp_type': 'residual', 'residual_blocks': 2,
               'weight_type': 'exp', 'target_update': 'hard',
               'component_min_std': .03, 'component_max_std': math.exp(2),
               'mixture_entropy_coef': .01, 'beta': .003,
               'critic_type': 'categorical', 'num_atoms': 51,
               'v_min': 0.0, 'v_max': 1.0, 'gamma': .9}
    ga = make_agent(gconfig, 'cpu')
    for i in range(3):
        gm = update(ga, batch, gconfig, i)
        assert all(math.isfinite(v) for v in gm.values())
        assert 'critic_cross_entropy' in gm and 'critic_mse' not in gm
        assert 0 <= gm['target_projection_clipped_mass'] <= 1
        assert 0 <= gm['critic_left_edge_mass'] <= 1
    # Categorical期望是概率加权atoms，actor advantage/CWP都经expected_q读取。
    with torch.no_grad():
        logits = ga['critic'](batch[0], batch[1])
        manual_q = (logits.softmax(-1) * ga['critic'].atoms).sum(-1, keepdim=True)
        torch.testing.assert_close(ga['critic'].expected_q(batch[0], batch[1]), manual_q)
    x = batch[0]
    for mode in ('binary', 'exp', 'bc'):
        config['weight_type'] = mode
        before = [p.clone() for p in agent['target_actor'].parameters()]
        metrics = update(agent, batch, config, 1)
        assert all(math.isfinite(v) for v in metrics.values())
        assert 'critic_mse' in metrics and 'critic_cross_entropy' not in metrics
        for p, t, old in zip(agent['actor'].parameters(),
                             agent['target_actor'].parameters(), before):
            torch.testing.assert_close(t, old * .9 + p * .1)
    for p in agent['critic'].parameters():
        p.grad = None
    advantage = estimate_advantage(agent['actor'], agent['critic'], x, batch[1], 4, 'mean')
    weights = advantage_weights(advantage, 'exp', 1, 20)
    loss = -(weights * agent['actor'](x).log_prob(batch[1]).sum(-1, keepdim=True)).mean()
    loss.backward()
    assert all(p.grad is None for p in agent['critic'].parameters())
    assert all(p.grad is None for p in agent['target_critic'].parameters())
    assert torch.isfinite(agent['actor'](x).log_prob(torch.ones_like(batch[1]))).all()
    for mode in ('cwp', 'sample', 'mean'):
        actions = choose_action(agent, x, mode, 4, 1)
        assert torch.isfinite(actions).all() and actions.abs().max() <= 1
    # hard 更新只在指定间隔发生，复制后的目标等于在线网络。
    hard = copy.deepcopy(config)
    hard['target_update'] = 'hard'
    prior = [p.clone() for p in agent['target_actor'].parameters()]
    update(agent, batch, hard, 0)
    for t, old in zip(agent['target_actor'].parameters(), prior):
        torch.testing.assert_close(t, old, rtol=0, atol=0)
    update(agent, batch, hard, 1)
    for t, p in zip(agent['target_actor'].parameters(), agent['actor'].parameters()):
        torch.testing.assert_close(t, p, rtol=0, atol=0)
    try:
        require_finite(torch.tensor(float('nan')), 'synthetic nonfinite')
    except FloatingPointError:
        pass
    else:
        raise AssertionError('非有限值必须报错，不能悄悄跳过')
    # 原始随机序列与隔离诊断后的随机序列相同。
    state = rng_state()
    expected = (np.random.rand(), torch.rand(1))
    restore_rng(state)
    with isolated_rng():
        seed_everything(999)
        np.random.rand(20)
        torch.rand(20)
    actual = (np.random.rand(), torch.rand(1))
    assert expected[0] == actual[0]
    torch.testing.assert_close(expected[1], actual[1], rtol=0, atol=0)
    # 保存后恢复，重复同样更新；包括 optimizer moments 和全局 RNG。
    with tempfile.TemporaryDirectory(prefix='clean-crr-selftest-') as directory:
        path = Path(directory) / 'state.pt'
        atomic_torch_save(path, {'format': FORMAT, 'agent': agent_state(agent),
                                'rng': rng_state()})
        first_ids = np.random.randint(5, size=4)
        first = update(agent, batch_from_indices(data, first_ids, scaler, 'cpu'), config, 4)
        ckpt = load_checkpoint(path)
        restored = make_agent(config, 'cpu')
        restore_agent(restored, ckpt['agent'])
        restore_rng(ckpt['rng'])
        second_ids = np.random.randint(5, size=4)
        assert np.array_equal(first_ids, second_ids)
        second = update(restored, batch_from_indices(data, second_ids, scaler, 'cpu'), config, 4)
        assert first == second
        for name in ('actor', 'critic', 'target_actor', 'target_critic'):
            for p, t in zip(agent[name].parameters(), restored[name].parameters()):
                torch.testing.assert_close(p, t, rtol=0, atol=0)
        # 同样验证默认GMM/残差模型，而不只验证单高斯消融。
        gpath = Path(directory) / 'gmm.pt'
        atomic_torch_save(gpath, {'format': FORMAT, 'agent': agent_state(ga),
                                 'rng': rng_state()})
        g_ids = np.random.randint(5, size=4)
        first_g = update(ga, batch_from_indices(data, g_ids, scaler, 'cpu'), gconfig, 4)
        saved_g = load_checkpoint(gpath)
        gb = make_agent(gconfig, 'cpu')
        restore_agent(gb, saved_g['agent'])
        restore_rng(saved_g['rng'])
        g_ids2 = np.random.randint(5, size=4)
        assert np.array_equal(g_ids, g_ids2)
        second_g = update(gb, batch_from_indices(data, g_ids2, scaler, 'cpu'), gconfig, 4)
        assert first_g == second_g
        for name in ('actor', 'critic', 'target_actor', 'target_critic'):
            for p, t in zip(ga[name].parameters(), gb[name].parameters()):
                torch.testing.assert_close(p, t, rtol=0, atol=0)
        sink = Artifacts(Path(directory) / 'run', config, enable_tb=False)
        payload = {'format': FORMAT, 'best_score': -math.inf}
        assert sink.save_best(payload, .2)
        assert not sink.save_best(payload, .1)
        sink.save_last(payload)
        assert sorted(p.name for p in sink.checkpoints.iterdir()) == ['best.pt', 'last.pt']
        assert not list(sink.directory.glob('events.*'))
        assert not list(sink.checkpoints.glob('.*.tmp'))
        sink.close()
        incompatible = Path(directory) / 'v2.pt'
        torch.save({'format': 'clean-crr-can-v2'}, incompatible)
        try:
            load_checkpoint(incompatible)
        except ValueError as error:
            assert 'v2' in str(error) and 'v3' in str(error)
        else:
            raise AssertionError('v3 loader必须明确拒绝v2 checkpoint')
    print('SELF-TEST PASS: scalar/categorical TD、projection边界/交叉熵/期望Q、'
          '权重/优势/CWP一致性、梯度隔离、hard/soft同步、GMM似然/梯度/std边界、'
          '混合熵正则、残差MLP、RNG隔离、v2拒绝、完整更新恢复、'
          'best/last、no-TB。')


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
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    t = commands.add_parser('train', help='离线训练或恢复')
    t.add_argument('--dataset', type=Path)
    t.add_argument('--resume', type=Path)
    t.add_argument('--steps', type=positive_int, default=150000)
    t.add_argument('--steps-per-epoch', type=positive_int, default=15000)
    t.add_argument('--batch-size', type=positive_int, default=256)
    t.add_argument('--hidden', type=positive_int, default=1024)
    t.add_argument('--mlp-type', choices=['residual', 'plain'], default='residual')
    t.add_argument('--residual-blocks', type=positive_int, default=4)
    t.add_argument('--policy-family', choices=['gmm', 'gaussian'], default='gmm')
    t.add_argument('--mixture-components', type=positive_int, default=5)
    t.add_argument('--component-min-std', type=positive_float, default=0.03,
                   help='GMM分量std下限；不改变单高斯消融的分布')
    t.add_argument('--component-max-std', type=positive_float, default=math.exp(2))
    t.add_argument('--mixture-entropy-coef', type=nonnegative_float, default=0.01,
                   help='actor loss中减去该系数乘mixing熵，设0关闭')
    t.add_argument('--actor-lr', type=positive_float, default=3e-4)
    t.add_argument('--critic-lr', type=positive_float, default=3e-4)
    t.add_argument('--critic-type', choices=['categorical', 'scalar'],
                   default='categorical')
    t.add_argument('--num-atoms', type=positive_int, default=51)
    t.add_argument('--v-min', type=float, default=0.0)
    t.add_argument('--v-max', type=float, default=1.0)
    t.add_argument('--gamma', type=positive_float, default=.99)
    t.add_argument('--weight-type', choices=['binary', 'exp', 'bc'], default='exp')
    t.add_argument('--advantage-type', choices=['mean', 'max'], default='mean')
    t.add_argument('--beta', type=positive_float, default=0.003)
    t.add_argument('--max-weight', type=positive_float, default=20.)
    t.add_argument('--advantage-samples', type=positive_int, default=4)
    t.add_argument('--target-update', choices=['soft', 'hard'], default='hard')
    t.add_argument('--target-interval', type=positive_int, default=100)
    t.add_argument('--tau', type=positive_float, default=.005)
    t.add_argument('--eval-episodes', type=positive_int, default=10)
    t.add_argument('--eval-seed', type=int, default=1000)
    t.add_argument('--seed', type=int, default=1)
    t.add_argument('--no-tensorboard', action='store_true')
    t.add_argument('--no-evaluation', action='store_true')
    e = commands.add_parser('eval', help='加载本脚本 .pt 评测')
    e.add_argument('--checkpoint', required=True, type=Path)
    e.add_argument('--episodes', type=positive_int, default=50)
    e.add_argument('--seed', type=int, default=1000)
    render = e.add_mutually_exclusive_group()
    render.add_argument('--gui', action='store_true')
    render.add_argument('--video-path', type=Path)
    for sub in (t, e):
        sub.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
        sub.add_argument('--threads', type=positive_int, default=2)
        sub.add_argument('--eval-mode', choices=['cwp', 'sample', 'mean'],
                         default='cwp' if sub is t else None)
        sub.add_argument('--cwp-samples', type=positive_int, default=4 if sub is t else None)
        sub.add_argument('--cwp-temperature', type=positive_float, default=1. if sub is t else None)
        sub.add_argument('--horizon', type=positive_int, default=400 if sub is t else None)
        sub.add_argument('--eval-component-noise', action=argparse.BooleanOptionalAction,
                         default=False if sub is t else None,
                         help='显式消融：开启评测GMM分量内部噪声（论文默认关闭）')
    commands.add_parser('self-test', help='纯CPU数值/恢复自测，无视觉下载')
    args = parser.parse_args()
    args.explicit_options = {token.split('=')[0] for token in sys.argv[1:]
                             if token.startswith('--')}
    if '--no-eval-component-noise' in args.explicit_options:
        args.explicit_options.add('--eval-component-noise')
    if args.command == 'train' and (args.gamma > 1 or args.tau > 1):
        parser.error('gamma 和 tau 必须 <= 1')
    if args.command == 'train':
        if args.component_min_std >= args.component_max_std:
            parser.error('component-min-std 必须小于 component-max-std')
        if args.num_atoms < 2:
            parser.error('num-atoms 必须>=2')
        if not (math.isfinite(args.v_min) and math.isfinite(args.v_max)
                and args.v_min < args.v_max):
            parser.error('v-min/v-max 必须有限且v-min<v-max')
        if not args.resume and args.policy_family != 'gmm' and args.mixture_entropy_coef:
            parser.error('单高斯消融请设置 --mixture-entropy-coef 0')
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
