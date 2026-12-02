# Distributional Q-Function 学习笔记

Edge浏览器和github官网都不能够正确的渲染markdown里的公式，要用typora编辑器查看该文档。

本文整理 Distributional Reinforcement Learning 中 Distributional Q-function的基本原理，并结合 d3rlpy 2.8.1 的 QR（Quantile Regression）与 IQN（Implicit Quantile Network）实现说明数据如何流动、损失如何计算，以及它在SAC 和离线强化学习中的作用边界。

> 这里的 distributional 指“对回报的概率分布建模”，与多机多卡的分布式计算
> （distributed computing）无关。为了避免歧义，也可以称为“分布型 Q 函数”。

## 1. 一句话理解

普通 Q-function 只预测未来累计回报的均值：

$$
Q^\pi(s,a)=\mathbb{E}[Z^\pi(s,a)]
$$

Distributional Q-function 则预测未来累计回报随机变量本身的分布：

$$
Z^\pi(s,a)=R_0+\gamma R_1+\gamma^2 R_2+\cdots
$$

普通 Q 是回报分布压缩成一个均值后的结果；Distributional Q 保留了分布的宽度、
偏斜、多个峰和尾部风险等信息。

## 2. 为什么未来回报是一个随机变量

给定当前状态动作对 \((s,a)\)，未来累计回报仍可能具有随机性，来源包括：

- 环境状态转移具有随机性；
- reward 本身具有随机性；
- 当前策略或未来策略是随机策略；
- episode 的后续轨迹可能分叉；
- 部分可观测环境中，相同观测背后可能存在不同真实状态。

即使环境动力学是确定性的，只要未来策略是随机的，未来累计回报通常仍然是随机变量。
SAC 使用随机策略，因此其 critic 所面对的未来回报天然可以具有分布。

## 3. 相同均值可以对应完全不同的分布

考虑同一状态下的两个动作：

```text
动作 A：几乎总是得到 10
动作 B：50% 得到 -10，50% 得到 30
```

二者的期望回报相同：

$$
Q(s,A)=10,\qquad Q(s,B)=0.5\times(-10)+0.5\times30=10
$$

普通 Q-function 只看到两个 `10`，无法区分稳定动作 A 和高风险动作 B。
Distributional Q-function 可以保留二者完全不同的回报分布。

需要注意：保留分布信息不等于算法会自动规避风险。d3rlpy 中标准 SAC 最终仍使用
分布的均值训练 actor，因此默认仍然是风险中性的。

## 4. 分位点的物理意义

设回报随机变量为 \(Z(s,a)\)，累积分布函数为：

$$
F_Z(z)=P(Z\le z)
$$

分位函数定义为：

$$
F_Z^{-1}(\tau)=\inf\{z:P(Z\le z)\ge\tau\},\qquad \tau\in[0,1]
$$

例如：

- 10% 分位点为 `-5`：约 10% 的轨迹回报不超过 `-5`；
- 50% 分位点为 `12`：约一半轨迹回报不超过 `12`，即中位数；
- 90% 分位点为 `30`：约 90% 的轨迹回报不超过 `30`。

分位点的输出值是“回报数值”，不是概率。概率由对应的 \(\tau\) 指定。

## 5. QR 用有限分位点近似回报分布

Quantile Regression Q-function 用 \(N\) 个分位点值近似完整分布：

$$
Z_\theta(s,a)\approx
\{z_{\tau_1}(s,a),z_{\tau_2}(s,a),\ldots,z_{\tau_N}(s,a)\}
$$

d3rlpy 使用每个等概率区间的中点：

$$
\tau_i=\frac{i+0.5}{N},\qquad i=0,1,\ldots,N-1
$$


### `n_quantiles=4` 的正确分位水平

当 \(N=4\) 时，预测的不是 25%、50%、75%、100% 分位点，而是：

| 输出 | 分位水平 | 所代表的等概率区域 |
|---|---:|---|
| \(z_1\) | 12.5% | 最差 0% 到 25% 区域的代表值 |
| \(z_2\) | 37.5% | 25% 到 50% 区域的代表值 |
| \(z_3\) | 62.5% | 50% 到 75% 区域的代表值 |
| \(z_4\) | 87.5% | 75% 到 100% 区域的代表值 |

不用 0% 和 100% 分位点，是因为两端对应极小值和极大值，对异常值很敏感，甚至可能
不存在有限值。使用区间中点也正好可以用于近似分位函数积分。

假设 QR 网络对固定 \((s,a)\) 输出：

```text
[-5, 5, 14, 30]
```

它近似表示：

| 分位水平 | 输出 | 解释 |
|---:|---:|---|
| 12.5% | -5 | 约 12.5% 的轨迹回报不超过 -5 |
| 37.5% | 5 | 约 37.5% 的轨迹回报不超过 5 |
| 62.5% | 14 | 约 62.5% 的轨迹回报不超过 14 |
| 87.5% | 30 | 约 87.5% 的轨迹回报不超过 30 |

也可以把它理解为：整个概率空间被分成四个概率均为 25% 的区域，每个输出是对应区域
的代表性回报值。它不是说回报“恰好等于 -5、5、14、30”的概率各为 25%。

## 6. 如何由分位点计算普通动作价值

期望可以写成分位函数在 \([0,1]\) 上的积分：

$$
Q(s,a)=\mathbb{E}[Z(s,a)]
=\int_0^1F_Z^{-1}(\tau)d\tau
$$

QR 使用等间隔分位点近似这个积分：

$$
Q(s,a)\approx\frac{1}{N}\sum_{i=1}^{N}z_{\tau_i}(s,a)
$$

对于上面的四个输出：

$$
Q(s,a)\approx\frac{-5+5+14+30}{4}=11
$$

d3rlpy 的连续动作 QR 实现正是直接求均值：

```python
q_value = quantiles.mean(dim=1, keepdim=True)
```

对应源码：
[d3rlpy/models/torch/q_functions/qr_q_function.py](d3rlpy/models/torch/q_functions/qr_q_function.py)。

## 7. QR 网络结构

### 连续动作空间

SAC 的 critic 输入状态和动作：

```text
(observation, action)
          |
          v
EncoderWithAction
          |
          v
hidden feature
          |
          v
Linear(hidden_size, n_quantiles)
          |
          v
[z_1, z_2, ..., z_N]
```

普通 Mean Q 最后一层输出一个标量：

```python
nn.Linear(hidden_size, 1)
```

QR 最后一层输出 `n_quantiles` 个分位点：

```python
nn.Linear(hidden_size, n_quantiles)
```

### 离散动作空间

离散动作环境需要为每个动作输出一组分位点：

```text
输出形状：(batch_size, action_size, n_quantiles)
```

例如有 3 个动作、4 个分位点时，每个状态输出 12 个值：

```text
action 0: [z01, z02, z03, z04]
action 1: [z11, z12, z13, z14]
action 2: [z21, z22, z23, z24]
```

对每个动作的分位点取平均，就得到用于动作比较的普通 Q 值。

## 8. Distributional Bellman 方程

普通 Bellman 方程描述期望：

$$
Q^\pi(s,a)=\mathbb{E}\left[R+\gamma Q^\pi(S',A')\right]
$$

Distributional Bellman 方程描述随机变量在分布意义上的相等：

$$
Z^\pi(s,a)\overset{D}{=}R+\gamma Z^\pi(S',A')
$$

其中

$$
\overset{D}{=}
$$

表示两边具有相同概率分布，不表示每次采样的数值都相等。

假设 target critic 在下一状态输出：

```text
next_quantiles = [2, 6, 12, 20]
```

若当前 reward 为 `1`、gamma=0.9、当前 transition 未终止，则 Bellman 目标
分位点近似为：

```text
target_quantiles
    = reward + gamma * next_quantiles
    = 1 + 0.9 * [2, 6, 12, 20]
    = [2.8, 6.4, 11.8, 19.0]
```

若 transition 已终止，则不再 bootstrap：

```text
target_quantiles = [reward, reward, reward, reward]
```

在 SAC 中，target 还包含熵正则项，因此学习的是 soft return 的分布。

## 9. Quantile Huber Loss

设当前 critic 的第 \(i\) 个预测分位点为 \(z_i\)，目标分布的第 \(j\) 个样本为
\(y_j\)，二者误差为：

$$
\delta_{ij}=y_j-z_i
$$

分位数回归使用非对称损失：

$$
\rho_{\tau_i}(\delta_{ij})=
\left|\tau_i-\mathbb{I}(\delta_{ij}<0)\right|
L_\kappa(\delta_{ij})
$$

其中

$$
L_\kappa
$$

 是 Huber loss。

非对称权重是分位数回归的关键：

- 对较低的 \(\tau\)，预测过高时惩罚更重；
- 对较高的 \(\tau\)，预测过低时惩罚更重；
- 长期训练后，不同输出会分别靠近目标分布的不同分位位置。

### 为什么要进行两两比较

若当前有 4 个预测分位点，目标也有 4 个分位点，则会构造：

$$
4\times4=16
$$

个误差，而不是简单将第一个预测与第一个目标一一配对。这相当于用目标分位点集合
作为目标分布的样本，计算当前分位分布与目标分布之间的 quantile regression loss。

d3rlpy 中相关实现位于：

- `compute_quantile_loss`
- `compute_quantile_huber_loss`

源码：
[d3rlpy/models/torch/q_functions/utility.py](d3rlpy/models/torch/q_functions/utility.py)。

由于需要两两比较，主要损失张量的规模约为：

```text
(batch_size, target_quantiles, predicted_quantiles)
```

所以增加 `n_quantiles` 会明显增加显存和计算量。

## 10. 在 SAC 中如何使用 Distributional Q

配置方式：

```python
import d3rlpy

qr_factory = d3rlpy.models.QRQFunctionFactory(n_quantiles=32)

sac = d3rlpy.algos.SACConfig(
    q_func_factory=qr_factory,
).create(device="cuda:0")
```

数据流如下：

```text
critic:
(s, a) -> N 个回报分位点 -> quantile Huber loss

actor:
(s, actor(s)) -> N 个回报分位点 -> 求均值 -> expected Q
               -> expected Q - entropy term -> actor loss
```

SAC 默认有两个 critic。每个 critic 先对自己的分位点求平均，得到 \(Q_1(s,a)\) 和
\(Q_2(s,a)\)，actor 使用较保守的：

$$
\min(Q_1(s,a),Q_2(s,a))
$$

因此，默认 SAC 最终仍依据期望回报优化动作，Distributional Q 主要改变 critic 的表示
方式和训练损失，并不会自动改变为风险规避策略。

## 11. Distributional Q 与风险敏感决策

得到回报分布后，可以构造不同风险偏好的价值函数。

假设两个动作的四个分位点分别为：

```text
动作 A：[8, 9, 10, 13]       mean = 10
动作 B：[-20, -5, 15, 50]    mean = 10
```

标准 SAC 对二者的评价相同，因为均值都是 10。

风险规避策略可以只看较低分位点，例如近似 lower-tail value：

```text
A_lower = (8 + 9) / 2 = 8.5
B_lower = (-20 - 5) / 2 = -12.5
```

此时会明显偏好 A。

也可以使用 CVaR 等风险度量。对低回报风险进行规避时，常关注下侧尾部：

$$
\operatorname{CVaR}_\alpha(Z)
=\frac{1}{\alpha}\int_0^\alpha F_Z^{-1}(\tau)d\tau
$$

但 d3rlpy 标准 QR + SAC 不会自动这样做；需要修改 actor 计算价值的逻辑。

## 12. IQN 与固定 QR 的区别

QR 使用固定的分位水平：

```text
tau = [0.125, 0.375, 0.625, 0.875]  # N=4
```

IQN 将 \(\tau\) 作为网络的额外输入，学习完整分位函数：

$$
z_\tau(s,a)=f_\theta(s,a,\tau)
$$

训练时随机采样 \(\tau\)：

```python
taus = torch.rand(batch_size, n_quantiles)
```

然后通过 cosine embedding 将 \(\tau\) 编码，并与状态动作特征结合。这样理论上可以
查询任意分位水平，而不是只学习固定的几个输出槽位。

d3rlpy 配置示例：

```python
iqn_factory = d3rlpy.models.IQNQFunctionFactory(
    n_quantiles=32,
    n_greedy_quantiles=64,
    embed_size=64,
)

sac = d3rlpy.algos.SACConfig(
    q_func_factory=iqn_factory,
).create()
```

参数含义：

- `n_quantiles`：训练时采样的分位水平数量；
- `n_greedy_quantiles`：推理或动作价值计算时使用的分位水平数量；
- `embed_size`：分位水平 cosine embedding 的维度。

IQN 表达能力通常更强，但计算成本也更高。源码位于：
[d3rlpy/models/torch/q_functions/iqn_q_function.py](d3rlpy/models/torch/q_functions/iqn_q_function.py)。

## 13. 它不等于模型不确定性

Distributional Q 描述的是：

```text
固定 (s, a) 后，未来轨迹本身造成的回报随机性
```

这通常属于 aleatoric uncertainty，即数据生成过程固有的随机性。

它不直接描述：

```text
由于数据不足，神经网络到底有多不确定
```

后者更接近 epistemic uncertainty，通常通过 ensemble、bootstrap、Bayesian network
或其他不确定性估计方法处理。

d3rlpy 中 SAC 的 `n_critics=2` 与 QR 的 `n_quantiles=32` 是两个不同维度：

- 两个 critic：不同模型之间的估计差异；
- 每个 critic 的 32 个 quantile：该模型预测的未来回报分布。

## 14. 它不能自动解决 Offline RL 的 OOD 问题

Distributional Q 可以改善 critic 对回报的表示，但不会自动约束 actor 选择数据集之外的
动作。因此：

```python
SACConfig(q_func_factory=QRQFunctionFactory())
```

仍然是 vanilla SAC，不会因为换成 QR 就成为可靠的纯离线 RL 算法。

离线 RL 中的核心问题是：

```text
actor 选择数据分布外动作
    -> critic 对该动作缺乏监督
    -> 产生错误或虚高 Q
    -> actor 进一步利用错误 Q
```

应该先使用 CQL、IQL、TD3+BC、BCQ 等专门的 offline RL 方法，再把 QR/IQN 当作
critic 表示方式的可选增强。例如：

```python
cql = d3rlpy.algos.CQLConfig(
    q_func_factory=d3rlpy.models.QRQFunctionFactory(n_quantiles=32),
).create(device="cuda:0")
```

这里两个机制分工不同：

- CQL 处理离线数据分布外动作的价值高估；
- QR 表示未来累计回报的分布。

## 15. d3rlpy 中的三种 Q-function

### Mean Q

```python
q_func = d3rlpy.models.MeanQFunctionFactory()
```

- 每个状态动作输出一个标量；
- 使用 TD target 和 MSE；
- 计算量最低；
- 是默认配置。

### QR Q

```python
q_func = d3rlpy.models.QRQFunctionFactory(n_quantiles=32)
```

- 输出固定数量的分位点；
- 使用 quantile Huber loss；
- 实现直观，计算开销高于 Mean Q；
- 适合作为理解 Distributional RL 的起点。

### IQN Q

```python
q_func = d3rlpy.models.IQNQFunctionFactory(
    n_quantiles=32,
    n_greedy_quantiles=64,
    embed_size=64,
)
```

- 将分位水平 \(\tau\) 作为输入；
- 近似连续分位函数；
- 表达灵活；
- 计算和实现复杂度最高。

## 16. 实践建议

1. 首次实验建议从 `QRQFunctionFactory(n_quantiles=32)` 开始。
2. 与 Mean Q 对比时保持随机种子、算法参数、数据集和评测方法一致。
3. 不要只比较 critic loss，因为 Mean Q 的 MSE 与 QR 的 quantile loss 数值不可直接比较。
4. 应比较多个随机种子的 episode return 均值和方差。
5. `n_quantiles` 越大，分布分辨率越高，但损失计算和显存开销也越大。
6. Distributional Q 不保证一定提升性能，它仍受数据质量、bootstrap error 和函数逼近误差影响。
7. 若要做风险敏感控制，需要明确修改动作价值聚合方式，而不是继续使用 quantile mean。

## 17. 常见误解

### “每个 quantile 的概率都是 25% 吗？”

当 `n_quantiles=4` 时，可以把每个输出视为一个概率质量为 25% 的区域的代表值，但
网络输出本身是回报值，不是概率。

### “四个输出必须从小到大吗？”

理论上的分位函数应该单调递增。QR loss 会推动不同输出学习对应分位位置，但 d3rlpy
当前网络结构没有显式强制排序，因此训练不充分时可能出现 quantile crossing。

### “把 quantile 求平均一定等于真实期望吗？”

有限个分位点给出的是数值积分近似。`n_quantiles` 越多，通常近似越细，但仍存在函数
逼近误差和训练误差。

### “Distributional Q 会输出动作概率吗？”

不会。它输出的是给定动作之后的回报分布。动作概率由 policy network 决定。

### “Distributional Q 会让算法自动规避风险吗？”

不会。若仍对 quantile 求均值，策略依然最大化期望回报。风险敏感决策需要使用下侧
分位点、CVaR 或其他风险度量。

## 18. d3rlpy 源码阅读路线

建议按以下顺序阅读：

1. 工厂配置：
   [`d3rlpy/models/q_functions.py`](d3rlpy/models/q_functions.py)
2. 普通 Mean Q：
   [`mean_q_function.py`](d3rlpy/models/torch/q_functions/mean_q_function.py)
3. QR 网络输出与 target：
   [`qr_q_function.py`](d3rlpy/models/torch/q_functions/qr_q_function.py)
4. Quantile Huber loss：
   [`utility.py`](d3rlpy/models/torch/q_functions/utility.py)
5. IQN 的 tau 采样与 embedding：
   [`iqn_q_function.py`](d3rlpy/models/torch/q_functions/iqn_q_function.py)
6. 多 critic 的聚合：
   [`ensemble_q_function.py`](d3rlpy/models/torch/q_functions/ensemble_q_function.py)
7. SAC 如何使用 expected Q：
   [`sac_impl.py`](d3rlpy/algos/qlearning/torch/sac_impl.py)

## 19. 参考资料

- [d3rlpy v2.8.1: Use Distributional Q-Function](https://d3rlpy.readthedocs.io/en/v2.8.1/tutorials/use_distributional_q_function.html)
- [Bellemare et al., A Distributional Perspective on Reinforcement Learning](https://arxiv.org/abs/1707.06887)
- [Dabney et al., Distributional Reinforcement Learning with Quantile Regression](https://arxiv.org/abs/1710.10044)
- [Dabney et al., Implicit Quantile Networks for Distributional Reinforcement Learning](https://arxiv.org/abs/1806.06923)

