**Stabilizing Off-Policy Q-Learning via Bootstrapping Error Reduction**

NeurIPS 2019, from UC Berkeley and Google Brain



**一句话概括**：还是offline RL算法的OOD老生常谈问题。BEAR（Bootstrapping Error Accumulation Reduction）在 TD3/SAC 式 actor-critic 上增加条件 VAE，用它拟合生成示范数据的行为策略，并为 MMD 约束提供动作样本，使 Bellman backup 与 actor 更新尽量只使用离线数据支持范围内的动作，从而阻止 OOD action 的 Q 误差被反复 bootstrap 放大。

#### 1. 背景：为什么需要离线 RL

真实机器人、自动驾驶等场景中，在线采集数据昂贵且存在风险，但历史数据和示范数据可能非常丰富。因此，理想算法应当在部署前，仅依靠一个固定数据集

$$
\mathcal D=\{(s,a,r,s')\}
$$

学习出合理策略，不再与环境交互。这就是论文所说的 *RL with static off-policy data*，也就是现在通常所说的 **offline RL / batch RL**。

SAC、TD3 等算法虽然是 off-policy 的，但其正常工作依赖不断采集新数据来修正 critic 和策略。把 replay buffer 固定之后，普通 off-policy RL 经常不稳定，甚至在专家数据上也可能失败。

#### 2. 问题：OOD action 如何导致 bootstrap error

TD3/SAC 的 critic target 本质上包含

$$
y=r+\gamma Q_{\theta'}(s',a'),\qquad a'\sim\pi_{\phi'}(\cdot\mid s').
$$

critic 只在数据集出现过的

$$
(s,a)
$$

上接受监督，但 actor 可能在

$$
s'
$$

上输出数据集中没有覆盖的动作。对这样的 OOD action，

$$
Q(s',a')
$$

只是神经网络外推，误差可能很大。

更麻烦的是，Q-learning 会把该误差写入前一状态的 target：

$$
\zeta_k(s,a)
\leq
\delta_k(s,a)
+
\gamma\max_{a'}\mathbb E_{s'}[\zeta_{k-1}(s',a')].
$$

因此，一次错误外推并不会停留在原地，而会沿 Bellman backup 逐步传播和积累。Figure 1 中，即使增加静态数据量，SAC 的 Q 值仍不断增大，而真实 return 很差，说明这并不是普通的样本不足或监督学习过拟合。

#### 3. 核心思路：约束 support，而不是复制行为策略

设离线数据由未知行为策略

$$
\beta(a\mid s)
$$

生成。BEAR 希望策略属于策略集合

$$
\Pi_\epsilon
=
\left\{
\pi:
\beta(a\mid s)<\epsilon
\Rightarrow
\pi(a\mid s)=0
\right\}.
$$

上式的意义：学习策略 Pi 满足如下约束：对于行为策略 beta 认为状态 s 下极小概率出现的动作 a ，学习策略对于该动作的出现概率为0。

直观上，actor 可以在数据支持的动作中重新分配概率、偏向高价值动作，但不能进入数据几乎没有覆盖的区域。

这里论文所说的“same support”并不严格等于两个分布的 support 完全相同。形式化定义实际要求的是：

$$
\operatorname{supp}\pi(\cdot\mid s)
\subseteq
\{a:\beta(a\mid s)\geq\epsilon\}.
$$

这与 KL、behavior cloning 或过强的 BCQ 约束不同。后者倾向于让

$$
\pi(a\mid s)
$$

的概率密度也接近

$$
\beta(a\mid s).
$$

如果数据来自随机策略，模仿其密度就会继续随机；BEAR 则允许从数据覆盖的动作中选择最优部分。

数学分析主要表达一个权衡：策略集合太大，会进入 OOD 区域并增加估计误差；策略集合太小，又会带来较大的次优偏差。BEAR 的 support constraint 是这个权衡的工程近似。

#### 4. BEAR 的工程组成

BEAR 可以概括为：

$$
\boxed{
\text{TD3/SAC}
+
\text{条件行为 VAE}
+
\text{Q ensemble}
+
\text{MMD actor constraint}
+
\text{拉格朗日乘子}
}
$$

它主要修改两个地方：

- **Critic target**：从受约束的 target actor 中采样多个候选动作，用多个 target critic 的保守估计选择动作。
- **Actor update**：最大化 Q 的同时，限制 actor 与行为策略样本之间的 MMD。

MMD 的采样估计为

$$
\widehat{\operatorname{MMD}}^2(X,Y)
=
\frac{1}{m^2}\sum_{i,i'}k(x_i,x_{i'})
-\frac{2}{mn}\sum_{i,j}k(x_i,y_j)
+\frac{1}{n^2}\sum_{j,j'}k(y_j,y_{j'}),
$$

其中

$$
X
$$

是 actor 动作样本，m是其样本个数，

$$
Y
$$

是行为分布动作样本，n是其样本个数，作者实现通常令m和n 二者相等。

论文使用 Gaussian 或 Laplacian kernel。

严格来说，特征核下的精确 MMD 衡量的是整个分布差异，而不只是 support。BEAR 依赖一个经验现象：在较少样本下，sampled MMD 更接近“support 是否重叠”的粗粒度约束。消融实验也发现

$$
n\approx4\sim5
$$

通常比

$$
n=10
$$

好。

作者实现中的 Gaussian 和 Laplacian 核计算如下。

**Gaussian 核**

对于两个动作向量
$$
 x,y\in\mathbb R^{d_a}, 
$$
先计算平方欧氏距离：
$$
 \lVert x-y\rVert_2^2 = \sum_{r=1}^{d_a}(x_r-y_r)^2. 
$$
然后计算
$$
 k_{\mathrm{Gaussian}}(x,y) = \exp\left( -\frac{\lVert x-y\rVert_2^2}{2\sigma} \right). 
$$
需要注意，作者代码的：
$$
2\sigma,
$$
而很多教材会写成
$$
 2\sigma^2. 
$$
因此，BEAR 代码中的参数 \(\sigma\) 更接近“方差尺度”，不能直接当作常规定义中的标准差，叫做**kernel bandwidth（核带宽）超参数**。

**Laplacian 核**

先计算 L1 距离：
$$
 \lVert x-y\rVert_1 = \sum_{r=1}^{d_a}|x_r-y_r|. 
$$
然后计算
$$
 k_{\mathrm{Laplacian}}(x,y) = \exp\left( -\frac{\lVert x-y\rVert_1}{2\sigma} \right). 
$$
Gaussian 使用平方 L2 距离，距离增大后相似度下降得更快；Laplacian 使用 L1 距离，一般具有更尖锐的局部形状，对单个维度上的较大偏差没有平方放大。

#### 5. Algorithm 1 逐行展开

![image-20261208110528198](img/image-20261208110528198.png)

设 batch size 为

$$
B,
$$

critic 数量为

$$
K,
$$

每个 next state 采样

$$
p
$$

个候选动作，MMD 两侧分别采样

$$
m,n
$$

个动作。

##### 第 5 行：把 target 展开成多重循环

论文写作

$$
\bar y_b
=
\max_{\ell=1,\ldots,p}
\left[
\lambda\min_j Q_{\theta'_j}(s'_b,a'_{b,\ell})
+
(1-\lambda)\max_j Q_{\theta'_j}(s'_b,a'_{b,\ell})
\right].
$$

对应的完整伪代码是：

    for b = 1, ..., B:                                  # 遍历 batch
        for ell = 1, ..., p:                            # 遍历候选 next action
            a_next[b, ell] ~ pi_target(. | s_next[b])
    
            for j = 1, ..., K:                          # 遍历 target critic
                q[b, ell, j] = Q_target[j](
                    s_next[b], a_next[b, ell]
                )
    
            pessimistic = min_j q[b, ell, j]
            optimistic  = max_j q[b, ell, j]
    
            score[b, ell] = lambda * pessimistic \
                          + (1-lambda) * optimistic
    
        backup[b] = max_ell score[b, ell]
        td_target[b] = reward[b] \
                     + gamma * (1-terminal[b]) * backup[b]

这里有三层含义：

- 
$$
\max_\ell
$$
：从 target actor 采样的
$$
p
$$
个候选动作中选择价值最高的，近似连续动作空间中的 constrained maximization。

- 
$$
\min_j
$$
：类似 TD3 的 clipped double Q，从j个target critic中用较悲观的 critic 抑制过估计。

- 
$$
\lambda\min +(1-\lambda)\max
$$
：避免纯 minimum 过度低估。作者实现中使用过
$$
0.75\min+0.25\max.
$$

这里的

$$
\lambda
$$

是 critic ensemble 的悲观程度，不是第 8 行的拉格朗日乘子

$$
\alpha.
$$



##### 第 7 行：从静态数据中如何采样动作

论文中的

$$
a_j\sim\mathcal D(s)
$$

只是“从数据隐含的条件行为分布中采样”的简写。不能直接在连续状态数据中查找“所有状态恰好等于

$$
s
$$

的动作”然后随机抽样。

作者实现的实际方法是先使用离线

$$
(s,a)
$$

数据训练一个条件 VAE。它的作用不是充当最终 actor，而是近似数据隐含的条件行为分布，并为 MMD 提供行为动作样本。

**1. Encoder 的输入与输出**

Encoder 的输入是状态和数据集动作的拼接：

$$
[s,a].
$$

它输出 latent Gaussian 的均值和标准差：

$$
\mu_\omega(s,a),\qquad
\sigma_\omega(s,a).
$$

然后使用重参数化采样：

$$
\xi\sim\mathcal N(0,I),
$$

$$
z
=
\mu_\omega(s,a)
+
\sigma_\omega(s,a)\odot\xi.
$$

作者代码中，Encoder 使用两个 750 单元的 ReLU 隐藏层，并令 latent 维度为

$$
d_z=2d_a,
$$

其中

$$
d_a
$$

是动作维度。

**2. Decoder 的输入与输出**

Decoder 的输入是状态和 latent 的拼接：

$$
[s,z].
$$

输出是重构动作：

$$
\hat a
=
a_{\max}\tanh\left(G_\omega(s,z)\right).
$$

因此，VAE 学习的是条件生成关系：

$$
q_\omega(z\mid s,a),\qquad
p_\omega(a\mid s).
$$

Decoder 同样使用两个 750 单元的 ReLU 隐藏层，最后通过 **tanh** 将动作限制到环境的合法范围。

**3. VAE 如何训练**

每次从固定离线数据集采样 mini-batch 后，先用数据中的真实

$$
(s,a)
$$

训练 VAE。重构损失为

$$
\mathcal L_{\mathrm{rec}}
=
\frac{1}{B}
\sum_{b=1}^{B}
\left\|
\hat a_b-a_b
\right\|_2^2.
$$

KL 正则项为

$$
\mathcal L_{\mathrm{KL}}
=
-\frac{1}{2B}
\sum_{b=1}^{B}
\sum_{r=1}^{d_z}
\left[
1
+
\log\sigma_{\omega,r}^2
-
\mu_{\omega,r}^2
-
\sigma_{\omega,r}^2
\right].
$$

作者实现使用的总损失是

$$
\mathcal L_{\mathrm{VAE}}
=
\mathcal L_{\mathrm{rec}}
+
0.5\mathcal L_{\mathrm{KL}}.
$$

VAE 使用独立 optimizer 更新。它只由上述 VAE 损失训练，而不是通过 critic 的 TD loss 或 actor 的 Q objective 训练。

**4. 训练 BEAR 时如何从 VAE 采样**

完成 VAE 训练后，对于 actor 更新所使用的每个当前状态

$$
s_b
$$

不再使用 Encoder，因为这时没有一个给定的数据动作需要编码。算法直接从先验分布采样多个 latent：

$$
z_{b,j}\sim\mathcal N(0,I),
$$

再由 Decoder 生成行为动作：

$$
a^\beta_{b,j}
=
a_{\max}\tanh\left(G_\omega(s_b,z_{b,j})\right).
$$

作者代码还会把采样的 latent 截断到

$$
[-0.5,0.5],
$$

以减少远离 VAE 训练区域的异常生成动作。完整采样过程是：

    for b = 1, ..., B:
        for i = 1, ..., m:
            actor_action[b, i] ~ pi_phi(. | s[b])
    
        for j = 1, ..., n:
            z[b, j] ~ Normal(0, I)
            behavior_action[b, j] = VAE_Decoder(s[b], z[b, j])
    
        mmd[b] = MMD(
            actor_action[b, 1:m],
            behavior_action[b, 1:n]
        )

VAE 生成的动作只作为 MMD 的行为分布参考样本；最终与环境交互的是 actor

$$
\pi_\phi(a\mid s),
$$

不是 VAE。VAE 也不直接生成第 5 行的 Bellman target action；第 5 行使用的是已经受到 MMD 约束的 target actor。

##### 第 8 行：把公式 (1) 真正展开到更新算法中

公式 (1) 是

$$
\max_\phi J_Q(\phi)
\quad
\text{s.t.}
\quad
g(\phi)
=
\mathbb E_{s\sim\mathcal D}
[
\operatorname{MMD}(\hat\beta_\omega,\pi_\phi)
]
-\epsilon
\leq0,
$$

其中

$$
J_Q(\phi)
=
\frac{1}{B}
\sum_{b=1}^B
\frac{1}{m}
\sum_{i=1}^m
\min_{j=1,\ldots,K}
Q_{\theta_j}(s_b,\hat a_{b,i}).
$$

将其写成 actor 最小化损失：

$$
\mathcal L_{\mathrm{actor}}(\phi,\alpha)
=
-J_Q(\phi)
+
\alpha g(\phi),
\qquad \alpha\geq0.
$$

对应更新为

$$
\phi
\leftarrow
\phi-\eta_\phi
\nabla_\phi
\left[
-J_Q(\phi)+\alpha g(\phi)
\right],
$$

$$
\alpha
\leftarrow
\left[
\alpha+\eta_\alpha g(\phi)
\right]_+.
$$

实际伪代码可以写成：

    mmd_mean = mean_b MMD(actor_samples[b], behavior_samples[b])
    q_mean   = mean_{b,i} min_j Q[j](s[b], actor_samples[b,i])
    
    actor_loss = -q_mean + stop_gradient(alpha) * mmd_mean
    phi <- optimizer_phi.step(actor_loss)
    
    constraint_violation = stop_gradient(mmd_mean - epsilon)
    alpha_loss = -alpha * constraint_violation
    alpha <- optimizer_alpha.step(alpha_loss)
    alpha <- max(alpha, 0)

如果

$$
\operatorname{MMD}>\epsilon,
$$

约束被违反，

$$
\alpha
$$

增大，下一次 actor 更新会更重视回到数据 support；如果 MMD 已低于阈值，

$$
\alpha
$$

减小，actor 可以更多地优化 Q。

所以第 8 行不是“同时对

$$
\phi,\alpha
$$

做普通最小化”，而是一个 saddle-point 更新：对 actor 做 primal descent，对乘子做 dual ascent。工程上通常令

$$
\alpha=\exp(\tilde\alpha)
$$

自动保证

$$
\alpha>0.
$$

作者实现还使用约 20 个 epoch 的 MMD warm start，即先让 actor 靠近行为分布，再开始明显优化 Q。

#### 6. 完整训练流程

1. 从离线数据采样
$$
(s,a,r,s',d).
$$
2. 用
$$
(s,a)
$$
更新条件行为 VAE。
3. 从 target actor 为每个
$$
s'
$$
采样多个候选动作。
4. 用 target critic ensemble 和第 5 行计算 TD target。
5. 对每个 critic 做标准 Bellman MSE 更新。
6. 从当前 actor 和行为 VAE 分别采样动作。
7. 计算逐状态 MMD。
8. 使用第 8 行更新 actor 和拉格朗日乘子。
9. 对 actor/critic target network 做 Polyak update。
10. 重复上述过程，全程不向环境加入新训练数据。

#### 7. 实验效果与命名问题

1. **Fig.3:** **中等质量数据**。在 HalfCheetah、Walker2d、Hopper 和 Ant 上，BEAR-QL 总体优于 BCQ、Naive RL（即 TD3）、BC 等基线，并且超过数据集的平均 return。BEAR 不只是模仿中等质量数据，而是能够在数据覆盖的动作范围内进一步改进策略。BCQ 的表现更接近行为克隆，而 TD3 容易受到 OOD action 的 Q 值误差影响。
2. **Fig.4：**在**更高维**的 Humanoid-v2 上，无论使用中等质量数据还是随机数据，BEAR-QL 都取得了最高且较稳定的 return。BEAR 的效果不局限于较简单的 MuJoCo 任务，在更高维状态和动作空间中仍然有效。
3. **Fig 5：随机数据与近最优数据**。BEAR 不一定在每个随机数据任务上都是最高，但它是对比方法中唯一能够同时稳定适应随机数据和近最优数据的方法。这说明只约束动作 support 比完全拟合行为策略密度更能适应不同的数据组成。
   1. **随机数据**：数据的动作覆盖广，TD3 在部分任务上也能取得不错结果；BCQ 因过度接近随机行为策略，难以实现明显改进。
   2. **近最优数据**：数据的动作覆盖窄，TD3 容易对 OOD action 产生错误高估并退化；BEAR 和 BCQ 通常能够接近数据生成策略的性能。
4. **Fig.6**: **消融实验**。BEAR 需要的是较宽松的 support matching，而不是精确的密度匹配。MMD 样本并非越多越好，约 4～5 个样本更符合这一目标。
   1. MMD 约束比 KL 约束更稳定，最终 return 也更高。KL 要求两个策略的概率密度接近，因此容易约束过强。
   2. 每侧使用约 4 个 MMD 动作样本，整体略优于使用 10 个样本。

![image-20261208122558160](img/image-20261208122558160.png)

**为什么有时叫 BEAR，有时叫 BEAR-QL？**

BEAR 是 *Bootstrapping Error Accumulation Reduction* 的总体思想；BEAR-QL 是论文 Algorithm 1 给出的具体 Q-learning/actor-critic 实现。论文正文和图例混用了两个名字，并不代表两个不同算法。

**Naive RL 是不是 TD3？**

是。Section 6 明确说明 naive off-policy RL baseline 使用的是 **TD3**。图中写成 Naive RL，是为了强调“没有任何 offline-specific constraint 的标准 off-policy RL”，但具体实验实现就是 TD3。

实验使用 MuJoCo 连续控制任务、每条曲线 5 个随机种子，并考察三类静态数据：

- **Medium-quality data**：来自部分训练策略的一百万条 transition。BEAR-QL 在 HalfCheetah、Walker2d、Hopper、Ant 上明显优于 TD3、BCQ 和 BC。
- **Random data**：TD3 有时也能工作，因为随机数据覆盖的动作更广，OOD action 问题较弱；BCQ 因约束太强，表现接近行为克隆。BEAR 能从随机数据中筛选高价值动作。
- **Near-optimal data**：BCQ 表现较好，TD3 容易因狭窄数据 support 和 Q 外推而失败；BEAR 基本匹配数据生成策略的最优 return。
- **Humanoid-v2**：BEAR 在 medium-quality 和 random data 上也优于论文比较的方法。
- **消融**：MMD 在 medium-quality data 上比 KL constraint 更稳定；约
$$
4\sim5
$$
个 MMD 样本通常略优于
$$
10
$$
个样本，支持“小样本 MMD 更像 support constraint、较少像完整密度匹配”的解释。

#### 8. 局限与阅读结论

- MMD 只是 support matching 的启发式近似，没有严格保证 actor 永远不产生 OOD action。
- 条件 VAE 的质量直接决定约束是否可信；多峰行为策略或高维动作下可能出现 mode dropping。
- 训练时间过长时性能仍可能下降，论文也承认缺少可靠的 offline early stopping/validation 指标。
- 对多个行为策略混合形成的数据集，仅约束动作分布可能过于保守；论文没有直接约束状态分布。
- 实验主要是 MuJoCo，尚不足以证明方法能扩展到复杂视觉输入和真实机器人数据。

最值得保留的工程认识是：**BEAR 并不是换了一套 TD3/SAC critic，而是在 target action selection 和 actor update 两处阻止策略利用 critic 的 OOD 外推误差。** 它后续被更简洁的 conservative value estimation 方法部分取代，但“offline RL 的核心危险来自策略对 OOD action 的错误高估”这一判断，成为了之后大量 offline RL 工作的共同出发点。

#### 9、代码

D3RL库提供了BEAR的实现，但在SQUARE任务上的尝试没有能够收敛。

官方代码[这里](https://github.com/aviralkumar2907/BEAR)

关于两个分布的散度度量方法，[这里有个脚本](code/divergence.py)演示KL MMD等三种散度