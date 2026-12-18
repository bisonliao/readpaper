**REVISITING BEHAVIOR REGULARIZED ACTOR-CRITIC**

Workshop at ICLR 2023（审稿强度低于 ICLR 主会）, from Tinkoff AI（开发过 CORL 研究库，与 DeepMind、OpenAI、Berkeley 等综合性头部团队相比，其品牌和领域覆盖面也明显更小），**算法原创性中等偏低，工程和基准价值较高，证据强度中等**



**一句话描述：**ReBRAC 的核心贡献不是发明复杂的新目标，而是以 BRAC / TD3+BC 为骨架，把 actor 与 critic 的行为正则分开调节，再系统加入更深网络、critic LayerNorm、大 batch、学习率调节和长时域任务的折扣因子修正。作者据此说明：offline RL 中看似次要的实现选择与超参数，足以决定一个简单算法能否达到强基线乃至 SOTA。BRAC算法来自google research团队，发表在ICLR2020。

#### 1. 背景：offline RL 的真正困难不只在“算法名字”

##### 1.1 Offline RL 的基本矛盾

标准强化学习把问题写成马尔可夫决策过程：

$$
\mathcal{M}=(\mathcal{S},\mathcal{A},P,R,\gamma),
\qquad
\max_{\pi}\;\mathbb{E}_{\pi}\left[\sum_{t=0}^{\infty}\gamma^t R(s_t,a_t)\right].
$$

在线强化学习可以一边与环境交互，一边修正价值估计；offline RL 只能使用固定数据集：

$$
\mathcal{D}=\{(s,a,r,s',\hat a')\}.
$$

因此，策略一旦选出数据分布之外的动作，critic 就可能对没有数据支持的状态-动作对产生过高估计，actor 又会进一步利用这种误差，形成“分布外动作 -> 价值外推误差 -> 策略继续偏离数据”的正反馈。

解决这一问题的一条直接路线是行为正则：限制当前策略不要离数据中的行为策略太远。BRAC、TD3+BC 都属于这条路线。

##### 1.2 BRAC：同时可以约束 actor 和 critic

BRAC 的 actor 目标可以概括为：在提高价值的同时，惩罚策略动作与数据动作之间的差异。

$$
\pi^{\star}
=
\arg\max_{\pi}
\mathbb{E}_{(s,a)\sim\mathcal{D}}
\left[
Q_{\theta}(s,\pi(s))
-\alpha F(\pi(s),a)
\right].
$$

BRAC 的 critic 也可以在 Bellman target 中加入行为偏离惩罚：

$$
\theta^{\star}
=
\arg\min_{\theta}
\mathbb{E}
\left[
\left(
Q_{\theta}(s,a)
-
\left[
r+\gamma
\left(
Q_{\theta}(s',a')-\alpha F(a',\hat a')
\right)
\right]
\right)^2
\right],
\qquad
a'\sim\pi(s').
$$

这里的 $$F$$ 衡量策略动作分布与数据动作分布的差异。原始 BRAC 比较过 KL divergence、Kernel MMD、Wasserstein distance，但没有发现一种距离在所有任务上稳定占优；并且其主要实验通常只开启 actor 或 critic 一侧的正则，即只有一侧的系数非零。

随后 TD3+BC 证明了一个很朴素的选择就能工作：直接用均方误差约束 actor，使 TD3 能用于 offline 数据。

$$
F(\pi(s),a)=\lVert \pi(s)-a\rVert_2^2.
$$

```
我突然有个困惑：BRAC算法，同时可以约束 actor 和 critic，我看了critic的损失函数里的约束项，等同actor的损失函数约束，只是系数可以不同。critic损失函数里约束项的反向传播的梯度，只影响actor的神经网络的更新吧？ 因为约束项的计算只和actor有关呀。所以critic的损失函数里的约束项没有实际的意义？
```

```
你的梯度判断基本正确：critic 更新时，目标值里的行为约束项通常被当作常数(梯度detached)，不会通过这一步反向传播去更新 actor；如果 actor 和 critic 分开优化，它也不会直接产生 actor 梯度。

但这不代表 critic 约束没有作用。它会改变 critic 要拟合的 Bellman target：策略在下一状态选出的动作若偏离数据动作，目标价值就会被扣低；这个较保守的价值再经 Bellman 更新向前传播，减少 critic 对分布外动作的乐观估计。之后 actor 更新时会读取这个 critic 的 Q 值，因此 critic 约束会**间接影响 actor**。

所以两种约束作用位置不同：actor 约束直接让策略贴近数据；critic 约束则改变价值学习的目标、塑造 critic。公式里看起来都在比较策略动作与数据动作，但一个直接进入策略目标，另一个进入 critic 的 TD target，不能因为它不直接更新 actor 就认为它没有意义。

如果只是给损失整体加一个与参数无关的常数，它对参数的梯度为零，梯度不会改变，因为常数对前向传播过程中的任何自变量求导都是0。但 ReBRAC/BRAC 的 critic 约束不是在整个损失末尾单独加一个常数，而是先改变 Bellman target，再计算平方误差。它不直接提供一条梯度路径，却通过改变 critic 要拟合的目标值，改变了实际梯度方向和大小。
```



##### 1.3 论文重新审视的三类“小改动”

论文黄底部分反复强调三条研究线索：

1. **更深的网络**：早期 BRAC、TD3+BC 多使用三层网络，后续 CQL、SAC-N 等方法常使用四层网络。
2. **Layer Normalization**：它在深度学习与 online RL 中很常见，在 offline RL 中也逐渐表现出稳定 critic、抑制价值外推的作用。
3. **更大 batch 与更细致的训练配方**：大 batch、匹配的学习率和超参数搜索可能显著改变结果，但此前常被当成实现细节。

作者真正想回答的不是“能否再设计一个更复杂的 offline RL 算法”，而是：**现有复杂方法的优势，有多少来自核心算法创新，又有多少来自网络结构、归一化、batch size、学习率、折扣因子和调参力度？**

#### 2. 问题：简单算法的上限是否被低估了

##### 2.1 论文的核心研究问题

论文把问题收敛为三点：

- 只对 BRAC / TD3+BC 做少量、容易实现的修改，能否达到现代 offline RL 方法的水平？
- actor 行为约束与 critic 行为约束是否应共享同一个强度？
- 深度、LayerNorm、大 batch、学习率和折扣因子这些“工程选择”，各自贡献有多大？

这也是论文标题中 “Revisiting” 的含义：作者不是否定 BRAC，而是认为 BRAC 这条简单路线没有在现代训练配方下被公平地重新评估。

##### 2.2 批注问题：ensemble-based 是否就是多个 critic 取最小值？

**不完全是。** 需要区分“标准 TD3 的双 critic”与论文语境中的“大规模 critic ensemble”。

- TD3 本身有两个 critic，并在计算 target 时取较小值，以减轻过估计。ReBRAC 继承了这一点，但论文仍把它归为 **ensemble-free**。
- 论文中的 **ensemble-based** 特指使用数量明显更多、相对独立的 critic 成员来表达不确定性或增强保守性的算法。例如 SAC-N 某些任务使用多达 500 个 critic，EDAC 使用约 50 个，RORL 最多约 20 个，MSG 在 AntMaze 上可使用 64 个。
- “取最小值”是 ensemble 方法中常见的悲观聚合方式，但不是 ensemble-based 的定义。不同算法还可能采用随机子集最小值、均值、分歧正则或成员独立 target。定义上的关键是**多个独立成员构成的显式 ensemble**，而不是聚合算子一定为最小值。

所以，“至少两个 critic 并取最小值”更准确地描述了 TD3 的 clipped double-Q 技巧；它不足以区分本文所说的 ensemble-based 与 ensemble-free。本文的命名实际是在区分“标准双 critic 的 TD3”与“额外扩展出的较大 Q ensemble”。

#### 3. 方法：从 BRAC 到 ReBRAC

##### 3.1 两个独立的行为正则系数

ReBRAC 建立在 TD3 上，actor 目标为：

$$
\pi^{\star}
=
\arg\max_{\pi}
\mathbb{E}_{(s,a)\sim\mathcal{D}}
\left[
Q_{\theta}(s,\pi(s))
-\beta_1\lVert \pi(s)-a\rVert_2^2
\right].
$$

critic 目标为：

$$
\theta^{\star}
=
\arg\min_{\theta}
\mathbb{E}
\left[
\left(
Q_{\theta}(s,a)
-
\left[
r+\gamma
\left(
Q_{\theta}(s',a')
-\beta_2\lVert a'-\hat a'\rVert_2^2
\right)
\right]
\right)^2
\right],
\qquad
a'\sim\pi(s').
$$

各项含义如下：

- $$a$$ 是数据集中状态 $$s$$ 对应的行为动作；actor penalty 阻止当前策略偏离它。
- $$a'$$ 是当前策略在下一状态 $$s'$$ 产生的动作；$$\hat a'$$ 是数据中下一状态附近记录的行为动作。
- $$\beta_1$$ 控制 actor 行为克隆约束，决定“追求高价值”和“贴近数据”之间的平衡。
- $$\beta_2$$ 在 critic target 中直接扣除下一动作的行为偏离，使偏离数据的动作得到更悲观的 target。

关键设计是让 $$\beta_1$$ 与 $$\beta_2$$ 分开调节。actor 需要多大程度贴近数据，与 critic 应对分布外动作多悲观，并没有理由必须相同。原始 BRAC 用统一形式表达两类约束，ReBRAC 则把它们解耦。

当 critic 正则关闭时：

$$
\beta_2=0,
$$

该目标退化为 TD3+BC。由此可见，ReBRAC 可以理解为“TD3+BC + critic 侧行为正则 + 一套重新校准的训练配方”。

##### 3.2 按 TD3 实现展开 critic target

论文公式用单个 $$Q$$ 简写；按 TD3 的双 critic 实现展开，target 可理解为：

$$
y
=
r
+\gamma
\left[
\min_{i\in\{1,2\}}
Q_{\bar\theta_i}(s',a')
-\beta_2\lVert a'-\hat a'\rVert_2^2
\right].
$$

两个 critic 分别拟合：

$$
\mathcal{L}_{Q_i}
=
\mathbb{E}_{\mathcal{D}}
\left[
\left(Q_{\theta_i}(s,a)-y\right)^2
\right],
\qquad i\in\{1,2\}.
$$

这里有两层“悲观性”：TD3 的双 critic 最小值抑制过估计，ReBRAC 的 critic 行为惩罚进一步降低偏离数据动作的 target。前者并不使 ReBRAC 在本文分类中成为 ensemble-based，原因见前面的批注回答。

##### 3.3 Q 值归一化

ReBRAC 沿用 TD3+BC 的做法，在 actor loss 中对 Q 项进行尺度归一化。直觉上，不同环境的奖励尺度和 Q 值量级差异很大；如果直接用固定的 $$\beta_1$$，同一个系数可能在一个环境里几乎不起作用，在另一个环境里又完全压过价值项。

可把归一化后的 actor 目标理解为：

$$
\max_{\pi}
\mathbb{E}_{\mathcal{D}}
\left[
\lambda Q_{\theta}(s,\pi(s))
-\beta_1\lVert\pi(s)-a\rVert_2^2
\right],
$$

其中 $$\lambda$$ 根据当前 batch 的 Q 值尺度自适应设置。其作用不是改变最优动作的理论定义，而是让行为正则系数在不同环境间更可调、更稳定。

##### 3.4 训练配方中的四个关键改动

| 组件 | 早期 BRAC / TD3+BC 常见设置 | ReBRAC 设置 | 作用 |
|---|---:|---:|---|
| 网络深度 | 三层 | actor 与 critic 均为四层 | 提高函数拟合能力 |
| critic 归一化 | 通常没有 | critic 每层之间加入 LayerNorm | 稳定训练，抑制异常价值外推 |
| batch size | 256 | 1024 | 降低梯度噪声，配合更大学习率加快收敛 |
| 行为正则 | actor 单侧或统一系数 | actor / critic 分别使用独立系数 | 分开控制策略贴近数据与 target 悲观性 |

通用超参数为：Adam 优化器、隐藏维度 256、四层网络、ReLU、soft target 更新系数：

$$
\tau=5\times 10^{-3}.
$$

locomotion 默认学习率为：

$$
10^{-3},
$$

AntMaze 则分别搜索 actor 与 critic 学习率。

##### 3.5 为什么 AntMaze 要单独增大折扣因子

AntMaze 的 episode 最长可达 1000 步，而且奖励稀疏，往往只在终点出现。使用常见折扣因子时，终点奖励传回 episode 开头的权重约为：

$$
0.99^{1000}\approx 4\times 10^{-5}.
$$

即使作者把 AntMaze 奖励乘以 100，信号仍然非常弱。把折扣因子增大后：

$$
0.999^{1000}\approx 0.36.
$$

因此 ReBRAC 在 locomotion 使用：

$$
\gamma=0.99,
$$

在 AntMaze 使用：

$$
\gamma=0.999.
$$

这不是一个无关紧要的调参：消融实验表明，AntMaze 改回默认折扣因子后，平均分从 90.5 降到 46.2，下降约 48%。它说明长时域稀疏奖励任务首先需要解决“奖励能否传播回来”，否则再精细的行为正则也可能没有足够学习信号。

#### 4. 效果：简单配方能达到什么水平

##### 4.1 实验设置

| 任务族 | 数据版本 | 训练步数 | 每次评估 episode | 随机种子 |
|---|---:|---:|---:|---:|
| D4RL locomotion | v2 | 100 万 | 10 | 4 |
| D4RL AntMaze | v1 | 100 万 | 100 | 4 |

locomotion 覆盖 HalfCheetah、Hopper、Walker2d 的 medium、medium-replay、medium-expert，共 9 个数据集；AntMaze 使用全部 6 个数据集。实现采用 JAX，训练硬件为 V100 / A100。

作者对每个数据集单独搜索行为正则系数；AntMaze 还单独搜索 actor / critic 学习率，并把奖励乘以 100。这些设置对理解结果非常重要：ReBRAC 的成绩来自“算法目标 + 训练配方 + 逐任务调参”的整体，而不是只增加了一个 critic penalty。

##### 4.2 主结果

| 基准 | ReBRAC 平均分 | 主要对比 | 结论 |
|---|---:|---|---|
| locomotion | 90.9 | BPPO 83.4，CNF 81.8，CQL 77.5；RORL 96.7 | ReBRAC 是表中平均分最强的 ensemble-free 方法，但仍低于最强大型 ensemble |
| AntMaze | 90.5 | MSG 83.6，BPPO 80.5，RORL 65.2 | ReBRAC 平均分为全表最高，且显著超过 ensemble-free 与 ensemble-based 基线 |

更细地看：

- 在 AntMaze 6 个任务中，ReBRAC 在 4 个任务上取得全表最高分；另外 2 个任务由 MSG 取得最高分。
- ReBRAC 在 AntMaze 的 6 个任务上都是最强 ensemble-free 方法。
- locomotion 上，ReBRAC 的优势主要体现在平均表现强且实现规模小；它并非每个单项都击败 RORL、SAC-N、EDAC。
- 结果支持论文摘要中的主张：一个 ensemble-free、基于 TD3 的简洁方法，通过少量结构修改和认真调参，可以达到或接近 SOTA。

##### 4.3 批注问题：为什么表里有多个 bold 和 red？

表注的规则是：

- **bold**：该任务行在所有算法中的最高分；
- **red**：该任务行在 ensemble-free 算法中的最高分。

这里的“best scores”是**按每一个 task row 分别评选**，不是整张表只选一个全局最高值。表 1 有 9 个任务行和一个 Average 行，因此整张表自然会出现多处 bold 和多处 red。

对单独一行而言，在没有并列时通常只有一个 overall winner 和一个 ensemble-free winner；但还要注意两点：

1. 如果 overall winner 本身就是 ensemble-free，同一个单元格会同时满足 bold 与 red，看起来是“红色且加粗”，不是两个不同 winner。
2. 一个单元格写的是“均值加减标准差”，整串数字共用同一种颜色和字重；它仍然只是一个结果，不是多个 best。

因此你的直觉“每个任务行每类应只有一个 best”是对的；论文中出现很多强调，是因为规则对每个任务行独立应用，而不是只对整张表应用一次。若存在精确并列，才可能在同一类别中同时强调多个单元格。

##### 4.4 消融实验揭示了什么

表 3 的跨任务平均结果如下：

| 变体 | locomotion | AntMaze | 全部任务 | 相对完整 ReBRAC |
|---|---:|---:|---:|---:|
| TD3+BC，论文报告 | 75.2 | 27.3 | 56.0 | - |
| TD3+BC，作者复现 | 62.9 | 22.7 | 46.8 | - |
| TD3+BC，重新调参 | 78.6 | 47.2 | 66.1 | 下降 27% |
| ReBRAC，不修改 AntMaze 折扣因子 | - | 46.2 | - | AntMaze 下降 48% |
| ReBRAC，无 LayerNorm | 57.3 | 0.0 | 52.9 | 下降 41% |
| ReBRAC，无额外网络层 | 85.8 | 17.6 | 51.5 | 下降 43% |
| ReBRAC，无 actor penalty | 21.7 | 13.9 | 18.6 | 下降 79% |
| ReBRAC，无 critic penalty | 88.1 | 62.3 | 77.8 | 下降 14% |
| ReBRAC，无大 batch | 86.9 | 60.5 | 76.4 | 下降 15% |
| 完整 ReBRAC | 90.8 | 90.5 | 90.7 | 基准 |

可以得到四个层次的结论：

1. **actor penalty 是根基。** 去掉后总平均下降 79%，说明在固定数据上约束策略偏移仍是最核心的安全阀。
2. **LayerNorm 与网络深度不是装饰。** 去掉任一项都会使总平均下降约 41% 到 43%；AntMaze 对它们尤其敏感，无 LayerNorm 时平均分直接为 0。
3. **critic penalty 与大 batch 是显著增益项。** 去掉后总平均分别下降 14% 和 15%，没有 actor penalty 那么致命，但对 AntMaze 的影响很大。
4. **不是“只要把 TD3+BC 调好就行”。** 调参后的 TD3+BC 总平均为 66.1，仍明显低于完整 ReBRAC 的 90.7，说明结构和损失修改确实有独立贡献。

同时，`TD3+BC，作者复现` 低于原论文报告，也提醒我们：offline RL 对实现细节、评估协议和随机性非常敏感，单一代码库中的受控对比比跨论文抄表更可信。

##### 4.5 超参数敏感性

locomotion 的搜索范围为：

$$
\beta_1\in\{0.001,0.01,0.05,0.1\},
$$

$$
\beta_2\in\{0,0.001,0.01,0.1,0.5\}.
$$

AntMaze 使用更小、更细的范围：

$$
\beta_1\in\{0.0003,0.0005,0.001,0.002,0.003\},
$$

$$
\beta_2\in\{0,0.0001,0.0005,0.001\}.
$$

附录的 uniform policy selection 实验显示，大约需要在线评估 10 个候选策略，才较有把握达到 ensemble-free SOTA。这一结果一方面说明 ReBRAC 存在相对宽的高性能区域，另一方面也暴露出 offline RL 的现实难题：如果完全禁止在线交互，就很难用真实回报选择行为正则和学习率。

#### 5. 如何评价这篇论文

##### 5.1 最有价值的贡献

- **把研究焦点从“新算法模块”拉回受控实验。** 论文证明，深度、归一化、batch size、学习率和折扣因子足以产生几十个百分点的差异。
- **给出一个很强的简单基线。** ReBRAC 便于实现、没有大型 critic ensemble 的显存与计算负担，适合作为后续 offline RL 论文必须认真比较的基线。
- **消融设计较有说服力。** 作者不仅比较完整方法，还复现原 TD3+BC、重新调节 TD3+BC，并逐个关闭 ReBRAC 组件，从而区分“实现差异”“调参收益”和“方法组件收益”。
- **AntMaze 的折扣因子解释清楚。** 它把长时域稀疏奖励中的信号传播问题用直接的数量级计算说明，比笼统说“更大的折扣因子更好”更有解释力。

##### 5.2 需要保留的判断

- **逐数据集调参较重。** actor / critic 正则、学习率都针对数据集选择，主结果不能理解为一套完全固定的默认配置在所有任务上直接泛化。
- **模型选择依赖在线评估。** 附录显示约需评估多个候选策略；在严格 offline 场景中，这种选择信息未必可得。
- **基准范围有限。** 实验集中于 D4RL locomotion 与 AntMaze，没有验证像素输入、真实机器人数据、离散动作或显著不同的数据质量分布。
- **统计规模有限。** 主结果使用 4 个随机种子；locomotion 每次只评估 10 个 episode，某些高方差任务仍可能需要更强的统计检验。
- **跨论文数值未必完全同协议。** 部分 baseline 结果来自其他论文，而且数据版本、代码库和评估细节可能不同。
- **“计算开销小”只针对单次训练结构。** ReBRAC 没有大型 ensemble，单次训练确实轻量；但逐任务超参数搜索的总实验成本并不小。
- **“ensemble-free”是论文约定。** ReBRAC 仍继承 TD3 的双 critic；这里的 ensemble-free 应理解为“不使用额外的大型 Q ensemble”。

#### 6. 最终脉络：背景 -> 问题 -> 方法 -> 效果

**背景：** Offline RL 的主要风险是固定数据之外的动作导致价值外推误差。BRAC / TD3+BC 用行为正则约束策略，是一条简单但可能被低估的路线。与此同时，更深网络、LayerNorm 和大 batch 已在相关工作中零散出现，却缺少统一评估。

**问题：** 现代 offline RL 的提升究竟需要复杂的新算法，还是简单基线在现代训练配方下也能达到同等水平？actor 与 critic 的行为约束是否应分别控制？工程选择在最终成绩中占多大比重？

**方法：** ReBRAC 以 TD3+BC 为基础，用均方误差同时约束 actor 和 critic，并用两个独立系数控制；再加入 Q 值归一化、四层 actor / critic、critic LayerNorm、1024 大 batch、匹配的学习率，以及 AntMaze 上更大的折扣因子。

**效果：** ReBRAC 在 D4RL locomotion 上取得 90.9 的平均分，成为表中最强的 ensemble-free 平均结果；在 AntMaze 上取得 90.5，超过表中 ensemble-based 与 ensemble-free 基线。消融进一步说明，actor penalty 是基础，LayerNorm、深度和 AntMaze 的折扣因子是决定性因素，critic penalty 与大 batch 提供稳定的额外收益。

这篇论文最值得记住的不是某一个公式，而是一个实验方法论：**在把强基线的网络、归一化、优化、时域尺度和超参数选择做扎实之前，不应轻易把性能提升全部归因于更复杂的算法设计。**

#### 7 代码

没有找到ReBRAC的代码，但是有[BRAC官方代码](https://github.com/google-research/google-research/tree/master/behavior_regularized_offline_rl)，既然来自google research团队，那必然是基于tensorflow的。

