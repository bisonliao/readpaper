### actor 的最大对数似然怎样计算

#### 1. 先明确训练样本是什么

假设离线数据只取出一个样本，因此 batch 大小为一。状态是网络输入，离线数据中记录的二维动作是监督标签：

$$
s=s_{\mathrm{data}},
$$

$$
a_{\mathrm{data}}=
\begin{bmatrix}
a_1\\
a_2
\end{bmatrix}.
$$



actor 输入这个状态，输出一个二维动作概率分布。为了便于手算，先假设策略是二维对角高斯分布，即两个动作维度在给定状态后条件独立：


$$

\pi_\phi(a\mid s)
=
\mathcal{N}\!\left(
a;\,
\mu_\phi(s),
\mathrm{diag}\!\left(\sigma_1^2,\sigma_2^2\right)
\right).

$$



actor 输出四个量：两个动作维度的均值，以及两个动作维度的标准差。工程实现一般输出标准差的对数，再通过指数函数或其他正值变换得到标准差。
$$
\mu_\phi(s)=
\begin{bmatrix}
\mu_1\\
\mu_2
\end{bmatrix},
\qquad
\sigma_phi(s)=
\begin{bmatrix}
\sigma_1\\
\sigma_2
\end{bmatrix}.
$$

#### 2. 最大对数似然到底在最大化什么

目标不是让 actor 输出的一个采样动作等于数据动作，而是提高 actor 在该状态下给数据动作分配的概率密度：

$$
\max_\phi\log\pi_\phi(a_{\mathrm{data}}\mid s).
$$

优化器通常执行梯度下降，因此代码中写成最小化负对数似然：

$$
\mathcal L_{\mathrm{BC}}
=-\log\pi_\phi(a_{\mathrm{data}}\mid s).
$$

对于二维对角高斯，联合概率密度等于两个维度概率密度的乘积，所以联合对数概率等于两个维度对数概率之和：

$$
\log\pi_\phi(a_{\mathrm{data}}\mid s)
=\sum_{d=1}^{2}
\left[
-\frac{1}{2}
\left(\frac{a_d-\mu_d}{\sigma_d}\right)^2
-\log\sigma_d
-\frac{1}{2}\log(2\pi)
\right].
$$

因此，即使 batch 大小为一，策略的对数概率也是一个标量：先分别计算两个动作维度的对数概率，再把它们相加。框架中的多元分布对象通常会自动完成这个求和。

直观的理解上式，要让等号左边尽量大，那就要让每个动作维度上做到： 

1. 策略输出的均值逼近示范数据里的动作值
2. 策略输出的标准差尽量小；但标准差不能无限缩小，否则均值尚有误差时梯度会爆炸，均值完全拟合时损失又会通过标准差塌缩而无限下降。

#### 3. 二维动作、batch 大小为一的完整数值例子

假设离线数据动作是：

$$
a_{\mathrm{data}}=
\begin{bmatrix}
0.8\\
-0.4
\end{bmatrix}.
$$

actor 在这个状态下输出：

$$
\mu_phi(s)=
\begin{bmatrix}
0.5\\
-0.2
\end{bmatrix},
\qquad
\sigma_phi(s)=
\begin{bmatrix}
0.5\\
0.25
\end{bmatrix}.
$$

第一个动作维度的标准化误差为：

$$
\frac{0.8-0.5}{0.5}=0.6.
$$

对应的对数概率为：

$$
\log p(a_1\mid s)
=-\frac{1}{2}(0.6)^2-log(0.5)-\frac{1}{2}\log(2\pi)
\approx -0.4058.
$$

第二个动作维度的标准化误差为：

$$
\frac{-0.4-(-0.2)}{0.25}=-0.8.
$$

对应的对数概率为：

$$
\log p(a_2\mid s)
=-\frac{1}{2}(-0.8)^2-log(0.25)-\frac{1}{2}\log(2\pi)
\approx 0.1474.
$$

两个维度相加，得到这个二维数据动作的联合对数概率：

$$
\log\pi_\phi(a_{\mathrm{data}}\mid s)
\approx -0.4058+0.1474
=-0.2584.
$$

所以普通行为克隆损失为：

$$
\mathcal L_{\mathrm{BC}}
=-\log\pi_\phi(a_{\mathrm{data}}\mid s)
\approx 0.2584.
$$

第二个维度的对数概率可以为正，因为连续分布使用的是概率密度，密度可以大于一；真正样本点的概率仍然为零，对一个有限区间积分得到的概率才不会超过一。

如果暂时只观察均值参数，对数似然对均值的梯度为：

$$
\frac{\partial\log\pi_\phi(a_{\mathrm{data}}\mid s)}
{\partial\mu_d}
=\frac{a_d-\mu_d}{\sigma_d^2}.
$$

这个例子中：


$$
\nabla_{\mu}\log\pi_\phi(a_{\mathrm{data}}\mid s)
=\begin{bmatrix}
1.2\\
-3.2
\end{bmatrix}.
$$

最大化对数似然会把第一个均值向上推、把第二个均值向下推，也就是让策略均值靠近离线数据动作。标准差也会被共同优化：误差较大时保留适当宽度，误差较小时倾向提高数据动作附近的密度。




