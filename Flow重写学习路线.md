# FlashFlowDock Flow 重写学习路线

这份文档的目标不是马上完整复现 FlashFlowDock，而是按难度递增的顺序重写核心模块。重点是先理解 flow matching 和坐标速度场，再逐步加入分子图、pocket conditioning、EGNN，最后再回到当前仓库的 GVP 异构图实现。

## 0. 先明确当前模型里的 dynamics 做什么

当前仓库中的 `dynamics` 是 flow matching 的时间条件向量场预测器。

训练时：

```python
z_t = (1 - t) * z0 + t * z1
target_vel = (z1 - z0) / scale
pred_vel = dynamics(z_t, h, pocket, t)
loss = mse(pred_vel, target_vel)
```

采样时：

```python
z_{t + dt} = z_t + dt * scale * pred_vel
```

所以它不是传统 DDPM 里预测噪声 `epsilon` 的去噪网络，而是预测从 prior 状态流向真实配体构象的速度场。可以把它理解成这个模型的去噪主干，但更准确的说法是 coordinate flow 的 vector field network。

当前默认实现是：

- `FlashFlow` 调用 `DynamicsHetero`
- `DynamicsHetero` 构建 ligand/pocket 异构图
- backbone 目前只实现了 `gvp`
- 输出 ligand 节点上的 3D vector，作为 `pred_ligand["vel"]`

## 1. 第一阶段：2D toy flow matching

目标：只理解 flow matching，不碰分子、不碰 GNN。

建议任务：

- 写一个二维 toy 数据集，例如 Gaussian to two moons、Gaussian to ring、Gaussian to Swiss roll。
- 用 MLP 输入 `(z_t, t)`，输出二维速度 `v_pred`。
- 训练目标是拟合 `z1 - z0`。
- 用 Euler 积分从 Gaussian sample 到目标分布。

最小公式：

```python
z0 = torch.randn_like(z1)
t = torch.rand(batch_size, 1)
zt = (1 - t) * z0 + t * z1

target_vel = z1 - z0
pred_vel = mlp(torch.cat([zt, t], dim=-1))
loss = ((pred_vel - target_vel) ** 2).mean()
```

采样：

```python
z = torch.randn(n, 2)
for step in range(n_steps):
    t = torch.full((n, 1), step / n_steps)
    v = mlp(torch.cat([z, t], dim=-1))
    z = z + v / n_steps
```

检查点：

- 能画出从噪声分布逐渐流向目标分布的过程。
- 能解释 `z0`、`z1`、`zt`、`target_vel` 分别是什么。
- 能解释为什么采样时是积分速度场，而不是一步还原样本。

## 2. 第二阶段：ligand-only coordinate flow

目标：把 2D flow 扩展到 3D 配体坐标，但先不加 pocket。

输入：

```text
x_t: 当前时间的 ligand atom coordinates, shape = [n_atoms, 3]
h: atom type one-hot
t: time
mask: batch index
```

输出：

```text
vel: 每个 ligand atom 的 3D velocity, shape = [n_atoms, 3]
```

建议先做最小版本：

- 不预测 atom type。
- 不预测 bond type。
- 不加 self-conditioning。
- 不加 pocket。
- 只训练坐标速度 loss。

核心 loss：

```python
z0_x = torch.randn_like(x1)
zt_x = (1 - t[mask]) * z0_x + t[mask] * x1

target_vel = (x1 - z0_x) / scale
pred_vel = model(zt_x, atom_type, t, mask)
loss = ((pred_vel - target_vel) ** 2).sum(dim=-1)
loss = scatter_mean(loss, mask).mean()
```

检查点：

- 模型能在小数据上 overfit。
- 采样后的分子坐标大致靠近训练构象。
- 平移输入坐标后，输出 velocity 应该相应平移不变或等变，取决于你的网络设计。

## 3. 第三阶段：ligand-only EGNN

目标：用 EGNN 替换简单 MLP/GNN，让网络具备 3D 几何等变性。

建议 EGNN 输入：

```text
h_i = atom_type_i + time_embedding_t
x_i = x_t_i
edge_attr_ij = bond_type_ij + distance_rbf_ij
```

典型 EGNN message：

```text
m_ij = phi_e(h_i, h_j, ||x_i - x_j||^2, edge_attr_ij)
h_i' = phi_h(h_i, sum_j m_ij)
x_i' = x_i + sum_j (x_i - x_j) * phi_x(m_ij)
```

这里可以有两种输出方式：

1. 把 `x_i' - x_i` 当作 `vel`。
2. 不直接更新坐标，而是显式预测 `vel_i = sum_j (x_i - x_j) * phi_x(m_ij)`。

第二种更贴近当前 FlowDock 的 dynamics 接口，因为它需要输出 velocity。

建议模块：

```text
model/egnn.py
model/dynamics_egnn.py
```

先不要改 `DynamicsHetero`，先让 EGNN 在独立脚本里跑通。

检查点：

- EGNN ligand-only 版本能训练并采样。
- 对整个分子做旋转，输出 velocity 也跟着旋转。
- 对整个分子做平移，输出 velocity 不应因为绝对坐标改变而异常变化。

## 4. 第四阶段：加入 pocket conditioning

目标：让配体生成/对接过程受到 pocket 条件影响。

先做简单同构图版本：

```text
node = ligand atom 或 pocket node
node_type = ligand / pocket
x = ligand atom coordinate 或 pocket coordinate
h = atom/residue feature + node_type embedding + time
```

边可以分三类：

```text
ligand-ligand
pocket-pocket
ligand-pocket
```

但是实现上可以先拼成一个普通图，再用 `edge_type` embedding 区分。

关键约束：

- 只对 ligand 节点输出 velocity。
- pocket 节点作为条件，坐标不更新。
- cross edge 用距离 cutoff，例如 10A。

伪代码：

```python
h_all = torch.cat([h_ligand, h_pocket], dim=0)
x_all = torch.cat([x_ligand_t, x_pocket], dim=0)
edges, edge_attr = build_ligand_pocket_graph(...)

vel_all = egnn(h_all, x_all, edges, edge_attr, mask)
vel_ligand = vel_all[:n_ligand]
```

检查点：

- pocket 不参与 loss。
- pocket 坐标固定。
- ligand velocity 会随着 pocket 几何变化而变化。

## 5. 第五阶段：异构图版本 EGNN

目标：逐步接近当前 `DynamicsHetero` 的结构。

当前 GVP 版本显式区分：

```text
('ligand', '', 'ligand')
('pocket', '', 'pocket')
('ligand', '', 'pocket')
('pocket', '', 'ligand')
```

EGNN 可以先不做完整 hetero module，而是在 edge feature 里加入 edge type embedding：

```text
edge_type = ligand-ligand / pocket-pocket / ligand-pocket / pocket-ligand
```

如果后续需要更强表达能力，再为不同边类型使用不同的 message MLP：

```python
msg_ll = phi_ll(...)
msg_pp = phi_pp(...)
msg_lp = phi_lp(...)
msg_pl = phi_pl(...)
```

建议先实现共享 message MLP + edge type embedding，因为它更容易调试。

## 6. 第六阶段：补回 FlashFlowDock 的工程细节

等核心 flow 和 EGNN 都跑通后，再补这些内容：

- time RBF embedding
- distance RBF embedding
- ligand bond logits
- atom logits
- self-conditioning
- edge cutoff
- cycle count / spectral features
- pocket CA+ vector features
- confidence prediction
- virtual nodes

不要一开始就加这些功能。它们会增加实现复杂度，但不是理解 flow 的核心。

## 7. 最后再接回当前仓库

当独立 EGNN 版本跑通后，再考虑接入当前仓库。

推荐新增：

```text
model/egnn.py
model/dynamics_egnn.py
```

再让 `FlashFlow._init_model` 可以选择：

```python
backbone = "gvp"   # 当前默认
backbone = "egnn"  # 新增
```

需要兼容当前输出接口：

```python
pred_ligand = {
    "vel": vel,
    "logits_h": logits_h,
    "logits_e": logits_e,
}

pred_residues = {}
```

最小可用版本可以先只保证：

```python
pred_ligand = {
    "vel": vel,
    "logits_h": torch.zeros_like(h_ligand),
    "logits_e": torch.zeros_like(edge_ligand),
}
```

等坐标 flow 正常后，再逐步补 atom/bond prediction。

## 推荐总顺序

```text
1. 2D flow matching toy
2. ligand-only coordinate flow + MLP
3. ligand-only coordinate flow + 简单 GNN
4. ligand-only coordinate flow + EGNN
5. ligand + pocket 同构图 EGNN
6. ligand + pocket 异构边类型 EGNN
7. 加入 bond logits / self-conditioning / RBF 特征
8. 抽象 backbone，让 GVP 和 EGNN 都能接入 FlashFlow
9. 对比 GVP 与 EGNN 的训练稳定性和采样质量
```

## 每一阶段都应该保留的验证

每完成一个阶段，都建议写一个很小的 sanity check：

- shape check：输入输出维度正确。
- overfit check：在 1 到 4 个样本上 loss 能快速下降。
- equivariance check：旋转输入坐标后，velocity 也对应旋转。
- translation check：整体平移不改变相对几何判断。
- sampling check：Euler 积分不会产生 NaN，坐标尺度不会爆炸。

这些检查比一开始追求完整训练更重要。

## 判断是否该进入下一阶段

可以用下面标准决定是否继续：

```text
如果当前阶段不能 overfit，小数据都学不好，就不要加新功能。
如果当前阶段采样会 NaN，就先修数值稳定性。
如果当前阶段 shape 经常错，就先把 batch/mask/edge_index 整理清楚。
如果当前阶段 equivariance 不成立，就先检查坐标更新公式。
```

核心原则：先让最小系统工作，再逐步增加分子结构知识和工程功能。

