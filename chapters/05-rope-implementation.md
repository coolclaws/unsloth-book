# 第5章 RoPE 实现

旋转位置编码（Rotary Position Embedding, RoPE）是当代大语言模型中最主流的位置编码方案。从 LLaMA 到 Qwen，几乎所有主流开源模型都采用了 RoPE 及其变体。Unsloth 为 RoPE 提供了高度优化的 Triton 实现，在保证数值正确性的前提下显著提升了训练和推理的吞吐量。本章将从数学基础出发，逐步深入到 kernel 实现的每一个细节。

## 5.1 RoPE 的数学基础

RoPE 的核心思想是通过旋转变换将绝对位置信息编码到注意力计算中，同时使得内积天然具备相对位置感知能力。对于位置 $m$ 处的 $d$ 维向量 $\mathbf{x}$，RoPE 将其分为 $d/2$ 组二维子空间，每组应用一个旋转矩阵：

$$f(\mathbf{x}, m) = \begin{pmatrix} x_1 \cos m\theta_1 - x_2 \sin m\theta_1 \\ x_1 \sin m\theta_1 + x_2 \cos m\theta_1 \\ \vdots \\ x_{d-1} \cos m\theta_{d/2} - x_d \sin m\theta_{d/2} \\ x_{d-1} \sin m\theta_{d/2} + x_d \cos m\theta_{d/2} \end{pmatrix}$$

其中频率基底 $\theta_i = 10000^{-2i/d}$ 控制不同子空间的旋转速率。低频分量捕捉长距离依赖，高频分量编码局部位置关系。

在实际实现中，上述公式通常改写为等价的 "rotate_half" 形式：

$$f(\mathbf{x}, m) = \mathbf{x} \odot \cos(m\boldsymbol{\theta}) + \text{rotate\_half}(\mathbf{x}) \odot \sin(m\boldsymbol{\theta})$$

其中 `rotate_half` 将向量的前半和后半互换并对前半取负：$[x_1, ..., x_{d/2}, x_{d/2+1}, ..., x_d] \rightarrow [-x_{d/2+1}, ..., -x_d, x_1, ..., x_{d/2}]$。

## 5.2 标准实现的性能瓶颈

HuggingFace Transformers 中的标准 RoPE 实现通常包含以下步骤：

```python
def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    cos = cos[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    sin = sin[position_ids].unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```

这段代码的问题在于：`rotate_half` 创建了一个新的中间张量；乘法和加法各自是独立的算子调用；cos/sin 的 gather 操作产生非连续内存访问。对于 `[batch, heads, seq_len, head_dim]` 形状的张量，每个 token 的 RoPE 计算涉及 4 次全局显存读写和 2 个中间张量分配。在长序列场景下，这些开销累积成为可观的性能损失。

## 5.3 Unsloth 的 Triton RoPE Kernel

Unsloth 将整个 RoPE 变换融合到一个 Triton kernel 中，消除了中间张量和多次显存往返。

### 5.3.1 Kernel 核心实现

```python
@triton.jit
def _rope_embedding(
    Q, Q_row_stride,
    cos, cos_row_stride,
    sin, sin_row_stride,
    seqlen,
    head_dim: tl.constexpr,
    n_heads:  tl.constexpr,
    BACKWARD_PASS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_position = tl.program_id(0)
    group_head_position = tl.program_id(1)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    half_head_dim = head_dim // 2
    mask = col_offsets < half_head_dim

    # 加载 sin/cos（按序列位置索引，支持循环）
    sin1 = tl.load(sin + (row_position % seqlen) * sin_row_stride
                   + col_offsets, mask=mask, other=0)
    cos1 = tl.load(cos + (row_position % seqlen) * cos_row_stride
                   + col_offsets, mask=mask, other=0)

    # 反向传播时取负 sin
    if BACKWARD_PASS:
        sin1 = -sin1

    # 遍历当前 group 内的所有 head
    head_start = group_head_position * ROPE_GROUP_SIZE
    head_end = min(head_start + ROPE_GROUP_SIZE, n_heads)
    for k in range(head_start, head_end):
        offs_q1 = row_position * Q_row_stride + k * head_dim + col_offsets
        offs_q2 = offs_q1 + half_head_dim

        # 加载向量的前半和后半
        Q1 = tl.load(Q + offs_q1, mask=mask, other=0).to(tl.float32)
        Q2 = tl.load(Q + offs_q2, mask=mask, other=0).to(tl.float32)

        # 融合 rotate_half + 旋转
        new_Q1 = Q1 * cos1 - Q2 * sin1
        new_Q2 = Q2 * cos1 + Q1 * sin1

        tl.store(Q + offs_q1, new_Q1, mask=mask)
        tl.store(Q + offs_q2, new_Q2, mask=mask)
```

该 kernel 的设计有几个关键优化：

**原地计算**：结果直接写回输入张量，无需分配输出缓冲区。由于前半 `Q1` 和后半 `Q2` 被同时加载到寄存器中，写回不会产生数据竞争。

**分组处理**：多个注意力头被分组为一个 program instance 处理（`ROPE_GROUP_SIZE`），减少了 kernel launch 的总网格大小，提升了 GPU 占用率。

**统一前向/反向**：通过 `BACKWARD_PASS` 编译时常量控制 sin 的符号。因为 RoPE 的逆变换恰好是将旋转角取负，所以反向传播只需 `sin1 = -sin1` 即可复用同一个 kernel。

### 5.3.2 网格配置

```python
n_rows = Q.shape[0] * Q.shape[1]  # batch * seq_len
n_groups = math.ceil(n_heads / ROPE_GROUP_SIZE)
grid = (n_rows, n_groups)
```

第一个维度按 token 展开（batch 与 seq_len 合并），第二个维度按 head group 划分。这种二维网格确保了每个 token 的每个 head 都被独立处理，同时通过 head 分组保持足够的并行度。

## 5.4 Sin/Cos 缓存机制

RoPE 的 sin/cos 值仅取决于位置和频率，与输入内容无关。Unsloth 在模型初始化时预计算并缓存这些值：

```python
# 在模型 patch 阶段预计算
freqs = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
t = torch.arange(max_seq_len)
emb = torch.outer(t, freqs)
cos_cached = emb.cos().to(dtype)  # [max_seq_len, head_dim//2]
sin_cached = emb.sin().to(dtype)
```

缓存张量的形状为 `[max_seq_len, head_dim // 2]`，只存储半维（因为 cos 和 sin 在前后半维是对称的）。Triton kernel 通过 `row_position % seqlen` 索引缓存，支持序列长度超出缓存范围时的循环重用。

## 5.5 RoPE 变体支持

现代模型对 RoPE 进行了多种扩展以支持更长的上下文窗口。Unsloth 在缓存生成阶段处理这些变体，而 Triton kernel 本身保持不变。

### 5.5.1 Dynamic NTK Scaling

Dynamic NTK 通过动态调整频率基底来扩展位置编码的有效范围：

$$\theta'_i = \left(\text{base} \cdot \alpha^{d/(d-2)}\right)^{-2i/d}$$

其中 $\alpha = \text{seq\_len} / \text{original\_max\_len}$。当推理序列超过训练长度时，基底自动放大，低频分量的旋转速率降低，从而避免位置编码退化。

### 5.5.2 YaRN（Yet another RoPE extensioN）

YaRN 在 NTK scaling 基础上引入注意力缩放因子和分频段插值策略，将频率维度分为三个区间：低频区域不做调整、高频区域做线性插值、中间区域做平滑过渡。Unsloth 在预计算阶段实现这些逻辑，生成的 cos/sin 缓存已包含所有修正。

### 5.5.3 位置索引支持

对于需要非连续位置编码的场景（如 KV-cache 推理），Unsloth 提供了 `Fast_RoPE_Embedding_QK` 变体，接受显式的 `rope_indices` 参数：

```python
class Fast_RoPE_Embedding_QK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, cos, sin, rope_indices=None):
        # 若提供 rope_indices，按指定位置索引 cos/sin
        # 否则按顺序位置索引
        ...
```

## 5.6 数值精度考量

RoPE 计算中的精度问题不容忽视。在 BF16 训练中，sin/cos 乘法的累积误差可能导致注意力分数的微小偏移，进而影响长序列生成质量。Unsloth 的 kernel 在计算时将 Q 值提升至 FP32（`.to(tl.float32)`），完成旋转后再转回原始精度写入。这一设计在几乎不增加开销的情况下保证了与 FP32 参考实现的数值一致性。

此外，`Slow_RoPE_Embedding` 类作为纯 PyTorch 的回退实现，在 Triton 不可用的环境（如 CPU 推理或不支持的 GPU 架构）下提供功能等价的计算路径。`inplace_rope_embedding` 包装函数则负责多设备场景下的流同步，确保 cos/sin 缓存在正确的设备上可用。

## 5.7 与注意力层的集成

RoPE kernel 在注意力计算的关键路径上被调用。Unsloth 在 patch 模型时替换原始的 `apply_rotary_pos_emb` 函数：

```python
# 在 Unsloth 的模型 patch 逻辑中
def patched_attention_forward(self, hidden_states, ...):
    Q = self.q_proj(hidden_states)
    K = self.k_proj(hidden_states)
    # 用 Triton kernel 替换原始 RoPE
    Q, K = inplace_rope_embedding(Q, K, cos, sin)
    # 继续注意力计算 ...
```

由于 Triton kernel 支持原地操作，Q 和 K 在 RoPE 之后不需要额外的内存分配，直接进入后续的注意力计算。这种无缝替换对模型的其余部分完全透明，用户代码无需任何修改即可获得性能提升。
