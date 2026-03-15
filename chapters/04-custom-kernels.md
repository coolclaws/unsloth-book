# 第4章 自定义 CUDA Kernel

大规模语言模型的训练瓶颈往往不在算法本身，而在底层算子的执行效率上。PyTorch 原生算子虽然覆盖面广，但为了通用性牺牲了特定场景下的性能。Unsloth 通过编写自定义 Triton kernel，将多个操作融合为单次 GPU 调用，大幅减少显存带宽消耗和 kernel launch 开销。本章将深入剖析 Unsloth 的 kernel 架构设计与核心实现。

## 4.1 为什么需要自定义 Kernel

PyTorch 的标准执行模式是逐算子调度：每个操作独立启动一个 CUDA kernel，中间结果需要写回全局显存。以交叉熵损失为例，标准实现需要依次执行 softmax、log、gather、负号、求均值等多个步骤，每步都产生一次完整的显存读写。当词表大小达到 128,000 以上时，logits 张量本身就占据数百 MB 显存，反复读写的代价极为高昂。

Unsloth 的策略是将这些操作融合（fuse）到一个 kernel 中：logits 从全局显存加载一次，在寄存器和共享内存中完成全部计算，最终只写回标量损失值。这种融合模式可以带来 2-4 倍的速度提升，同时显著降低峰值显存占用。

## 4.2 Triton 编程模型基础

Unsloth 选择 OpenAI Triton 而非原生 CUDA C 来编写 kernel，原因在于 Triton 提供了更高层的抽象，同时保留了对 GPU 执行细节的控制。Triton 的核心概念是**程序实例**（program instance）：每个实例处理数据的一个块（block），通过 `tl.program_id(axis)` 获取自身在网格中的位置。

```python
import triton
import triton.language as tl

@triton.jit
def vector_add_kernel(x_ptr, y_ptr, output_ptr, n_elements,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)
```

上述示例展示了 Triton 的基本模式：用 `tl.load` 按块加载数据、执行计算、用 `tl.store` 写回结果。`mask` 参数处理数据长度不能整除 BLOCK_SIZE 的边界情况。`tl.constexpr` 标记的参数在编译时确定，Triton 编译器会据此生成特化代码。

## 4.3 Kernel 启动配置与自动调优

Unsloth 在 `utils.py` 中提供了 `calculate_settings` 函数，根据问题规模自动确定最优的 BLOCK_SIZE 和 warp 数量：

```python
def calculate_settings(n):
    """根据特征维度 n 计算最优 BLOCK_SIZE 和 num_warps"""
    MAX_FUSED_SIZE = 65536
    BLOCK_SIZE = triton.next_power_of_2(n)
    if BLOCK_SIZE > MAX_FUSED_SIZE:
        raise RuntimeError(f"维度 {n} 超出融合 kernel 上限")
    num_warps = 4
    if BLOCK_SIZE >= 32768:
        num_warps = 32
    elif BLOCK_SIZE >= 8192:
        num_warps = 16
    elif BLOCK_SIZE >= 2048:
        num_warps = 8
    return BLOCK_SIZE, num_warps
```

该函数将 BLOCK_SIZE 向上取到 2 的幂次（Triton 要求），并根据数据量逐级增加 warp 并行度。当 BLOCK_SIZE 较大时，更多 warp 可以隐藏内存延迟；较小的 BLOCK_SIZE 则不需要过多 warp，否则反而增加调度开销。

Triton 还支持通过 `@triton.autotune` 装饰器在多组配置中自动选择最优参数，但 Unsloth 在多数场景下选择了手动计算配置，以避免首次运行时的调优开销。

## 4.4 交叉熵损失 Kernel 实现

交叉熵损失是 Unsloth 自定义 kernel 中最具代表性的一个，它展示了如何将数值稳定性、特殊模型支持和性能优化统一在一个 kernel 内。

### 4.4.1 前向传播

核心思路是在一个 kernel 内完成 logsumexp 计算和损失求值：

```python
@triton.heuristics({
    "DO_SOFTCAPPING":   lambda args: bool(args["DO_SOFTCAPPING"]),
    "DO_LOGIT_SCALING": lambda args: bool(args["DO_LOGIT_SCALING"]),
})
@triton.jit
def _cross_entropy_forward(
    logits_ptr, logits_row_stride,
    loss_ptr, logsumexp_ptr, labels_ptr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DO_SOFTCAPPING: tl.constexpr,
    SOFTCAP: tl.constexpr,
    DO_LOGIT_SCALING: tl.constexpr,
    LOGIT_SCALE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    logits_ptr += row_idx * logits_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < VOCAB_SIZE

    # 加载 logits 并应用可选变换
    logits = tl.load(logits_ptr + col_offsets, mask=mask, other=-float("inf"))
    if DO_LOGIT_SCALING:
        logits = logits * LOGIT_SCALE
    if DO_SOFTCAPPING:
        logits = SOFTCAP * tl.math.tanh(logits / SOFTCAP)

    # 数值稳定的 logsumexp
    c = tl.max(logits, axis=0)
    logsumexp = c + tl.log(tl.sum(tl.exp(logits - c), axis=0))

    # 取出真实标签对应的 logit
    label_idx = tl.load(labels_ptr + row_idx)
    if label_idx != -100:
        x = tl.load(logits_ptr + label_idx)
        if DO_LOGIT_SCALING:
            x = x * LOGIT_SCALE
        if DO_SOFTCAPPING:
            x = SOFTCAP * tl.math.tanh(x / SOFTCAP)
        loss = logsumexp - x
    else:
        loss = 0.0

    tl.store(loss_ptr + row_idx, loss)
    tl.store(logsumexp_ptr + row_idx, logsumexp)
```

关键设计点包括：使用 `triton.heuristics` 装饰器根据运行时参数生成编译时常量，避免在 kernel 内部做分支判断；通过 max-trick 实现数值稳定的 logsumexp；用 `-100` 标记填充 token 并跳过其损失计算。

### 4.4.2 大词表分块策略

当词表超过 65,536 时，单个 BLOCK_SIZE 无法覆盖全部 logits。Unsloth 提供了分块变体 `_chunked_cross_entropy_forward`，将词表拆分为多个 chunk，每个 chunk 独立计算局部 logsumexp，最后在 PyTorch 层面用 `torch.logsumexp` 聚合。这利用了 logsumexp 的可加性质：

$$\text{logsumexp}(x_1, ..., x_n) = \text{logsumexp}(\text{logsumexp}(x_{1..k}), \text{logsumexp}(x_{k+1..n}))$$

### 4.4.3 反向传播

反向 kernel 根据 softmax 梯度公式计算：对于非标签位置，梯度为 `exp(x - logsumexp)`；对于标签位置，梯度为 `exp(x - logsumexp) - 1`。softcapping 和 logit scaling 的梯度通过链式法则传递。

## 4.5 PyTorch 集成机制

Unsloth 通过 `torch.autograd.Function` 将 Triton kernel 封装为 PyTorch 可微分算子：

```python
class Fast_CrossEntropyLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, logit_softcapping=0, logit_scaling=0):
        loss, logsumexp = _launch_forward_kernel(logits, labels, ...)
        ctx.save_for_backward(logits, logsumexp, labels)
        return loss.sum() / n_non_padding

    @staticmethod
    def backward(ctx, grad_output):
        logits, logsumexp, labels = ctx.saved_tensors
        _cross_entropy_backward[grid](logits, logsumexp, labels, ...)
        return logits, None, None, None
```

外层 `fast_cross_entropy_loss` 函数负责张量形状转换（将 3D logits 展平为 2D），调用 `Fast_CrossEntropyLoss.apply`，并处理损失归一化。这种分层设计使得 kernel 本身只关注单行计算，而批次和序列维度的处理留给 Python 层。

## 4.6 性能特征分析

与 PyTorch 原生实现相比，Unsloth 的自定义 kernel 在以下维度表现出优势：

- **显存占用**：融合 kernel 无需保存中间 softmax 结果，仅保留 logsumexp 标量用于反向传播，词表越大节省越明显。
- **带宽利用**：logits 张量只从全局显存加载一次，减少了约 50% 的显存带宽需求。
- **Launch 开销**：多个原生算子被合并为单次 kernel 调用，消除了 Python 解释器和 CUDA driver 的调度延迟。
- **数值精度**：在 kernel 内部使用 FP32 累加（即使输入为 BF16），避免了多次存取带来的精度损失。

同样的融合思路也贯穿于 SwiGLU、GeGLU、RMS LayerNorm 等 kernel 的设计中。`unsloth/kernels/` 目录下的每个模块都遵循相同的模式：Triton kernel 负责计算，`torch.autograd.Function` 负责梯度追踪，外层 Python 函数负责接口适配。这种一致的架构使得新 kernel 的添加和维护变得非常系统化。
