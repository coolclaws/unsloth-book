# 第6章 注意力机制优化

注意力机制是 Transformer 架构的核心，也是显存消耗和计算时间的主要瓶颈。对于一个序列长度为 $n$ 的输入，标准注意力的时间和空间复杂度均为 $O(n^2)$，这使得长上下文训练极具挑战性。Unsloth 通过多层次的优化策略——从底层 kernel 选择到上层计算图改写——系统性地降低了注意力计算的开销。本章将逐一拆解这些优化手段及其实现原理。

## 6.1 注意力计算的标准流程

在深入优化之前，先回顾标准多头注意力的计算流程：

```python
def standard_attention(Q, K, V, mask=None):
    # Q, K, V: [batch, heads, seq_len, head_dim]
    scale = Q.shape[-1] ** -0.5
    attn_weights = torch.matmul(Q, K.transpose(-2, -1)) * scale
    if mask is not None:
        attn_weights = attn_weights.masked_fill(mask == 0, float('-inf'))
    attn_weights = torch.softmax(attn_weights, dim=-1)
    output = torch.matmul(attn_weights, V)
    return output
```

这个实现有两个严重问题：首先，`attn_weights` 矩阵的形状为 `[batch, heads, seq_len, seq_len]`，在 seq_len=4096、heads=32 的典型配置下，仅这一个中间张量就占用 2 GB 显存（FP32）；其次，softmax 的反向传播需要保存完整的注意力权重矩阵，进一步加剧了显存压力。

## 6.2 Flash Attention 集成

Flash Attention 通过分块计算和在线 softmax 算法将注意力的空间复杂度从 $O(n^2)$ 降低到 $O(n)$，同时利用 GPU SRAM（共享内存）的高带宽避免了对 HBM（全局显存）的反复访问。

Unsloth 并不重新实现 Flash Attention kernel，而是通过 PyTorch 的 SDPA（Scaled Dot-Product Attention）接口调用底层实现：

```python
from torch.nn.functional import scaled_dot_product_attention

output = scaled_dot_product_attention(
    Q, K, V,
    attn_mask=None,
    is_causal=True,
    dropout_p=0.0,
    scale=None,
)
```

PyTorch 的 SDPA 会根据硬件和输入特征自动选择最优后端：Flash Attention（`flash_sdp`）、Memory-Efficient Attention（`mem_efficient_sdp`，即 xformers 内核）、或数学后端（`math_sdp`）。Unsloth 的优化重点在于确保输入张量满足 Flash Attention 后端的要求，并在不满足时提供高效的回退路径。

### 6.2.1 后端选择策略

不同后端对输入有不同的约束。Flash Attention 要求 head_dim 为 8 的倍数且不超过 256，不支持自定义 attention mask（但支持 causal mask）。当模型使用 logit softcapping（如 Gemma 2）时，标准 Flash Attention 无法处理，Unsloth 需要切换到替代方案。

```python
# Unsloth 的后端选择逻辑（简化）
if has_softcapping:
    if HAS_FLEX_ATTENTION:
        # PyTorch 2.5+ 的 flex_attention 支持自定义 score_mod
        output = flex_attention(Q, K, V, score_mod=softcap_fn)
    else:
        output = slow_attention_softcapping(Q, K, V, softcap)
else:
    output = scaled_dot_product_attention(Q, K, V, is_causal=True)
```

## 6.3 Flex Attention 与 Softcapping

Gemma 2 等模型在注意力分数上应用了 tanh softcapping：$\text{score} = t \cdot \tanh(\text{score} / t)$，其中 $t$ 是 softcap 值。这个非线性变换阻止了标准 Flash Attention 的使用。

Unsloth 利用 PyTorch 2.5 引入的 `flex_attention` API 解决这个问题。flex_attention 允许用户通过 `score_mod` 函数自定义注意力分数的变换，同时保持 Flash Attention 级别的显存效率：

```python
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

def softcap_score_mod(score, b, h, q_idx, kv_idx):
    """对注意力分数应用 tanh softcapping"""
    return softcap * torch.tanh(score / softcap)

# 创建因果遮罩的块稀疏表示
def causal_mask(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx

block_mask = create_block_mask(causal_mask, B=batch, H=1, Q_LEN=seq, KV_LEN=seq)
output = flex_attention(Q, K, V, score_mod=softcap_score_mod, block_mask=block_mask)
```

当 flex_attention 不可用时，Unsloth 回退到手动实现的 `slow_attention_softcapping`，该函数在 Python 层面逐步计算注意力，虽然性能较低但保证功能正确。

## 6.4 因果遮罩处理

因果注意力（causal attention）要求每个 token 只能看到自身及之前的 token。在标准实现中，这通过一个下三角布尔矩阵实现，但显式构造这个矩阵本身就是 $O(n^2)$ 的空间开销。

Unsloth 采用多种策略避免显式遮罩的构造：

**SDPA 的 is_causal 参数**：当使用 `scaled_dot_product_attention` 时，传入 `is_causal=True` 让底层 kernel 在计算时隐式处理因果遮罩，无需传递显式 mask 张量。

**Flex Attention 的块遮罩**：`create_block_mask` 生成一个紧凑的块级稀疏表示，将因果遮罩编码为块的二值掩码，显存占用从 $O(n^2)$ 降为 $O((n/\text{block\_size})^2)$。

**滑动窗口遮罩**：对于支持滑动窗口注意力的模型（如 Mistral），Unsloth 提供专门的遮罩生成函数：

```python
def create_flex_attention_sliding_window_mask(
    sliding_window=4096
):
    def sliding_window_causal(b, h, q_idx, kv_idx):
        causal = q_idx >= kv_idx
        windowed = q_idx - kv_idx <= sliding_window
        return causal & windowed
    return sliding_window_causal
```

## 6.5 分组查询注意力（GQA）

GQA 是一种在 MHA（Multi-Head Attention）和 MQA（Multi-Query Attention）之间的折中方案：多个查询头共享一组键值头。例如 LLaMA 2 70B 使用 64 个查询头和 8 个键值头，每 8 个查询头共享一对 KV 头。

Unsloth 在注意力计算前通过张量扩展处理 GQA：

```python
def expand_kv_for_gqa(K, V, n_kv_heads, n_groups):
    """将 KV 头扩展以匹配查询头数量"""
    bsz, n_kv_heads, q_len, head_dim = K.shape
    # 插入 group 维度并扩展
    K = K[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, q_len, head_dim)
    K = K.reshape(bsz, n_kv_heads * n_groups, q_len, head_dim)
    V = V[:, :, None, :, :].expand(bsz, n_kv_heads, n_groups, q_len, head_dim)
    V = V.reshape(bsz, n_kv_heads * n_groups, q_len, head_dim)
    return K, V
```

这里的 `expand` 操作不实际复制数据，只是创建了一个步幅（stride）视图，因此不产生额外显存开销。只有在后续 kernel 需要连续内存时才会触发实际的数据复制。现代 Flash Attention 实现已经原生支持 GQA 的非对称头数，可以直接接受不同数量的 Q 头和 KV 头而无需显式扩展。

## 6.6 KV-Cache 优化

推理阶段的 KV-cache 管理是注意力优化的另一关键维度。在自回归生成中，每个新 token 只需计算自身的 Q、K、V，但注意力计算需要访问所有历史 token 的 KV 对。

Unsloth 的 KV-cache 优化策略包括：

**预分配与动态增长**：在生成开始时预分配足够容纳 `max_new_tokens` 的连续缓冲区，避免逐步扩展带来的内存碎片和拷贝开销。

**与 RoPE 的协同**：缓存中的 K 已经经过 RoPE 变换，新 token 的 K 在应用 RoPE 后直接追加到缓存尾部。`Fast_RoPE_Embedding_QK` 支持通过 `rope_indices` 参数指定非连续位置，确保缓存追加时位置编码的正确性。

**量化 KV-Cache**：对于极长序列推理，Unsloth 支持将 KV-cache 量化为 FP8 或更低精度，以 4 倍的压缩比换取轻微的精度损失。`unsloth/kernels/fp8.py` 提供了相关的量化/反量化 kernel。

## 6.7 模型注意力方法的 Patch 机制

Unsloth 的性能优化不是通过修改模型源码实现的，而是在运行时动态替换（patch）模型的注意力前向方法。这种猴子补丁方式的优势在于对用户完全透明，且能随时恢复原始实现。

```python
def patch_attention_forward(model):
    """替换模型中所有注意力层的前向方法"""
    for layer in model.model.layers:
        original_forward = layer.self_attn.forward

        def optimized_forward(self, hidden_states, **kwargs):
            Q = self.q_proj(hidden_states)
            K = self.k_proj(hidden_states)
            V = self.v_proj(hidden_states)

            # 优化的 RoPE（原地 Triton kernel）
            Q, K = inplace_rope_embedding(Q, K, cos, sin)

            # 选择最优注意力后端
            attn_output = scaled_dot_product_attention(
                Q, K, V, is_causal=True
            )

            # 优化的输出投影（融合 LoRA）
            output = apply_lora_o(attn_output, self.o_proj, ...)
            return output

        layer.self_attn.forward = optimized_forward.__get__(
            layer.self_attn
        )
```

这个 patch 过程的核心在于将多个优化点串联起来：Triton RoPE 替代了标准实现、SDPA 自动选择最优 kernel、输出投影融合了 LoRA 计算。每一个点的收益可能只有 10-20%，但组合起来形成了显著的端到端加速。

## 6.8 输出投影优化

注意力输出需要经过一个线性投影层 `o_proj`，在 LoRA 微调场景下还需要叠加低秩适配器的贡献。标准实现需要三次矩阵乘法：

```python
output = o_proj(attn_output)              # W @ x
lora_output = lora_B(lora_A(attn_output)) # B @ (A @ x)
output = output + lora_output
```

Unsloth 通过 `apply_lora_o` 函数将基础权重和 LoRA 权重的计算融合，利用 `fast_linear_forward` 在量化权重上执行高效矩阵乘法，并在同一个 CUDA stream 中完成 LoRA 的加法。对于 4-bit 量化的基础模型，`fast_dequantize` 先将权重反量化到工作精度，再执行矩阵乘法，整个过程复用预分配的全局缓冲区以避免重复分配。

## 6.9 端到端性能分析

将上述所有优化组合在一起，Unsloth 的注意力模块在典型训练配置下的性能特征如下：

| 优化项 | 显存节省 | 速度提升 |
|--------|----------|----------|
| Flash Attention / SDPA | 约 $O(n^2) \to O(n)$ | 2-4x |
| 原地 RoPE | 消除 2 个中间张量 | 10-15% |
| 隐式因果遮罩 | 消除 mask 矩阵 | 5-10% |
| GQA stride 视图 | 零拷贝 KV 扩展 | 微小 |
| 融合 LoRA 输出投影 | 减少 1 次中间分配 | 5-10% |

这些优化之间不是独立的，而是协同工作的。原地 RoPE 减少了显存碎片，使得 Flash Attention 有更多连续显存可用；隐式因果遮罩避免了 mask 张量的构造和传递开销；GQA 的 stride 视图确保 KV 扩展不触发实际拷贝。最终的效果是，在相同硬件上能够训练更长的序列、使用更大的批次，或者在固定配置下获得近 2 倍的训练吞吐量提升。
