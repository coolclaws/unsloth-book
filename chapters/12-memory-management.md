# 第12章 显存管理

GPU 显存（VRAM）是大模型微调中最稀缺的资源。Unsloth 宣称可以将显存占用降低 70%，这一数字并非凭空而来，而是通过多项技术的系统性组合实现的。本章将全面分析显存的去向，并逐一拆解 Unsloth 在各环节的优化手段，最后给出面向消费级 GPU 的实战建议。

## 12.1 显存占用的四大来源

在典型的 LoRA 微调过程中，GPU 显存被以下四部分占据：

1. **模型权重**：基础模型参数。以 4-bit 量化的 Llama-3-8B 为例，约占 4-5 GB。
2. **优化器状态**：AdamW 为每个可训练参数维护一阶和二阶动量，内存开销为可训练参数的 2 倍（fp32 下为 8 倍字节数）。
3. **激活值**：前向传播产生的中间结果，与 batch size 和序列长度成正比。
4. **梯度**：反向传播计算的梯度张量，与可训练参数规模一致。

```python
# 粗略估算各部分显存占用
model_params = 8e9          # 8B 参数
bits_per_param = 4          # 4-bit 量化
model_memory = model_params * bits_per_param / 8 / 1e9  # ~4 GB

lora_params = 40e6          # LoRA 约 40M 可训练参数（fp16）
optimizer_memory = lora_params * 2 * 4 / 1e9  # AdamW: 2 states × fp32 ≈ 0.32 GB

# 激活值：取决于 batch_size × seq_len × hidden_dim × num_layers
activation_memory = 2 * 2048 * 4096 * 32 * 2 / 1e9  # ~1 GB（极简估算）
```

理解这些组成部分是优化的前提。Unsloth 的策略是在每一个环节都做到极致压缩。

## 12.2 模型权重的量化压缩

Unsloth 通过 bitsandbytes 库实现 4-bit QLoRA 量化，将基础模型的权重从 fp16（16 bit/参数）压缩到 NF4（4 bit/参数），显存占用直降 75%：

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Llama-3.2-3B-bnb-4bit",
    max_seq_length=2048,
    load_in_4bit=True,  # 启用 4-bit 量化
)
```

Unsloth 的独到之处在于**动态量化策略**——并非所有参数都采用 4-bit 量化。对训练影响较大的关键层（如归一化层、嵌入层）可能保留更高的精度。这种选择性量化在仅增加不到 10% 显存的前提下，可以显著提升微调质量。

## 12.3 优化器状态压缩

AdamW 优化器是显存消耗的一个隐藏大户。标准实现中，每个可训练参数需要额外存储 `exp_avg`（一阶动量）和 `exp_avg_sq`（二阶动量），均为 fp32 精度。Unsloth 推荐使用 8-bit 优化器来压缩这部分开销：

```python
training_args = UnslothTrainingArguments(
    optim="adamw_8bit",  # 使用 bitsandbytes 的 8-bit AdamW
    ...
)
```

8-bit AdamW 通过动态量化将优化器状态压缩到 8-bit 精度，理论上可节约 75% 的优化器内存。在实践中，由于维护量化所需的一些辅助变量，实际节约约 60-65%。对于 LoRA 参数量为 40M 的配置，优化器内存从约 320 MB 降至约 120 MB。

## 12.4 激活内存优化

激活内存是显存的最大变量——它与 batch size 和序列长度呈线性关系。Unsloth 通过以下手段压缩激活内存：

**梯度检查点 + CPU 卸载**（详见第11章）：将中间激活值异步转移到 CPU 内存，可降低 30% 以上的 GPU 激活内存。

**融合内核**：Unsloth 的 Triton 内核将多个操作融合为单次 GPU 计算，消除了中间结果的显存分配。例如，将 RoPE 位置编码与注意力计算融合后，不需要单独存储旋转后的 Q/K 矩阵。

```python
# 标准实现：需要存储中间结果
q_rotated = apply_rotary_pos_emb(q, cos, sin)  # 需要额外显存
k_rotated = apply_rotary_pos_emb(k, cos, sin)  # 需要额外显存
attn_output = scaled_dot_product_attention(q_rotated, k_rotated, v)

# Unsloth 融合实现：一次内核调用完成，中间结果不落地
attn_output = fused_rope_attention(q, k, v, cos, sin)
```

**交叉熵融合**：Unsloth 将 logits 计算与交叉熵损失融合，避免在显存中实例化完整的 logits 张量。对于词表大小为 128K 的模型，这一优化尤为关键——单个 batch 的 logits 就可能占用数 GB 显存。

## 12.5 序列长度与显存的关系

序列长度对显存的影响是非线性的。自注意力的计算复杂度为 O(n^2)，但在使用 Flash Attention 的情况下，内存复杂度被优化为 O(n)。即便如此，长序列训练仍然是显存的重大挑战：

| 序列长度 | 激活内存（估算） | 建议 batch size |
|---------|-----------------|---------------|
| 512 | ~0.8 GB | 8-16 |
| 2048 | ~3.2 GB | 2-4 |
| 4096 | ~6.5 GB | 1-2 |
| 8192 | ~13 GB | 1（需梯度累积） |

Unsloth 的梯度检查点对长序列场景收益最大，因为激活值的体量随序列长度线性增长，卸载到 CPU 可以释放大量 GPU 显存。

## 12.6 梯度累积的策略

当单卡 batch size 受限于显存时，梯度累积是扩大有效 batch size 的标准方案：

```python
training_args = UnslothTrainingArguments(
    per_device_train_batch_size=1,      # 实际单步 batch size
    gradient_accumulation_steps=16,     # 累积 16 步
    # 有效 batch size = 1 × 16 = 16
    ...
)
```

梯度累积不会增加峰值显存——每一步的梯度在回传后立即累加到梯度缓冲区中，而非同时存储多步的梯度。这使得用户可以在 RTX 3090（24 GB）上以 batch size = 1 配合梯度累积 32 步，达到等效 batch size = 32 的训练效果。

## 12.7 显存监控与清理

Unsloth 提供了显存使用的诊断信息，训练过程中会打印峰值显存和当前占用。此外，PyTorch 自身的工具也十分有用：

```python
import torch

# 查看当前显存占用
print(f"已分配: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print(f"已缓存: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
print(f"峰值: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

# 释放 PyTorch 缓存的未使用显存
torch.cuda.empty_cache()

# 重置峰值统计
torch.cuda.reset_peak_memory_stats()
```

`torch.cuda.empty_cache()` 值得特别说明：它释放的是 PyTorch 缓存但未使用的显存块，而非正在使用的张量。调用时机很重要——在模型加载完毕、LoRA 配置完成后、训练开始前调用一次，可以回收加载过程中产生的临时显存碎片。但在训练循环中频繁调用反而会降低性能，因为 PyTorch 的显存分配器需要重新建立缓存池。

## 12.8 消费级 GPU 实战建议

针对不同的消费级 GPU，以下是微调常见模型的推荐配置：

**RTX 3090 / 4090（24 GB VRAM）：**

```python
# 可微调 7-8B 模型（4-bit），序列长度 2048
model = FastLanguageModel.from_pretrained(
    "unsloth/Llama-3.1-8B-bnb-4bit",
    max_seq_length=2048,
    load_in_4bit=True,
)
# QLoRA + Unsloth 检查点约占 6-8 GB
# 剩余 16-18 GB 用于激活和优化器状态
# 建议 batch_size=2, gradient_accumulation=8
```

**RTX 4060 Ti（16 GB VRAM）：**

适合微调 3B 级别模型或使用极低 batch size 微调 7B 模型。建议 `max_seq_length` 不超过 1024，并启用 Unsloth 梯度检查点。

**A100（80 GB VRAM）：**

在 A100 上可以全面释放 Unsloth 的性能潜力：16-bit LoRA 微调 70B 模型，或 4-bit QLoRA 配合超长序列（8192+）训练。此时 Unsloth 的加速优势主要体现在训练速度而非显存节约上。

## 12.9 最佳实践总结

将本章的策略组合使用，可以构建一个显存高效的完整训练配置：

```python
from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Llama-3.1-8B-bnb-4bit",  # 4-bit 量化
    max_seq_length=2048,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth",  # 智能检查点 + CPU 卸载
)

args = UnslothTrainingArguments(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,       # 有效 batch = 16
    optim="adamw_8bit",                  # 8-bit 优化器
    bf16=True,                           # 混合精度
    max_steps=1000,
    learning_rate=2e-4,
    embedding_learning_rate=2e-5,
    output_dir="./outputs",
)
```

这套配置在 RTX 4090 上通常仅占用 8-10 GB 显存，为后续扩大 batch size 或延长序列长度留下了充足的余量。理解每一项优化的原理和适用场景，才能在面对不同硬件和模型时做出最优的配置选择。
