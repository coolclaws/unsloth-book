# 第13章 量化技术

量化是大语言模型部署中最关键的压缩技术之一。通过将模型权重从高精度浮点数转换为低精度表示，我们可以在可接受的精度损失下大幅减少显存占用和推理延迟。Unsloth 在模型加载与训练过程中深度集成了多种量化方案，本章将从数学原理到工程实现进行全面解析。

## 量化基础理论

### 对称量化与非对称量化

量化的核心思想是将连续的浮点数值映射到离散的整数空间。对称量化（Symmetric Quantization）假设数据分布关于零点对称，映射公式为：

$$x_q = \text{round}(x / s)$$

其中 $s$ 为缩放因子（scale），计算方式为 $s = \max(|x|) / (2^{b-1} - 1)$，$b$ 为量化位宽。反量化（Dequantization）过程则为 $\hat{x} = x_q \cdot s$。

非对称量化（Asymmetric Quantization）引入了零点偏移（zero-point），适用于数据分布不对称的场景：

$$x_q = \text{round}(x / s) + z$$

其中 $z$ 为零点参数，$s = (\max(x) - \min(x)) / (2^b - 1)$。非对称量化能更精确地覆盖实际数据范围，但需要额外存储零点信息。

### 量化粒度：Per-Tensor、Per-Channel 与 Per-Group

量化粒度决定了缩放因子的共享范围，直接影响量化精度与存储开销之间的平衡：

- **Per-Tensor 量化**：整个权重张量共享一个缩放因子。实现最简单，压缩率最高，但精度损失也最大。
- **Per-Channel 量化**：每个输出通道拥有独立的缩放因子。在卷积和线性层中，不同通道的权重分布差异较大，按通道量化能显著降低误差。
- **Per-Group 量化**：将通道内的权重进一步划分为固定大小的分组（如 group_size=64 或 128），每组独立计算缩放因子。这是 Unsloth 中 4-bit 量化的默认策略。

```python
# Per-Group 量化的简化实现
import torch

def quantize_per_group(weight: torch.Tensor, group_size: int = 64, bits: int = 4):
    """将权重按组进行对称量化"""
    rows, cols = weight.shape
    assert cols % group_size == 0
    # 重塑为 (rows * num_groups, group_size)
    weight_grouped = weight.reshape(-1, group_size)
    # 计算每组的缩放因子
    max_val = weight_grouped.abs().amax(dim=1, keepdim=True)
    scale = max_val / (2 ** (bits - 1) - 1)
    # 量化
    weight_q = torch.round(weight_grouped / scale).clamp(
        -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    ).to(torch.int8)
    return weight_q.reshape(rows, cols), scale.reshape(rows, -1)
```

## NF4 数据类型详解

NormalFloat 4-bit（NF4）是 QLoRA 论文中提出的一种信息论最优的 4-bit 数据类型。其核心假设是：预训练模型权重近似服从零均值的正态分布。NF4 通过以下步骤构造量化码本：

1. 将标准正态分布 $\mathcal{N}(0,1)$ 等概率地划分为 $2^4 = 16$ 个区间。
2. 取每个区间的分位数中值作为量化码本值。
3. 对实际权重归一化后，映射到最近的码本值。

这种设计使得量化误差在信息论意义下达到最小。在 Unsloth 的实现中，NF4 量化通过 `bitsandbytes` 库的 `Linear4bit` 层完成：

```python
from bitsandbytes.nn import Linear4bit

# Unsloth 加载 4-bit 模型时的核心配置
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",          # 使用 NF4 数据类型
    bnb_4bit_compute_dtype=torch.bfloat16,  # 计算时的精度
    bnb_4bit_use_double_quant=True,      # 双重量化以进一步压缩
)
```

双重量化（Double Quantization）是一个精妙的二阶压缩技巧：对 Per-Group 量化产生的 FP32 缩放因子再进行一次 8-bit 量化。假设 group_size=64，原始缩放因子每个权重占用 $32/64 = 0.5$ bit 额外空间，双重量化后降至约 $8/64 + 32/(64 \times 256) \approx 0.127$ bit。

## 训练后量化 vs 量化感知训练

**训练后量化**（Post-Training Quantization, PTQ）在模型训练完成后直接对权重进行量化。其优点是不需要重新训练，速度快；缺点是可能引入较大的精度损失，尤其在低位宽时。

**量化感知训练**（Quantization-Aware Training, QAT）在训练过程中模拟量化操作，使模型学习补偿量化误差。QLoRA 本质上属于一种特殊的 QAT：基座模型以 NF4 量化加载，LoRA 适配器在 BF16 精度下训练。前向传播时执行反量化再计算，梯度只流向 LoRA 参数。

## GPTQ 与 AWQ 量化支持

### GPTQ 量化

GPTQ（GPT Quantization）是一种基于二阶信息的逐层量化算法。它通过最小化每层输出的量化误差来求解最优量化参数，利用 Hessian 矩阵的近似逆进行权重更新。Unsloth 支持加载 GPTQ 预量化模型：

```python
from unsloth import FastLanguageModel

# 加载 GPTQ 量化模型
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="TheBloke/Llama-2-7B-GPTQ",
    max_seq_length=2048,
    dtype=None,  # 自动推断
)
```

### AWQ 量化

Activation-Aware Weight Quantization（AWQ）的核心思想是：并非所有权重对模型输出的影响相同。通过分析激活值分布，识别出"显著"权重通道并对其保留更高精度，可以在相同位宽下获得更好的量化质量。AWQ 通常在 4-bit 量化场景下表现优于 GPTQ。

## Unsloth 的量化加载流程

当用户通过 `FastLanguageModel.from_pretrained` 指定 `load_in_4bit=True` 时，Unsloth 内部执行以下流程：

1. **配置构建**：根据用户参数创建 `BitsAndBytesConfig`，默认使用 NF4 + 双重量化。
2. **模型加载**：调用 HuggingFace `from_pretrained`，线性层自动替换为 `Linear4bit`。
3. **内核修补**：Unsloth 用自研的 Triton 内核替换默认的反量化和矩阵乘法实现，这是性能优势的核心来源。
4. **梯度检查点设置**：配合量化模型启用梯度检查点以进一步节省显存。

```python
# Unsloth 内部的量化模型加载简化逻辑
def _load_quantized_model(model_name, max_seq_length, dtype):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype or torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
    )
    # 应用 Unsloth 的 Triton 内核优化
    _patch_quantized_kernels(model)
    return model
```

## 量化误差分析与质量-压缩权衡

量化误差可以用均方误差（MSE）或信噪比（SNR）来衡量。在实践中，4-bit NF4 量化相对于 FP16 基线的困惑度（Perplexity）劣化通常在 0.5 以内，这对于大多数下游任务几乎无感知影响。

不同量化方案的典型压缩比对照如下：FP16 为基线（1x），INT8 约 2x 压缩，4-bit 约 4x 压缩，结合双重量化可达约 4.5x。需要注意的是，低于 4-bit 的极端量化（如 2-bit、3-bit）虽然进一步提升压缩比，但模型质量下降显著，目前尚不推荐用于严肃的生产场景。

Unsloth 的工程实现在量化精度和推理效率之间取得了出色的平衡——通过自定义 Triton 内核避免了反量化操作中的冗余内存拷贝，使得 4-bit 量化模型的训练速度仍能达到 FP16 的 2 倍以上。
