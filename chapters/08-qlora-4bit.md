# 第8章 QLoRA 4-bit 微调

## 8.1 从全精度到 4-bit：量化的动机

大语言模型的参数通常以 float16 或 bfloat16 存储，每个参数占 2 字节。一个 7B 参数的模型仅权重就需要 14 GB 显存，加上优化器状态和激活值，全量微调的显存需求轻松突破 28 GB。QLoRA 的核心洞察是：基础权重在微调过程中是冻结的，既然不需要更新，就可以用极低精度存储，仅在前向传播时临时解压为高精度参与计算。

## 8.2 bitsandbytes 4-bit 量化原理

Unsloth 依赖 bitsandbytes 库实现 4-bit 量化。该库提供两种量化数据类型：

**NF4（NormalFloat4）** 是 QLoRA 论文提出的核心创新。其设计基于一个关键观察：预训练模型的权重近似服从零均值正态分布。NF4 的 16 个量化点被精心选择，使得对于标准正态分布的输入，每个量化区间内的概率质量相等。具体而言，NF4 的量化映射表为：

```python
# NF4 量化点（归一化到 [-1, 1]）
nf4_values = [-1.0, -0.6962, -0.5251, -0.3949, -0.2844,
              -0.1848, -0.0911, 0.0,
              0.0796, 0.1609, 0.2461, 0.3379,
              0.4407, 0.5626, 0.7230, 1.0]
```

量化过程将每 64 个连续权重分为一组（block_size=64），计算组内绝对值最大值作为缩放因子 `absmax`，然后将每个权重除以 `absmax` 归一化到 $[-1, 1]$，最后映射到最近的 NF4 量化点。每个量化值仅需 4 bit 存储。

**FP4（Float4）** 采用浮点数格式，包含 1 位符号、2 位指数和 1 位尾数。相比 NF4，FP4 对非正态分布的权重更友好，但在实践中 NF4 几乎总是更优的选择。

## 8.3 Unsloth 的 4-bit 模型加载流程

当用户调用 `FastLanguageModel.from_pretrained(load_in_4bit=True)` 时，Unsloth 执行以下步骤：

```python
# 1. 查找预量化模型（避免在线量化的开销）
new_model_name = get_model_name(
    model_name,
    load_in_4bit=True,
    token=token,
)
# 例如 "meta-llama/Llama-3-8B" 会被映射到
# "unsloth/Llama-3-8B-bnb-4bit"

# 2. 配置 BitsAndBytes 量化参数
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,  # 计算精度
    bnb_4bit_quant_type="nf4",              # 量化类型
    bnb_4bit_use_double_quant=True,         # 双重量化
)

# 3. 加载模型，线性层自动替换为 Linear4bit
model = AutoModelForCausalLM.from_pretrained(
    new_model_name,
    quantization_config=quantization_config,
    device_map="sequential",
    ...
)
```

Unsloth 维护了一个庞大的模型名称映射表（`mapper.py`），将常见模型映射到预量化的 4-bit 版本。这些预量化模型托管在 Unsloth 的 HuggingFace 仓库中，使用 `unsloth/xxx-bnb-4bit` 的命名规则。加载预量化模型比在线量化快数倍，因为省去了逐层量化的计算开销。

## 8.4 前向传播中的反量化

4-bit 权重不能直接参与矩阵乘法，需要在每次前向传播时临时解压。这一过程通过 bitsandbytes 的 `bnb.matmul_4bit()` 函数完成：

```python
def matmul_4bit(A, B_quantized, quant_state):
    """
    A: 输入激活 (float16/bfloat16)
    B_quantized: 4-bit 量化权重
    quant_state: 包含 absmax, quant_map 等元信息
    """
    # 1. 反量化：4-bit -> compute_dtype
    B_dequant = dequantize_4bit(B_quantized, quant_state)
    # 2. 执行矩阵乘法
    output = torch.matmul(A, B_dequant.t())
    return output
```

反量化的核心计算是：$w_{fp16} = \text{nf4\_lookup}[w_{4bit}] \times \text{absmax}$。虽然每次前向传播都需要反量化，但由于现代 GPU 的计算能力远超内存带宽，减少内存占用带来的收益远大于反量化引入的计算开销。

Unsloth 在此基础上进一步优化：其自定义的 `fast_dequantize()` 函数在 LoRA 反向传播中延迟调用，仅当梯度计算确实需要基础权重时才执行反量化，避免不必要的内存膨胀。

## 8.5 双重量化

双重量化（Double Quantization）是 QLoRA 的另一项关键创新。标准 4-bit 量化中，每组 64 个权重需要一个 float16 的 `absmax` 缩放因子，这意味着量化元数据本身占据 $16/64 = 0.25$ bit/参数的额外开销。

双重量化对这些 `absmax` 值进行二次量化：将 256 个 `absmax` 值为一组，用 8-bit 量化进一步压缩。这将元数据开销降低到约 $8/64 + 32/(64 \times 256) \approx 0.127$ bit/参数，几乎减半。

```python
# 在 BitsAndBytesConfig 中启用
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,  # Unsloth 默认启用
    ...
)
```

对于 7B 参数模型，双重量化额外节省约 0.4 GB 显存，看似不多，但在单卡显存紧张的场景下可能恰好是能否运行的关键差异。

## 8.6 量化权重与 LoRA 适配器的交互

QLoRA 的精妙之处在于量化权重与 LoRA 适配器之间的协作方式。前向传播时：

$$y = \text{dequant}(W_{4bit}) \cdot x + \frac{\alpha}{r} B A x$$

基础权重 $W_{4bit}$ 以 4-bit 存储但以 bfloat16 精度参与计算，LoRA 矩阵 $A$ 和 $B$ 始终以 bfloat16 全精度存储和计算。反向传播时，梯度仅流过 LoRA 分支——4-bit 基础权重被冻结，不需要梯度，因此也不需要为其维护优化器状态。

Unsloth 的 `matmul_lora()` 函数将这两条计算路径融合：

```python
def matmul_lora(X, W, A, B, scaling):
    """融合基础权重乘法与 LoRA 增量"""
    # 基础权重路径（可能涉及 4-bit 反量化）
    out = X @ W
    # LoRA 路径
    out += scaling * (X @ A.t()) @ B.t()
    return out
```

这种融合减少了一次完整的中间张量分配——标准 PEFT 实现中，基础线性层和 LoRA 层是独立计算后相加的，而 Unsloth 将二者合并在同一个算子中。

## 8.7 4-bit 参数的内存布局

bitsandbytes 的 `Params4bit` 类封装了量化后的权重张量。在内存中，一个原本形状为 $(d_{out}, d_{in})$ 的 float16 权重矩阵被压缩为：

```python
class Params4bit(torch.nn.Parameter):
    # data: 压缩后的 uint8 张量，形状约为 (d_out * d_in / 2,)
    #   每个 uint8 存储两个 4-bit 量化值
    # quant_state: 量化状态
    #   - absmax: float16 缩放因子，每 64 个元素一个
    #   - quant_map: NF4/FP4 查找表 (16 个 float16 值)
    #   - nested_absmax: 双重量化的二级缩放因子（若启用）
    #   - nested_quant_map: 8-bit 查找表（若启用双重量化）
    pass
```

Unsloth 的 `extract_quant_model_param_count()` 工具函数能正确计算量化模型的实际参数量——对于 `Params4bit` 类型的参数，它将 `numel()` 乘以 2，因为每个存储的 uint8 实际代表两个 4-bit 参数。

## 8.8 各精度级别的显存对比

以下表格展示了 LLaMA-2-7B 在不同精度下的模型权重显存占用：

| 精度 | 每参数字节数 | 权重显存 | 相对于 fp16 |
|------|------------|---------|-----------|
| float32 | 4.0 | 26.8 GB | 200% |
| float16 / bfloat16 | 2.0 | 13.4 GB | 100% |
| int8 | 1.0 | 6.7 GB | 50% |
| NF4 (无双重量化) | 0.56 | 3.8 GB | 28% |
| NF4 (含双重量化) | 0.52 | 3.5 GB | 26% |

加上 LoRA 适配器（r=16，全部七层）约 160M 参数（320 MB），以及 AdamW 优化器状态（LoRA 参数的 3 倍，约 960 MB），QLoRA 微调的总显存需求约为 5-6 GB。Unsloth 通过融合内核和内存优化进一步将这一数字压缩到 4-5 GB，使得在 Google Colab 的免费 T4 GPU（15 GB 显存）上甚至可以微调 13B 参数的模型。

## 8.9 量化带来的精度影响

4-bit 量化不可避免地引入量化误差，但 QLoRA 的设计巧妙地缓解了这一问题。NF4 针对正态分布权重的信息论最优量化确保了误差的最小化，而 LoRA 适配器在全精度下训练则保证了梯度信号的准确性。实践表明，QLoRA 微调后的模型性能与全精度 LoRA 微调几乎无差异，这也是 Unsloth 默认推荐 `load_in_4bit=True` 的原因。

需要注意的是，4-bit 量化仅用于训练阶段的基础权重存储。最终部署时，用户可以通过 Unsloth 的 `save_pretrained_merged()` 将 LoRA 权重合并回反量化后的基础权重，并以 float16 格式导出，确保推理精度不受量化影响。
