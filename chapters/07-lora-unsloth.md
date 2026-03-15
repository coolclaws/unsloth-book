# 第7章 Unsloth LoRA

## 7.1 LoRA 的数学基础

LoRA（Low-Rank Adaptation）的核心思想极为简洁：冻结预训练模型的权重矩阵 $W_0 \in \mathbb{R}^{d \times k}$，通过引入两个低秩矩阵的乘积来表示权重更新：

$$W = W_0 + \Delta W = W_0 + BA$$

其中 $B \in \mathbb{R}^{d \times r}$、$A \in \mathbb{R}^{r \times k}$，秩 $r \ll \min(d, k)$。在前向传播中，输出变为：

$$h = W_0 x + \frac{\alpha}{r} BAx$$

这里 $\alpha$ 是缩放因子，控制 LoRA 适配器对原始权重的影响幅度。训练时只需优化 $A$ 和 $B$，参数量从 $d \times k$ 骤降至 $r \times (d + k)$。对于 LLaMA-7B 的一个 4096×4096 的注意力投影矩阵，若取 $r=16$，可训练参数量仅为原来的 $0.78\%$。

在初始化策略上，矩阵 $A$ 通常采用 Kaiming 均匀分布初始化，而矩阵 $B$ 初始化为零矩阵。这样做的目的是确保训练开始时 $BA = 0$，LoRA 适配器的输出为零，模型行为与原始预训练模型完全一致。随着训练推进，$B$ 逐渐偏离零矩阵，适配器开始发挥作用。这种"零初始化"策略保证了训练的平滑启动，避免了随机初始化可能导致的初期训练不稳定问题。

## 7.2 Unsloth 对 PEFT LoRA 的定制

Unsloth 并未从零实现 LoRA，而是在 HuggingFace PEFT 库的基础上进行深度定制。其核心入口是 `FastLanguageModel.get_peft_model()`，该方法封装了 PEFT 的 `get_peft_model()` 调用，但在前后插入了大量优化逻辑：

```python
from peft import LoraConfig, get_peft_model, PeftModelForCausalLM

def get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    use_rslora = False,
    use_dora = False,
    ...
):
    lora_config = LoraConfig(
        r = r,
        lora_alpha = lora_alpha,
        target_modules = target_modules,
        lora_dropout = lora_dropout,
        bias = "none",
        task_type = "CAUSAL_LM",
        use_rslora = use_rslora,
        use_dora = use_dora,
    )
    model = get_peft_model(model, lora_config)
    return model
```

值得注意的是，Unsloth 默认将 `lora_dropout` 设为 0。这并非疏忽——在 4-bit 量化场景下，dropout 会破坏量化后的内存对齐，且实验表明在 QLoRA 训练中 dropout 对正则化的贡献微乎其微。

## 7.3 目标模块的选择策略

Unsloth 默认对 Transformer 解码层中的七个线性投影全部应用 LoRA 适配器：

| 模块 | 所属组件 | 维度 (以 LLaMA-7B 为例) |
|------|---------|----------------------|
| `q_proj` | 自注意力 Query | 4096 → 4096 |
| `k_proj` | 自注意力 Key | 4096 → 4096 |
| `v_proj` | 自注意力 Value | 4096 → 4096 |
| `o_proj` | 自注意力输出 | 4096 → 4096 |
| `gate_proj` | MLP 门控 | 4096 → 11008 |
| `up_proj` | MLP 上投影 | 4096 → 11008 |
| `down_proj` | MLP 下投影 | 11008 → 4096 |

这种"全覆盖"策略不同于原始 LoRA 论文中仅对 `q_proj` 和 `v_proj` 施加适配器的做法。Unsloth 团队的实验表明，对全部七个模块施加 LoRA 在相同总参数预算下，往往优于仅对两个模块使用更高秩的配置。原因在于 MLP 层承载了模型大部分的知识存储能力，忽略 `gate_proj`、`up_proj` 和 `down_proj` 会显著限制微调的表达能力。

## 7.4 优化的 LoRA 线性层

Unsloth 的性能优势很大程度上来源于其自定义的 LoRA 计算内核。在 `unsloth/kernels/fast_lora.py` 中，框架定义了三个关键的 `torch.autograd.Function` 子类：

**LoRA_MLP**：将门控投影、上投影和下投影的 LoRA 计算融合为一个算子。前向传播中，SwiGLU 激活与 LoRA 增量的计算通过 Triton 内核一步完成，避免了中间张量的分配：

```python
class LoRA_MLP(torch.autograd.Function):
    @staticmethod
    @torch_amp_custom_fwd
    def forward(ctx, X, gate_W, up_W, down_W,
                gateA, gateB, gateS,
                upA, upB, upS,
                downA, downB, downS, ...):
        # 融合 gate 和 up 的前向计算
        e = matmul_lora(X, gate_W, gateA, gateB, gateS)
        g = matmul_lora(X, up_W, upA, upB, upS)
        # SwiGLU: h = silu(e) * g
        h = swiglu_fg_kernel(e, g)
        # 下投影
        i = matmul_lora(h, down_W, downA, downB, downS)
        return i
```

**LoRA_QKV**：将 Q、K、V 三个投影的 LoRA 计算合并，共享输入张量 $X$ 的内存访问，减少全局内存带宽消耗。

**LoRA_W**：针对单个投影（如 `o_proj`）的通用 LoRA 层，其反向传播中使用 `addmm_` 进行原地梯度累积：

```python
# 反向传播中的原地操作，避免中间张量分配
d_loraA.addmm_(h.t(), dY @ loraB.t(), alpha=scaling, beta=0)
d_loraB.addmm_(loraA.t() @ h.t(), dY, alpha=scaling, beta=0)
```

这些自定义算子的关键优化点在于：（1）使用 `matmul_lora()` 将基础权重乘法与 LoRA 增量乘法融合；（2）通过 `fast_dequantize()` 延迟反量化，仅在反向传播需要时才将 4-bit 权重解压为浮点数；（3）大量使用原地操作（`addmm_`、`out=` 参数）来避免临时张量的内存分配。

## 7.5 秩的选择策略

秩 $r$ 的选择是 LoRA 微调中的关键超参数。Unsloth 社区的经验法则如下：

- **r = 8**：适合轻量级任务适配，如风格迁移或简单的指令跟随
- **r = 16**：通用推荐值，在参数效率和表达能力间取得平衡
- **r = 32-64**：适合复杂任务或领域差异较大的场景，如代码生成、数学推理
- **r = 128+**：接近全量微调的效果，但训练成本也随之增加

`lora_alpha` 通常设为与 `r` 相等，使得有效缩放因子 $\alpha/r = 1$。若启用 RSLoRA，缩放因子变为 $\alpha / \sqrt{r}$，此时可以使用更大的 $r$ 而不必担心训练不稳定。

## 7.6 RSLoRA 与 DoRA 支持

**RSLoRA**（Rank-Stabilized LoRA）修改了缩放规则，将 $\alpha/r$ 替换为 $\alpha/\sqrt{r}$。这一看似微小的改动解决了一个关键问题：当提高秩 $r$ 时，标准 LoRA 的有效学习率会随之降低，RSLoRA 通过平方根缩放稳定了不同秩之间的训练动态。在 Unsloth 中启用 RSLoRA 只需设置 `use_rslora=True`。

**DoRA**（Weight-Decomposed Low-Rank Adaptation）将权重矩阵分解为幅度（magnitude）和方向（direction）两个分量，仅对方向分量施加 LoRA。DoRA 在某些任务上展现出优于标准 LoRA 的效果，但会引入额外的计算开销。Unsloth 通过 PEFT 库的原生实现支持 DoRA，设置 `use_dora=True` 即可。

## 7.7 PeftModelForCausalLM 的补丁

当用户加载一个已有的 LoRA 检查点时，PEFT 会将模型包装为 `PeftModelForCausalLM`。Unsloth 对此类模型执行额外的补丁操作，通过 `dispatch_model.patch_peft_model()` 将优化的前向传播注入到 PEFT 包装层中。这一步骤确保即使是从现有检查点恢复训练，也能获得 Unsloth 的加速收益。

此外，Unsloth 还会对冻结的基础权重执行设备卸载优化。`_offload_frozen_module_for_training()` 函数将不参与训练的原始权重移动到 CPU 内存，仅在前向传播时按需加载到 GPU，从而为 LoRA 的可训练参数和优化器状态腾出宝贵的显存空间。这种"按需加载"策略对于在低显存设备上训练大模型尤为关键。

## 7.8 权重合并与拆分

训练完成后，LoRA 权重可以合并回基础模型以消除推理时的额外计算：

```python
# 合并 LoRA 权重
merged_model = model.merge_and_unload()

# 或者通过 Unsloth 的保存接口自动处理
model.save_pretrained_merged("output_dir", tokenizer)
```

合并过程本质上是执行 $W = W_0 + \frac{\alpha}{r} BA$，将 LoRA 增量永久写入基础权重。Unsloth 的 `save_pretrained_merged` 方法会在保存前自动完成合并，并正确处理 4-bit 量化权重的反量化——先将 NF4 权重解压为 float16，再叠加 LoRA 增量，最后以 float16 格式保存。

## 7.8 内存收益分析

以 LLaMA-7B 为例，不同微调策略的显存占用对比：

| 策略 | 可训练参数 | 训练显存 (bs=1, seq=2048) |
|------|-----------|------------------------|
| 全量微调 (fp16) | 6.7B | ~28 GB |
| LoRA r=16 (fp16) | ~160M | ~18 GB |
| QLoRA r=16 (4-bit) | ~160M | ~6 GB |
| Unsloth QLoRA r=16 | ~160M | ~4.5 GB |

Unsloth 在 QLoRA 基础上进一步降低了约 25-30% 的显存消耗，这主要归功于融合内核减少中间张量、原地操作避免梯度缓冲区复制、以及智能梯度检查点策略。这使得在单张消费级 GPU（如 RTX 3060 12GB）上微调 7B 参数模型成为现实。

从优化器状态的角度来看，全量微调需要为全部 6.7B 参数维护 AdamW 的一阶矩和二阶矩估计，额外占用约 26.8 GB 显存。而 LoRA 仅需为约 160M 可训练参数维护优化器状态，开销不到 1 GB。这种数量级的差距正是 LoRA 在显存受限场景下不可替代的核心优势。结合 Unsloth 的内核级优化，用户可以在相同硬件条件下使用更大的批量大小或更长的序列长度，从而获得更高质量的微调结果。
