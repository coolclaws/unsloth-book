# 第11章 梯度检查点

梯度检查点（Gradient Checkpointing）是大模型训练中最重要的显存优化技术之一。Unsloth 在 PyTorch 原生梯度检查点的基础上做了深度改造，实现了激活值的 CPU 卸载和选择性检查点策略，在仅增加约 2% 时间开销的前提下将显存占用降低 30% 以上。本章将深入分析其实现原理。

## 11.1 梯度检查点的基本原理

在标准的反向传播中，前向传播时计算的所有中间激活值（activations）都需要保存在显存中，以供反向传播计算梯度时使用。对于一个 L 层的 Transformer 模型，每层的激活值都需要常驻显存，这导致激活内存与层数和序列长度成正比增长。

梯度检查点的核心思想是**用计算换内存**：前向传播时不保存中间激活值（或仅保存部分），反向传播到某一层时重新执行该层的前向计算以恢复所需的激活值。

```python
# PyTorch 标准梯度检查点用法
from torch.utils.checkpoint import checkpoint

def custom_forward(module, *inputs):
    return module(*inputs)

# 不保存中间激活，反向传播时重新计算
output = checkpoint(custom_forward, layer, hidden_states, use_reentrant=False)
```

标准实现的显存节约是显著的——对于 32 层模型，理论上可将激活内存从 O(L) 降至 O(sqrt(L))——但代价是约 33% 的额外计算时间，因为每一层的前向计算要执行两次。

## 11.2 Unsloth 的智能梯度检查点

Unsloth 的梯度检查点远不止于标准实现。通过 `use_gradient_checkpointing="unsloth"` 参数激活后，框架将应用一套精心设计的优化策略：

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Llama-3.2-1B",
    max_seq_length=2048,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    use_gradient_checkpointing="unsloth",  # 启用 Unsloth 智能检查点
)
```

与 PyTorch 默认的 `use_reentrant=True` 不同，Unsloth 使用 `use_reentrant=False` 的非重入式检查点。非重入式检查点对动态计算图的兼容性更好，且不会出现重入式检查点在某些场景下梯度计算错误的问题。

## 11.3 Unsloth_Offloaded_Gradient_Checkpointer

Unsloth 梯度检查点的核心实现是 `Unsloth_Offloaded_Gradient_Checkpointer` 类，位于 `unsloth_zoo.gradient_checkpointing` 模块中。该类继承自 `torch.autograd.Function`，通过自定义前向和反向传播逻辑实现激活值的 CPU 卸载：

```python
class Unsloth_Offloaded_Gradient_Checkpointer(torch.autograd.Function):
    @staticmethod
    @torch.cuda.amp.custom_fwd
    def forward(ctx, forward_function, hidden_states, *args):
        # 将激活值异步转移到 CPU
        saved_hidden_states = hidden_states.to("cpu", non_blocking=True)
        # 在 no_grad 上下文中执行前向传播
        with torch.no_grad():
            output = forward_function(hidden_states, *args)
        # 保存必要信息供反向传播使用
        ctx.save_for_backward(saved_hidden_states)
        ctx.forward_function = forward_function
        ctx.args = args
        return output

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, grad_output):
        # 从 CPU 恢复激活值到 GPU
        (saved_hidden_states,) = ctx.saved_tensors
        hidden_states = saved_hidden_states.to("cuda", non_blocking=True)
        hidden_states.requires_grad_(True)
        # 重新执行前向传播以计算梯度
        with torch.enable_grad():
            output = ctx.forward_function(hidden_states, *ctx.args)
        output.backward(grad_output)
        return (None, hidden_states.grad,) + (None,) * len(ctx.args)
```

以上为简化后的伪代码，实际实现包含更多细节处理。关键设计要点包括：

**异步内存转移**：`non_blocking=True` 参数使得 CPU-GPU 之间的数据拷贝与 GPU 计算并行执行，通过 CUDA 流的异步特性隐藏大部分数据传输延迟。

**选择性保存**：并非所有中间张量都被卸载，只有占用显存最大的 `hidden_states` 被转移到 CPU，而较小的张量（如注意力掩码、位置编码）仍保留在 GPU 上。

**混合精度兼容**：`@torch.cuda.amp.custom_fwd` 和 `@torch.cuda.amp.custom_bwd` 装饰器确保在自动混合精度训练中，前向和反向传播的数值精度处理正确。

## 11.4 与 LoRA 的协同

梯度检查点与 LoRA 的结合尤为重要。在 LoRA 微调中，基础模型的权重被冻结，梯度仅通过低秩适配矩阵回传。这意味着检查点重计算时，大部分参数的梯度不需要保存，进一步降低了显存开销。

Unsloth 的 `patch_unsloth_smart_gradient_checkpointing` 函数会根据模型结构自动决定哪些层启用检查点。其启发式策略考虑以下因素：

- **层的激活值大小**：隐藏维度较大的层优先检查点。
- **LoRA 适配层的位置**：包含可训练参数的层需要保留更多上下文。
- **相邻层的依赖关系**：避免对连续多层同时检查点导致重计算链过长。

这种选择性策略使得 Unsloth 在显存节约和计算开销之间达到了比标准全层检查点更优的平衡点。

## 11.5 显存节约分析

以 Llama-3-8B 模型在 2048 序列长度下的微调为例，各策略的显存对比如下：

| 策略 | 激活内存 | 额外时间开销 |
|------|---------|------------|
| 无检查点 | ~8 GB | 0% |
| PyTorch 标准检查点 | ~3 GB | ~33% |
| Unsloth 智能检查点 | ~2.2 GB | ~2% |

Unsloth 能将时间开销控制在 2% 以内的关键在于 CPU 卸载的异步特性。当 GPU 在处理当前层的计算时，上一层的激活值已经在后台完成了 CPU 到 GPU 的传输。现代 PCIe 4.0 总线提供约 32 GB/s 的双向带宽，对于每层数十 MB 的激活值而言，传输时间可以被计算时间完全掩盖。

## 11.6 启用与调试

在实际使用中，梯度检查点的启用非常简单：

```python
# 方式一：通过 FastLanguageModel 配置（推荐）
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    use_gradient_checkpointing="unsloth",
)

# 方式二：在 TrainingArguments 中配置
training_args = UnslothTrainingArguments(
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    ...
)
```

推荐使用方式一，因为 `"unsloth"` 选项会自动激活 CPU 卸载和智能检查点策略。方式二则使用 PyTorch 默认的检查点实现，虽然也能节约显存，但效果不及 Unsloth 的定制方案。

需要注意的一个常见问题是：`UnslothTrainer` 在某些版本中会默认启用梯度检查点。如果你需要在调试阶段关闭该功能以获得更快的迭代速度，需要显式传入 `gradient_checkpointing=False` 并确认其生效。在处理短序列、小 batch 的调试场景中，关闭检查点可以加快单步执行速度，便于快速验证训练逻辑。
