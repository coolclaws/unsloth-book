# 第10章 训练循环

Unsloth 并未从零构建训练框架，而是深度集成了 HuggingFace 生态中的 TRL（Transformer Reinforcement Learning）库。其核心思路是在 `SFTTrainer` 之上做针对性的包装与优化，使得用户可以在几乎不改变原有训练代码的前提下，享受到显著的速度提升和显存节约。本章将从训练循环的全生命周期出发，逐一剖析 Unsloth 在各环节的设计选择。

## 10.1 SFTTrainer 与 UnslothTrainer

HuggingFace TRL 提供的 `SFTTrainer` 是当前社区最通用的指令微调训练器。Unsloth 在此基础上提供了 `UnslothTrainer`，其继承关系如下：

```python
from trl import SFTTrainer
from unsloth import UnslothTrainer, UnslothTrainingArguments

# UnslothTrainer 继承自 SFTTrainer，
# 添加了 embedding 学习率分组、智能梯度检查点等功能
class UnslothTrainer(SFTTrainer):
    ...
```

对于大多数场景，直接使用 `SFTTrainer` 配合 Unsloth 的 `FastLanguageModel` 即可获得加速效果。`UnslothTrainer` 则在此基础上额外支持 `embedding_learning_rate` 等高级参数——通常建议将嵌入层的学习率设为主学习率的 1/5 到 1/10，以避免预训练词表表示被过度扰动。

## 10.2 UnslothTrainingArguments

`UnslothTrainingArguments` 扩展了 HuggingFace 的 `TrainingArguments`，新增了若干 Unsloth 特有字段：

```python
training_args = UnslothTrainingArguments(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    warmup_steps=5,
    max_steps=60,
    learning_rate=2e-4,
    embedding_learning_rate=2e-5,  # 嵌入层独立学习率
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    logging_steps=1,
    optim="adamw_8bit",
    output_dir="outputs",
)
```

其中 `embedding_learning_rate` 的实现原理是在优化器参数组（param groups）中将 `embed_tokens` 和 `lm_head` 单独分组，赋予不同的学习率。这在训练包含新增特殊标记的模型时尤为重要——嵌入层的梯度尺度往往与 LoRA 适配层差异极大，统一学习率容易导致训练不稳定。

## 10.3 数据准备与 Chat Template

Unsloth 在数据处理上做了大量简化工作。`unsloth.chat_templates` 模块提供了主流模型的对话模板，支持 ChatML、Llama-3、Alpaca 等格式：

```python
from unsloth.chat_templates import get_chat_template

tokenizer = get_chat_template(
    tokenizer,
    chat_template="llama-3",
)
```

对于指令微调数据集，Unsloth 推荐使用 `formatting_func` 将原始数据转换为模型所需的对话格式：

```python
def formatting_func(examples):
    convos = examples["conversations"]
    texts = [
        tokenizer.apply_chat_template(
            convo, tokenize=False, add_generation_prompt=False
        )
        for convo in convos
    ]
    return {"text": texts}

from datasets import load_dataset
dataset = load_dataset("philschmid/guanaco-sharegpt", split="train")
dataset = dataset.map(formatting_func, batched=True)
```

这一流程通过 `datasets` 库的惰性映射实现，不会一次性将所有数据加载到内存中，从而支持大规模数据集的高效处理。

## 10.4 仅训练回复部分

在指令微调场景中，我们通常希望损失函数只计算模型回复部分，而忽略用户输入。Unsloth 提供了 `train_on_responses_only` 工具：

```python
from unsloth.chat_templates import train_on_responses_only

trainer = train_on_responses_only(
    trainer,
    instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
    response_part="<|start_header_id|>assistant<|end_header_id|>\n\n",
)
```

其实现原理是修改 data collator 的行为：在生成 `labels` 张量时，将指令部分对应位置的标签设为 `-100`（PyTorch 交叉熵损失函数的忽略索引），从而使梯度仅从回复 token 处回传。该函数支持传入多组模式（如包含工具调用角色的多轮对话），以应对复杂的对话结构。

## 10.5 序列打包（Packing）

传统的微调方式对 batch 内的短序列进行填充（padding），导致大量计算浪费在无效 token 上。Unsloth 实现了序列打包策略——将多条短样本拼接到 `max_seq_length` 的长度，中间以特殊分隔符或 attention mask 区分：

```python
from trl import SFTTrainer, SFTConfig

sft_config = SFTConfig(
    max_seq_length=2048,
    packing=True,  # 启用序列打包
    ...
)
trainer = SFTTrainer(
    model=model,
    args=sft_config,
    train_dataset=dataset,
    processing_class=tokenizer,
)
```

打包的核心优势在于 GPU 利用率的提升。在典型的指令数据集中，样本长度分布高度不均——从数十 token 到数千 token 不等。打包后每个 batch 的有效 token 数量显著增加，训练吞吐量可提升 2-3 倍。Unsloth 的打包算法还确保了注意力掩码的正确性，避免不同样本之间的信息泄漏。

## 10.6 混合精度训练

Unsloth 默认根据 GPU 能力自动选择混合精度策略：

```python
fp16 = not torch.cuda.is_bf16_supported()
bf16 = torch.cuda.is_bf16_supported()
```

在 Ampere 架构及更新的 GPU（如 A100、RTX 3090/4090）上，`bf16` 是首选——其动态范围比 `fp16` 更大，训练稳定性更好，不需要损失缩放（loss scaling）。对于较老的 GPU（如 V100），则回退到 `fp16` 并由 PyTorch 的 `GradScaler` 自动处理数值溢出。

Unsloth 的自定义 Triton 内核在 bf16 精度下进行了专门优化，前向和反向传播均在低精度下完成计算，仅在权重更新时提升到 fp32，从而在保证数值精度的同时最大化计算吞吐。

## 10.7 训练步骤生命周期

一次完整的训练步骤在 Unsloth 中经历以下阶段：

1. **数据加载**：DataLoader 从打包后的数据集中取出一个 batch，包含 `input_ids`、`attention_mask`、`labels`。
2. **前向传播**：模型以混合精度执行前向计算，Unsloth 的融合内核处理 RoPE 编码、交叉熵损失等运算。
3. **损失计算**：仅对 `labels != -100` 的位置计算交叉熵，实现选择性训练。
4. **反向传播**：梯度通过 LoRA 适配层回传，冻结参数不参与梯度计算。
5. **梯度累积**：若 `gradient_accumulation_steps > 1`，则累积多步梯度后再执行优化器更新。
6. **参数更新**：AdamW（或其 8-bit 变体）更新 LoRA 参数和（可选的）嵌入层参数。

整个流程与标准 HuggingFace Trainer 完全兼容，这意味着所有的回调（Callback）、日志记录、模型保存等机制都可以无缝使用。Unsloth 的加速来自底层内核的替换，而非训练循环结构的改变——这是其设计中最精妙之处。
