# 第15章 支持的模型

Unsloth 的核心竞争力在于对主流大语言模型架构提供深度优化的训练支持。然而，这种深度优化也意味着每种模型架构都需要专门适配的 Triton 内核和内存优化逻辑。本章将全面梳理 Unsloth 支持的模型生态，解析新模型适配的技术机制，并探讨架构兼容性的边界与局限。

## Llama 家族

Llama 系列是 Unsloth 支持最完善、优化最深入的模型家族，也是整个框架最初的适配目标。

### Llama 2

Llama 2 是 Meta 于 2023 年发布的开源基座模型，包括 7B、13B、70B 三个规模。其架构特征包括：分组查询注意力（GQA，仅 70B 使用）、RoPE 位置编码、SwiGLU 激活函数、RMSNorm 归一化。Unsloth 对 Llama 2 全系列提供优化支持：

```python
from unsloth import FastLanguageModel

# Llama 2 系列加载示例
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/llama-2-7b-bnb-4bit",  # 预量化版本
    max_seq_length=4096,
    load_in_4bit=True,
)
```

### Llama 3 与 Llama 3.1

Llama 3 引入了全新的基于 `tiktoken` 的 BPE 分词器（词表从 32K 扩展到 128K），并在所有规模上统一使用 GQA。Llama 3.1 进一步将上下文长度扩展至 128K token，并新增了 405B 规模。架构层面的关键变化包括：

- **分词器差异**：从 SentencePiece 迁移到 tiktoken，Unsloth 的分词器处理逻辑需相应适配。
- **RoPE 缩放**：Llama 3.1 使用了改进的 RoPE 频率缩放方案以支持超长上下文。Unsloth 的 RoPE 内核实现了对应的缩放逻辑。

### Llama 3.2

Llama 3.2 新增了轻量级的 1B 和 3B 文本模型，以及 11B 和 90B 的多模态版本。Unsloth 主要支持其文本模型变体，多模态版本的视觉编码器部分目前不在优化范围内。

## Mistral 与 Mixtral

### Mistral 7B

Mistral 7B 引入了滑动窗口注意力（Sliding Window Attention, SWA），窗口大小为 4096 token。Unsloth 的注意力内核实现了对 SWA 的高效支持，避免了对完整注意力矩阵的计算：

```python
# Mistral 模型加载
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/mistral-7b-v0.3-bnb-4bit",
    max_seq_length=8192,
    load_in_4bit=True,
)
```

### Mixtral 8x7B（MoE 架构）

Mixtral 是混合专家（Mixture of Experts）架构的代表模型，拥有 8 个专家和一个门控路由网络。MoE 架构对 Unsloth 的优化策略提出了独特挑战——每个 token 只激活 2 个专家，因此传统的统一内核优化无法直接套用。Unsloth 通过专门的稀疏矩阵乘法内核来处理专家路由后的分组计算。

## Gemma 与 Gemma 2

Google 的 Gemma 系列基于 Gemini 架构简化而来。Gemma 2B/7B 与标准 Transformer 的主要差异在于：

- 使用 `GeGLU` 而非 `SwiGLU` 激活函数。
- 嵌入层和输出层共享权重（tied embeddings）。
- RMSNorm 的缩放参数初始化策略不同。

Gemma 2 在架构上引入了交替的局部与全局注意力层以及 Logit Soft-Capping 机制。Unsloth 针对这些差异都提供了专门的内核实现。

## Qwen 与 Qwen 2

阿里的通义千问 Qwen 系列在中文任务上表现出色。Qwen 2 支持 0.5B 到 72B 的多种规模，架构上与 Llama 较为相似但存在细节差异，如不同的 RoPE 基频设置和注意力偏置（bias）的使用策略。Unsloth 对 Qwen 2 全系列提供支持：

```python
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-7B-bnb-4bit",
    max_seq_length=4096,
    load_in_4bit=True,
)
```

## Phi-3 与 Phi-4

微软的 Phi 系列以小参数量实现了令人印象深刻的性能。Phi-3 的架构特色包括长上下文支持（128K）和改进的 RoPE 实现。Phi-4 在训练数据和架构上进一步优化。Unsloth 支持 Phi-3-mini（3.8B）和 Phi-3-medium（14B）等变体。

## Yi 与 DeepSeek

零一万物的 Yi 系列和 DeepSeek 系列本质上都是 Llama 架构的变体，在训练数据和部分超参数上有所调整。由于架构兼容性，Unsloth 对这些模型的支持相对容易实现——大部分优化内核可以直接复用 Llama 的实现。

DeepSeek-V2/V3 引入了创新的多头潜注意力（Multi-head Latent Attention, MLA）机制，与标准 GQA 的计算模式存在本质差异，对应的内核适配工作更为复杂。

## CodeLlama

CodeLlama 是 Llama 2 在代码数据上的继续预训练版本，架构完全相同，因此无需额外适配。Unsloth 支持 CodeLlama 的所有变体，包括 Instruct 和 Python 专用版本。

## 模型映射注册表

Unsloth 通过内部的模型映射注册表来管理不同架构的适配关系。其核心数据结构是一个从 HuggingFace 模型类型到 Unsloth 优化实现的映射表：

```python
# Unsloth 模型映射的简化表示
MODEL_REGISTRY = {
    "LlamaForCausalLM":   FastLlamaModel,
    "MistralForCausalLM": FastMistralModel,
    "GemmaForCausalLM":   FastGemmaModel,
    "Gemma2ForCausalLM":  FastGemma2Model,
    "Qwen2ForCausalLM":   FastQwen2Model,
    "Phi3ForCausalLM":    FastPhi3Model,
    "MixtralForCausalLM": FastMixtralModel,
    # ... 更多架构
}

def get_model_class(model_type: str):
    """根据模型类型获取对应的优化实现"""
    if model_type not in MODEL_REGISTRY:
        raise NotImplementedError(
            f"Unsloth 尚未支持 {model_type} 架构。"
            f"支持的架构: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[model_type]
```

当 `FastLanguageModel.from_pretrained` 被调用时，框架首先读取模型的 `config.json` 获取 `architectures` 字段，然后在注册表中查找对应的优化类。如果找不到匹配项，则回退到 HuggingFace 原生实现（无 Unsloth 优化）。

## 新增模型支持的技术流程

为 Unsloth 适配一种新的模型架构，通常涉及以下工作：

1. **架构分析**：研究目标模型的注意力机制、激活函数、归一化方式等与已支持架构的差异。
2. **内核适配**：修改或编写 Triton 内核以适应新的计算模式。对于与 Llama 架构相似的模型，通常只需调整少量参数。
3. **前向传播修补**：编写 `monkey_patch` 函数替换 HuggingFace 模型的前向传播逻辑。
4. **分词器兼容**：确保新模型的分词器在训练和 GGUF 导出中正确工作。
5. **正确性验证**：对比优化前后的模型输出，确保数值一致性在浮点误差范围内。

## 架构兼容性矩阵

并非所有优化技术对所有架构都适用。以下是关键优化与模型架构的兼容关系：

- **Flash Attention 优化**：所有支持 GQA/MHA 的架构均可受益，MLA 架构需要专门实现。
- **RoPE 内核融合**：要求标准的旋转位置编码实现，ALiBi 等替代方案不适用。
- **SwiGLU/GeGLU 融合**：需要根据具体激活函数编写对应内核。
- **4-bit 量化训练**：依赖 bitsandbytes 的 `Linear4bit`，理论上对所有线性层通用。

## 局限性与展望

目前 Unsloth 尚不支持或仅有限支持以下架构类型：

- **编码器-解码器模型**（如 T5、BART）：框架设计面向仅解码器架构。
- **多模态模型的视觉部分**：如 LLaVA、Llama 3.2-Vision 的视觉编码器。
- **状态空间模型**（如 Mamba）：非 Transformer 架构，需要完全不同的优化策略。
- **超大规模 MoE 模型**（如 Mixtral 8x22B）：虽然架构上支持，但显存需求可能超出单机限制。

随着社区贡献和框架迭代，支持的模型范围在持续扩展。Unsloth 团队通常会在主流模型发布后的数周内完成适配，确保用户能第一时间使用优化的训练流程。
