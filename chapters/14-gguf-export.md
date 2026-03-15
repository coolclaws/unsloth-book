# 第14章 GGUF 导出

将微调后的模型部署到实际生产环境中，格式转换是不可绕过的环节。GGUF（GPT-Generated Unified Format）作为 llama.cpp 生态的标准模型格式，已成为本地化大语言模型部署的事实标准。Unsloth 提供了从训练到 GGUF 导出的一站式流程，极大地简化了部署链路。本章将深入分析 GGUF 导出管线的每一个技术细节。

## GGUF 格式概述

GGUF 是 llama.cpp 项目从早期 GGML 格式演进而来的二进制模型格式。它采用单文件设计，将模型元数据、分词器配置和量化权重封装在一个自描述的二进制文件中。其结构如下：

- **文件头**：魔数（`GGUF`）、版本号、张量数量、元数据键值对数量。
- **元数据区**：以键值对形式存储模型架构信息（层数、隐藏维度、注意力头数等）、分词器词表及合并规则、量化参数等。
- **张量数据区**：所有模型权重按对齐要求连续存储，每个张量附带名称、形状、数据类型和偏移量信息。

GGUF 的核心优势在于其与 llama.cpp 推理引擎的无缝集成。llama.cpp 支持在纯 CPU、Apple Metal、CUDA 等多种后端上高效推理，配合 GGUF 格式的多种量化类型，使得在消费级硬件上运行 70B 级别模型成为可能。

## save_pretrained_gguf 方法

Unsloth 在 `FastLanguageModel` 上实现了 `save_pretrained_gguf` 方法，这是整个导出流程的入口：

```python
from unsloth import FastLanguageModel

# 训练完成后导出 GGUF
model.save_pretrained_gguf(
    "output_dir",
    tokenizer,
    quantization_method="q4_k_m",  # 指定量化类型
)
```

该方法内部执行以下关键步骤：

### 第一步：LoRA 权重合并

如果模型在训练时使用了 LoRA 适配器，导出前必须将适配器权重合并回基座模型。这一步的数学表达非常直接——对于原始权重矩阵 $W_0$ 和 LoRA 低秩分解 $BA$，合并后的权重为：

$$W = W_0 + \alpha \cdot BA / r$$

其中 $\alpha$ 是 LoRA 缩放系数，$r$ 是秩。Unsloth 的合并实现会先将 4-bit 量化的基座权重反量化为 FP16，再与 LoRA 权重相加：

```python
def merge_and_unload(model):
    """合并 LoRA 权重到基座模型"""
    for name, module in model.named_modules():
        if hasattr(module, 'lora_A') and hasattr(module, 'lora_B'):
            # 反量化基座权重
            base_weight = dequantize_4bit(module.weight)
            # 计算 LoRA 增量
            lora_delta = (module.lora_B.weight @ module.lora_A.weight) * module.scaling
            # 合并
            merged_weight = base_weight + lora_delta
            module.weight = torch.nn.Parameter(merged_weight)
            # 移除 LoRA 层
            del module.lora_A, module.lora_B
    return model
```

### 第二步：HuggingFace 格式保存

合并后的模型首先以标准 HuggingFace `safetensors` 格式保存到临时目录。这一步确保权重处于 FP16 精度的"干净"状态，为后续的 GGUF 量化转换提供统一的输入。

### 第三步：GGUF 转换与量化

Unsloth 调用 llama.cpp 项目提供的 `convert.py` 脚本（或其内置的转换逻辑）将 HuggingFace 格式转换为 GGUF。这个过程中最核心的决策是量化类型的选择。

## 支持的量化类型

GGUF 格式支持丰富的量化类型，Unsloth 主要支持以下常用选项：

| 量化类型 | 位宽 | 描述 | 典型模型大小（7B）|
|---------|------|-----|-----------------|
| `f16` | 16-bit | 半精度浮点，无损 | ~13.5 GB |
| `q8_0` | 8-bit | Per-block 对称量化 | ~7.2 GB |
| `q5_k_m` | 5-bit | K-Quant 混合精度 | ~5.0 GB |
| `q4_k_m` | 4-bit | K-Quant 混合精度（推荐）| ~4.1 GB |
| `q3_k_m` | 3-bit | K-Quant 混合精度 | ~3.3 GB |
| `q2_k` | 2-bit | K-Quant 极低精度 | ~2.7 GB |

K-Quant（K-means Quantization）系列是目前最推荐的量化方案。以 `q4_k_m` 为例，其中 `4` 表示主体位宽，`k` 表示使用 K-Quant 算法，`m` 表示 medium 级别的混合精度策略。K-Quant 的核心思想是对不同层采用不同的量化精度——注意力层的关键矩阵（如 `q_proj`、`k_proj`）使用稍高的精度以保护模型质量，而前馈网络层则使用更激进的压缩。

```python
# 多种量化类型的批量导出
quantization_types = ["q4_k_m", "q5_k_m", "q8_0", "f16"]

for quant_type in quantization_types:
    model.save_pretrained_gguf(
        f"output_{quant_type}",
        tokenizer,
        quantization_method=quant_type,
    )
    print(f"已导出 {quant_type} 格式")
```

## 分词器导出

GGUF 文件内嵌分词器信息，这是其单文件自包含设计的重要组成部分。导出过程中，Unsloth 将 HuggingFace 分词器的以下信息写入 GGUF 元数据：

- **词表**（vocabulary）：所有 token 及其对应 ID。
- **合并规则**（merges）：BPE 分词器的合并优先级列表。
- **特殊 token**：`bos_token`、`eos_token`、`pad_token` 等的 ID 映射。
- **分词器类型**：标注为 BPE、SentencePiece 或其他类型。

不同模型系列的分词器差异是导出中最容易出现兼容性问题的环节。例如 Llama 3 使用基于 `tiktoken` 的 BPE 分词器，而 Llama 2 使用 SentencePiece，两者在 GGUF 中的编码方式不同。Unsloth 的导出逻辑会根据模型架构自动选择正确的编码路径。

## push_to_hub_gguf：一键分享

导出完成后，Unsloth 提供了直接推送到 HuggingFace Hub 的便捷方法：

```python
# 导出并推送到 HuggingFace Hub
model.push_to_hub_gguf(
    "your-username/my-model-gguf",
    tokenizer,
    quantization_method="q4_k_m",
    token="hf_your_token_here",
)
```

该方法在本地完成 GGUF 转换后，将生成的 `.gguf` 文件上传至指定仓库。HuggingFace Hub 能自动识别 GGUF 文件并在模型页面展示量化信息。

## Ollama 集成

Ollama 是一个流行的本地大模型运行框架，原生支持 GGUF 格式。从 Unsloth 导出的模型可以直接导入 Ollama：

```python
# 导出为 Ollama 兼容格式
model.save_pretrained_gguf(
    "output_ollama",
    tokenizer,
    quantization_method="q4_k_m",
)
```

随后在终端中创建 Ollama 模型：

```bash
# 创建 Modelfile
cat > Modelfile << 'EOF'
FROM ./output_ollama/unsloth.Q4_K_M.gguf

TEMPLATE """{{ if .System }}<|start_header_id|>system<|end_header_id|>
{{ .System }}<|eot_id|>{{ end }}<|start_header_id|>user<|end_header_id|>
{{ .Prompt }}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
{{ .Response }}<|eot_id|>"""

PARAMETER temperature 0.7
PARAMETER top_p 0.9
EOF

# 创建并运行模型
ollama create my-model -f Modelfile
ollama run my-model
```

## 完整的导出工作流

下面展示一个从模型加载、微调到多格式导出的完整工作流：

```python
from unsloth import FastLanguageModel

# 1. 加载与微调（省略训练代码）
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Meta-Llama-3.1-8B-bnb-4bit",
    max_seq_length=2048,
    load_in_4bit=True,
)

# ... 训练过程 ...

# 2. 保存 LoRA 适配器（可选，便于后续恢复）
model.save_pretrained("lora_adapter")

# 3. 导出 GGUF（自动合并 LoRA）
model.save_pretrained_gguf("gguf_q4km", tokenizer, quantization_method="q4_k_m")
model.save_pretrained_gguf("gguf_q8",   tokenizer, quantization_method="q8_0")

# 4. 推送到 Hub
model.push_to_hub_gguf(
    "your-username/my-finetuned-llama3-GGUF",
    tokenizer,
    quantization_method=["q4_k_m", "q8_0"],  # 可同时推送多种量化版本
    token="hf_your_token_here",
)
```

需要注意的是，GGUF 导出过程中 LoRA 合并这一步会将整个模型反量化至 FP16 精度，因此需要足够的系统内存（非显存）。对于 70B 级别模型，建议至少准备 140 GB 内存。Unsloth 在实现中会尽量利用内存映射和分片处理来降低峰值内存占用，但这仍然是大模型导出时需要重点关注的资源瓶颈。
