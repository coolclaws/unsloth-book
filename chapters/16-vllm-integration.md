# 第16章 vLLM 集成

大语言模型的训练只是整个生命周期的一半——模型训练完成后，如何高效地部署推理服务才是真正产生业务价值的关键环节。vLLM 作为当前最主流的高性能推理引擎之一，与 Unsloth 的训练流程形成了天然的互补。本章将深入探讨如何将 Unsloth 微调后的模型无缝部署到 vLLM 推理服务中。

## vLLM 与 PagedAttention 机制

vLLM 的核心创新在于其 PagedAttention 机制。传统推理框架在处理 KV Cache 时，需要为每个请求预分配一段连续的显存空间，这会导致严重的显存碎片化问题。PagedAttention 借鉴了操作系统虚拟内存的分页思想，将 KV Cache 切分为固定大小的块（block），通过块表（block table）进行间接寻址，从而实现非连续的显存分配。

这种设计带来了两个关键优势：其一，显存利用率从传统方案的 20%-40% 提升到接近 100%；其二，不同请求之间可以共享 KV Cache 的物理块，这对于使用相同系统提示词的场景尤其有价值。

```python
# vLLM 的核心推理接口非常简洁
from vllm import LLM, SamplingParams

sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=512,
)

llm = LLM(model="your-unsloth-model-path")
outputs = llm.generate(["请解释什么是注意力机制"], sampling_params)
```

## 导出 vLLM 兼容的模型格式

Unsloth 微调后的模型通常以 LoRA 适配器的形式存在。要部署到 vLLM，最直接的方式是将 LoRA 权重合并回基础模型，生成一个完整的模型文件。Unsloth 提供了 `save_pretrained_merged` 方法来完成这一操作：

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/llama-3-8b-bnb-4bit",
    max_seq_length=2048,
    load_in_4bit=True,
)

# 训练完成后，合并并保存为 16 位精度模型
model.save_pretrained_merged(
    "output_merged_model",
    tokenizer,
    save_method="merged_16bit",  # 可选: merged_16bit, merged_4bit, lora
)
```

`save_method` 参数决定了导出格式。`merged_16bit` 将 LoRA 权重与基础模型合并后以 float16 保存，这是 vLLM 最原生支持的格式。`merged_4bit` 则保存为 GPTQ 4bit 量化格式，适合显存受限的部署场景。如果选择 `lora`，则仅保存适配器权重，需要 vLLM 的 LoRA 服务功能来加载。

在合并过程中，Unsloth 内部执行的关键操作是对每一层的权重矩阵进行反量化和合并：

```python
# 合并的核心逻辑（简化版）
# W_merged = dequant(W_base) + scaling * (B @ A)
# 其中 A, B 是 LoRA 低秩矩阵，scaling = alpha / rank
merged_weight = base_weight.dequantize() + (lora_B @ lora_A) * scaling_factor
```

## 使用 vLLM 服务 LoRA 适配器

vLLM 从 0.3.0 版本开始支持动态加载 LoRA 适配器，这意味着你可以在同一个基础模型上同时服务多个不同的微调版本，而无需为每个版本单独部署一套推理服务：

```python
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

llm = LLM(
    model="meta-llama/Llama-3-8B",
    enable_lora=True,
    max_lora_rank=64,
)

# 为不同的请求指定不同的 LoRA 适配器
lora_request_medical = LoRARequest("medical_adapter", 1, "path/to/medical_lora")
lora_request_legal = LoRARequest("legal_adapter", 2, "path/to/legal_lora")

medical_output = llm.generate(
    ["患者主诉头痛三天，请给出诊断建议"],
    SamplingParams(max_tokens=256),
    lora_request=lora_request_medical,
)

legal_output = llm.generate(
    ["请分析本案中的合同违约责任"],
    SamplingParams(max_tokens=256),
    lora_request=lora_request_legal,
)
```

使用此方式时，需确保 Unsloth 训练时的 LoRA rank 不超过 vLLM 配置的 `max_lora_rank`。此外，Unsloth 默认保存的适配器格式与 vLLM 的 LoRA 加载器完全兼容，无需任何额外转换。

## 推理性能对比

将 Unsloth 微调后的 Llama-3-8B 模型部署到不同推理框架上，在 A100-80GB 上的典型性能表现如下：

| 推理框架 | 吞吐量 (tokens/s) | 首 Token 延迟 (ms) | 并发支持 |
|---------|------------------|-------------------|---------|
| HF generate | 35-50 | 80-120 | 差 |
| TGI | 180-250 | 25-40 | 好 |
| vLLM | 220-320 | 20-35 | 优秀 |

vLLM 在高并发场景下优势尤为明显。其连续批处理（continuous batching）机制允许新请求在不等待当前批次完成的情况下立即加入处理队列，避免了传统静态批处理中短请求等待长请求的问题。

## API 服务与流式生成

vLLM 内置了兼容 OpenAI API 格式的 HTTP 服务器，可以一键启动：

```bash
python -m vllm.entrypoints.openai.api_server \
    --model output_merged_model \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.90
```

客户端可以直接使用 OpenAI SDK 进行调用，支持流式输出：

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

stream = client.chat.completions.create(
    model="output_merged_model",
    messages=[{"role": "user", "content": "用Python实现快速排序"}],
    stream=True,
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

## 生产部署架构

一个典型的生产级部署架构通常包含以下几个层次：前端负载均衡器（如 Nginx）负责请求分发；多个 vLLM Worker 实例分布在不同 GPU 上处理推理请求；Prometheus + Grafana 负责监控吞吐量、延迟和显存使用率等关键指标。

对于需要张量并行的大模型（如 70B 参数量级），vLLM 支持 `--tensor-parallel-size` 参数将模型切分到多张 GPU 上。Unsloth 导出的合并模型无需任何特殊处理即可直接使用张量并行推理，vLLM 会自动处理权重切分和通信。

在实际部署中，建议将 `--gpu-memory-utilization` 设置为 0.85-0.92 之间，预留一部分显存用于处理突发的长序列请求。同时，合理配置 `--max-num-seqs` 参数来控制最大并发请求数，避免因过度并发导致的 OOM 错误。
