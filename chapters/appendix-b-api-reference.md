# 附录B API 参考

本附录汇总了 Unsloth 框架中最常用的公开 API，包括函数签名、参数说明、返回值类型及常见错误处理方式。所有 API 均以 `unsloth` 包当前稳定版本为准。

## B.1 FastLanguageModel.from_pretrained()

这是 Unsloth 最核心的入口函数，负责加载预训练模型并应用 Unsloth 的优化补丁。

```python
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name,
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
    token=None,
    device_map="sequential",
    rope_scaling=None,
    fix_tokenizer=True,
    trust_remote_code=False,
    use_gradient_checkpointing="unsloth",
)
```

**参数说明：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model_name` | `str` | 必填 | 模型名称或本地路径。支持 Hugging Face Hub 上的模型标识符（如 `"unsloth/llama-3-8b-bnb-4bit"`），也支持本地目录路径。 |
| `max_seq_length` | `int` | `2048` | 最大序列长度。Unsloth 会据此预分配 RoPE 缓存和 KV Cache。设置过大会浪费显存，设置过小则在推理时无法处理长文本。建议根据实际训练数据的长度分布设定。 |
| `dtype` | `torch.dtype` 或 `None` | `None` | 模型权重的数据类型。设为 `None` 时自动检测——Ampere 及更新架构的 GPU 使用 `bfloat16`，较旧的 GPU 使用 `float16`。也可显式指定 `torch.float16` 或 `torch.bfloat16`。 |
| `load_in_4bit` | `bool` | `True` | 是否以 4-bit 量化方式加载模型。启用时使用 bitsandbytes 的 NF4 量化，显存占用大幅降低。设为 `False` 则以 `dtype` 指定的精度加载全精度权重。 |
| `token` | `str` 或 `None` | `None` | Hugging Face Hub 的访问令牌。访问需要授权的模型（如 Llama 系列）时必须提供。也可通过 `HF_TOKEN` 环境变量设置。 |
| `device_map` | `str` 或 `dict` | `"sequential"` | 设备映射策略。`"sequential"` 按顺序将模型层分配到可用 GPU，这是 Unsloth 推荐的方式。多卡场景下也可传入自定义字典。 |
| `rope_scaling` | `dict` 或 `None` | `None` | RoPE 位置编码的缩放配置。用于扩展模型的上下文长度，例如 `{"type": "linear", "factor": 2.0}` 将上下文窗口扩展至两倍。 |
| `fix_tokenizer` | `bool` | `True` | 是否自动修复 tokenizer 的已知问题。Unsloth 内置了对多种模型 tokenizer 的兼容性补丁，建议保持开启。 |
| `trust_remote_code` | `bool` | `False` | 是否信任远程代码。加载自定义架构的模型时需设为 `True`，但存在安全风险，请仅对可信来源启用。 |
| `use_gradient_checkpointing` | `str` 或 `bool` | `"unsloth"` | 梯度检查点策略。`"unsloth"` 使用 Unsloth 优化的实现，比 PyTorch 原生方案节省约 30% 显存；设为 `True` 使用原生方案；设为 `False` 关闭。 |

**返回值：** 返回 `(model, tokenizer)` 元组。`model` 是经过 Unsloth 补丁优化的模型实例，`tokenizer` 是对应的分词器。

**常见错误：** 若显存不足，函数会抛出 `OutOfMemoryError`，此时应减小 `max_seq_length` 或确认 `load_in_4bit=True`。若模型名称无效，会抛出 `OSError` 并提示无法在 Hub 上找到对应仓库。

## B.2 FastLanguageModel.get_peft_model()

在加载基础模型后调用此函数，为模型注入 LoRA 适配器。

```python
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
    use_rslora=False,
    loftq_config=None,
    max_seq_length=2048,
)
```

**关键参数说明：**

- **`r`**（`int`，默认 `16`）：LoRA 的秩。较大的秩提供更强的表达能力，但增加可训练参数量和显存消耗。常用取值为 8、16、32、64。对于大多数微调任务，16 是一个良好的起点。
- **`target_modules`**（`list[str]`）：需要注入 LoRA 适配器的模块名称列表。Unsloth 支持对注意力层和 MLP 层的投影矩阵注入 LoRA。覆盖更多模块通常能提升微调效果，但也会增加训练开销。
- **`lora_alpha`**（`int`，默认 `16`）：LoRA 的缩放因子。实际缩放比例为 `lora_alpha / r`。通常设为与 `r` 相同的值，使缩放比例为 1。
- **`lora_dropout`**（`float`，默认 `0`）：LoRA 层的 dropout 比率。Unsloth 优化在 dropout 为 0 时效果最佳，非零值可能禁用部分内核融合优化。
- **`bias`**（`str`，默认 `"none"`）：偏置项的训练策略。`"none"` 表示不训练偏置，`"all"` 训练所有偏置，`"lora_only"` 仅训练 LoRA 层的偏置。
- **`use_rslora`**（`bool`，默认 `False`）：是否使用 Rank-Stabilized LoRA。启用时缩放因子变为 `lora_alpha / sqrt(r)`，在高秩场景下训练更稳定。

**返回值：** 返回注入了 LoRA 适配器的模型实例，类型为 `PeftModelForCausalLM`。

## B.3 模型保存与导出 API

Unsloth 提供了多种模型保存方式，分别适用于不同的部署场景。

### save_pretrained_merged()

```python
model.save_pretrained_merged(
    save_directory,
    tokenizer,
    save_method="merged_16bit",  # "merged_16bit" | "merged_4bit" | "lora"
    maximum_memory_usage=0.85,
)
```

将 LoRA 权重合并回基础模型后保存。`save_method` 决定保存格式——`"merged_16bit"` 以 16-bit 精度保存完整模型，适合后续用 vLLM 等引擎加载；`"merged_4bit"` 保存 4-bit 量化版本，体积更小但精度略有损失。`maximum_memory_usage` 控制合并过程中的最大显存占用比例，防止 OOM。

### save_pretrained_gguf()

```python
model.save_pretrained_gguf(
    save_directory,
    tokenizer,
    quantization_method="q4_k_m",
)
```

将模型导出为 GGUF 格式，可直接用 llama.cpp 或 Ollama 加载推理。`quantization_method` 支持多种量化方案：`"q4_k_m"` 是推荐的 4-bit 量化（精度与体积的良好平衡）；`"q5_k_m"` 提供更高精度；`"q8_0"` 为 8-bit 量化；`"f16"` 保存 16-bit 半精度。该函数内部调用 llama.cpp 的转换工具完成格式转换。

### save_pretrained_lora()

```python
model.save_pretrained(save_directory)
tokenizer.save_pretrained(save_directory)
```

仅保存 LoRA 适配器权重（不合并）。文件体积极小，通常仅几十 MB。加载时需要同时具备基础模型和适配器文件。适合需要在同一基础模型上切换多套适配器的场景。

## B.4 Hub 推送 API

### push_to_hub_merged()

```python
model.push_to_hub_merged(
    repo_id,
    tokenizer,
    save_method="merged_16bit",
    token=None,
    private=False,
)
```

将合并后的模型直接推送到 Hugging Face Hub。`repo_id` 为目标仓库标识符（如 `"username/model-name"`）。`private` 控制仓库可见性。推送前会自动执行权重合并。

### push_to_hub_gguf()

```python
model.push_to_hub_gguf(
    repo_id,
    tokenizer,
    quantization_method="q4_k_m",
    token=None,
    private=False,
)
```

将 GGUF 格式的量化模型推送至 Hub。参数含义与本地保存版本一致。支持一次指定多种量化方案，通过传入列表（如 `["q4_k_m", "q5_k_m", "q8_0"]`）实现批量导出与上传。

## B.5 环境变量

| 环境变量 | 说明 |
|----------|------|
| `HF_TOKEN` | Hugging Face Hub 访问令牌，等效于 API 中的 `token` 参数 |
| `UNSLOTH_COMPILE_DISABLE` | 设为 `"1"` 禁用 Triton 内核的即时编译，回退到 PyTorch 原生实现 |
| `UNSLOTH_IS_PRESENT` | 内部标记变量，用于指示 Unsloth 补丁已加载 |
| `CUDA_VISIBLE_DEVICES` | 控制可见的 GPU 设备编号，用于多卡环境下的设备选择 |
| `WANDB_PROJECT` | 设置 Weights & Biases 的项目名称，便于训练过程的实验追踪 |

## B.6 错误处理指南

Unsloth 在遇到不兼容的配置时通常会抛出带有详细提示信息的异常。常见问题包括：模型架构不在 Unsloth 支持列表中时抛出 `NotImplementedError`；4-bit 量化要求安装 bitsandbytes 库，缺失时抛出 `ImportError`；GGUF 导出要求系统中存在 llama.cpp 工具链，否则会在运行时给出安装指引。建议在生产环境中对所有保存和推送操作添加 try-except 包裹，并将异常信息写入日志以便排查。
