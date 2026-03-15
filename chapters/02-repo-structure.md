# 第2章 仓库结构导览

## 2.1 顶层目录概览

打开 Unsloth 的 GitHub 仓库，首先映入眼帘的是一个结构清晰的 Python 项目。与许多研究型项目不同，Unsloth 的代码组织体现了工程化的思维。让我们从顶层目录开始：

```
unsloth/
├── unsloth/              # 核心库代码
│   ├── __init__.py       # 入口点，暴露公开 API
│   ├── models/           # 各模型架构的补丁实现
│   ├── kernels/          # 自定义 Triton 内核
│   ├── tokenizer_utils.py  # 分词器工具
│   └── save.py           # 模型导出逻辑
├── unsloth_zoo/          # 扩展功能包
│   ├── training_utils.py   # 训练辅助工具
│   ├── dataset_utils.py    # 数据集处理
│   └── patching_utils.py   # 补丁工具函数
├── setup.py              # 包安装配置
├── pyproject.toml        # 现代 Python 项目配置
└── README.md
```

值得注意的是，项目被拆分为两个包：`unsloth` 和 `unsloth_zoo`。前者是核心运行时，包含所有性能关键的代码；后者是辅助工具集，提供训练、数据处理和兼容性相关的功能。这种拆分使得核心库保持精简，同时又不失灵活性。

## 2.2 入口文件 `__init__.py`

`unsloth/__init__.py` 是整个框架的门面。它的职责远不止简单地导出符号——它还负责环境检测、版本兼容性校验和动态模块加载：

```python
# unsloth/__init__.py 的核心结构（简化）
import torch
import transformers

# 环境检测
assert torch.cuda.is_available(), "Unsloth 需要 CUDA 支持"
major, minor = torch.cuda.get_device_capability()
assert major >= 7, "需要 Ampere (SM 70) 及以上架构"

# 版本兼容性检查
from packaging import version
assert version.parse(transformers.__version__) >= version.parse("4.36.0")

# 暴露核心 API
from unsloth.models.loader import FastLanguageModel
```

`FastLanguageModel` 类是用户与 Unsloth 交互的主要接口。它提供了 `from_pretrained` 和 `get_peft_model` 两个静态方法，分别对应模型加载和 LoRA 配置。这个类本身并不包含业务逻辑，而是作为一个路由器——根据检测到的模型架构，将调用分发到对应的补丁模块。

## 2.3 `models/` 目录：架构适配层

`models/` 目录是 Unsloth 代码量最大的部分，每种支持的模型架构在此都有对应的实现文件：

```
unsloth/models/
├── __init__.py
├── loader.py          # FastLanguageModel 路由逻辑
├── mapper.py          # 模型名称到架构的映射表
├── llama.py           # Llama 系列补丁
├── mistral.py         # Mistral 系列补丁
├── gemma.py           # Gemma 系列补丁
├── gemma2.py          # Gemma 2 补丁
├── qwen2.py           # Qwen 2 系列补丁
├── phi3.py            # Phi-3 补丁
└── _utils.py          # 共享工具函数
```

以 `llama.py` 为例，它的核心结构如下：

```python
# unsloth/models/llama.py（高度简化）
from unsloth.kernels import fast_rms_layernorm, fast_rope_embedding, fast_cross_entropy_loss

class PatchedLlamaAttention:
    """替换原始 LlamaAttention 的前向传播"""
    @staticmethod
    def forward(self, hidden_states, attention_mask=None, **kwargs):
        # 使用优化后的 RoPE
        q, k = fast_rope_embedding(q, k, cos, sin)
        # 融合 LoRA 计算
        # ... 优化的注意力计算 ...
        return attn_output

def patch_llama_model(model):
    """对 Llama 模型施加猴子补丁"""
    for layer in model.model.layers:
        # 替换注意力模块的 forward 方法
        layer.self_attn.forward = PatchedLlamaAttention.forward.__get__(
            layer.self_attn
        )
        # 替换 LayerNorm
        layer.input_layernorm.forward = fast_rms_layernorm
    return model
```

`loader.py` 中的 `FastLanguageModel.from_pretrained` 方法通过 `mapper.py` 中维护的映射表识别模型架构，然后调用对应的 `patch_*_model` 函数。这种基于映射表的路由策略使得添加新模型支持变得相对简单——只需编写新的补丁文件并在映射表中注册即可。

## 2.4 `kernels/` 目录：性能核心

如果说 `models/` 是 Unsloth 的骨骼，那么 `kernels/` 就是它的肌肉：

```
unsloth/kernels/
├── __init__.py
├── cross_entropy_loss.py    # 分块交叉熵损失
├── rms_layernorm.py         # 融合 RMS 归一化
├── rope_embedding.py        # 优化的旋转位置编码
├── swiglu.py                # SwiGLU 激活函数优化
├── fast_lora.py             # LoRA 融合内核
└── utils.py                 # 内核工具函数
```

每个文件都包含用 Triton 语言编写的 GPU 内核。以 `rms_layernorm.py` 为例，它实现了一个融合了 RMS 归一化、残差连接和 LoRA 缩放的单一内核，避免了标准实现中多次遍历张量带来的显存带宽浪费。我们将在后续章节中逐一深入分析这些内核的实现细节。

## 2.5 `save.py`：模型导出

`save.py` 处理微调完成后的模型导出，支持多种格式：

```python
# 导出为 HuggingFace 格式
model.save_pretrained("my_model")

# 导出为 GGUF 格式（供 llama.cpp 使用）
model.save_pretrained_gguf("my_model", tokenizer, quantization_method="q4_k_m")

# 合并 LoRA 权重后导出
model.save_pretrained_merged("my_model", tokenizer)
```

GGUF 导出是 Unsloth 的一大亮点功能。它内置了从 PyTorch 权重到 GGUF 格式的完整转换流程，用户无需手动运行 `llama.cpp` 的转换脚本。这个功能的实现涉及量化参数的重新映射、分词器词表的格式转换以及模型元数据的序列化，代码量相当可观。

## 2.6 `unsloth_zoo/` 包

`unsloth_zoo` 作为独立包存在，承载了非性能关键但功能重要的模块：

- **`training_utils.py`**：封装了与 TRL（Transformer Reinforcement Learning）库的集成逻辑，包括自定义的训练回调（Callback）、梯度裁剪策略和学习率调度器。
- **`dataset_utils.py`**：提供了聊天模板（Chat Template）处理、数据集格式化和批处理优化。
- **`patching_utils.py`**：包含动态补丁的底层工具函数，如方法替换、属性注入和模块重载。

这种双包设计使得 `unsloth` 核心包可以保持对第三方库的最少依赖。`unsloth_zoo` 中的代码可以安全地导入 `trl`、`datasets` 等库，而核心包仅依赖 `torch`、`transformers` 和 `triton`。

## 2.7 依赖关系与 `setup.py`

Unsloth 的依赖策略体现了实用主义精神。`setup.py` 中的核心依赖非常精简：

```python
install_requires=[
    "torch>=2.0",
    "transformers>=4.36.0",
    "triton>=2.1.0",
    "peft>=0.7.0",
    "bitsandbytes>=0.41.0",
    "trl>=0.7.0",
    "accelerate>=0.25.0",
    "xformers",
]
```

其中 `triton` 是自定义内核的编译和执行基础，`bitsandbytes` 提供 4-bit 量化支持，`xformers` 在某些路径上提供备选的注意力实现。值得注意的是，所有依赖都是 Python 生态中的成熟库，不存在私有的 C++/CUDA 编译步骤——这极大降低了安装门槛。

理解了仓库结构之后，我们就拥有了一张完整的代码地图。接下来，让我们深入探讨这些设计决策背后的哲学思想。
