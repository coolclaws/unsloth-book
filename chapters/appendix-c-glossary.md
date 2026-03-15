# 附录C 术语表

本术语表收录了全书涉及的核心技术术语，按英文名称字母顺序排列。每个条目包含中文译名、英文原名及简明定义，供读者在阅读过程中随时查阅。

## A

**激活函数（Activation Function）**
将神经网络层的线性输出映射到非线性空间的函数。Transformer 中常用的激活函数包括 GeLU 和 SiLU/Swish。Unsloth 为 SiLU 等激活函数提供了融合内核实现。

**激活检查点（Activation Checkpointing）**
参见"梯度检查点"。

**适配器（Adapter）**
在参数高效微调中，插入到预训练模型中的小型可训练模块。LoRA 适配器由低秩矩阵对组成，仅占原始参数量的极小比例。

**注意力机制（Attention Mechanism）**
Transformer 的核心组件，通过计算查询（Query）与键（Key）之间的相似度来对值（Value）进行加权聚合。自注意力（Self-Attention）让序列中的每个位置能关注到所有其他位置。

## B

**反向传播（Backpropagation）**
通过链式法则从损失函数出发，逐层计算每个参数梯度的算法。Unsloth 为部分算子编写了手动反向传播内核，绕过 PyTorch Autograd 以节省中间激活值的显存开销。

**BitsAndBytes**
一个用于 GPU 上高效量化的 Python 库。Unsloth 依赖 bitsandbytes 实现 4-bit NF4 量化加载，是 QLoRA 训练流程的关键依赖。

**BFloat16（BF16，Brain Floating Point 16）**
由 Google Brain 提出的 16 位浮点格式。与 FP16 相比，BF16 拥有与 FP32 相同的指数位宽（8 位），动态范围更大，训练稳定性更好，但精度略低。Ampere 及更新架构的 NVIDIA GPU 原生支持 BF16 运算。

## C

**因果语言模型（Causal Language Model）**
仅基于左侧上下文预测下一个 token 的语言模型。GPT、Llama 等均属于因果语言模型。Unsloth 当前主要优化此类模型的微调流程。

**交叉熵损失（Cross Entropy Loss）**
衡量模型预测概率分布与真实标签之间差异的损失函数。Unsloth 提供了融合的交叉熵内核，将 softmax 计算与损失计算合并为单个内核调用，避免中间结果的显存分配。

**CUDA（Compute Unified Device Architecture）**
NVIDIA 开发的并行计算平台和编程模型。通过 CUDA，开发者可以利用 GPU 的大规模并行能力加速计算。Unsloth 的底层内核既有 Triton 实现也依赖 CUDA 运行时。

## D

**反量化（Dequantization）**
将量化后的低精度表示还原为浮点数的过程。在 QLoRA 训练中，前向传播时需要对 4-bit 权重进行反量化以参与浮点运算。Unsloth 优化了反量化的时机和粒度以减少性能开销。

**设备映射（Device Map）**
将模型的不同层分配到不同计算设备（GPU/CPU）的策略。Unsloth 默认使用 `"sequential"` 策略，按顺序填充各个 GPU 的显存。

## E

**嵌入层（Embedding Layer）**
将离散的 token ID 映射为连续的向量表示的网络层。在 LLM 中，嵌入层的参数量通常很大（词表大小 x 隐藏维度），Unsloth 支持选择性地对嵌入层应用 LoRA 或冻结嵌入层。

## F

**Flash Attention**
由 Dao et al. 提出的高效注意力计算算法。通过分块计算（tiling）和内核融合避免显式存储完整的注意力矩阵，将显存复杂度从 O(n^2) 降至 O(n)。Unsloth 在适当条件下会调用 Flash Attention 实现。

**微调（Fine-tuning）**
在预训练模型的基础上，使用特定领域或任务的数据继续训练，使模型适配下游需求。全参数微调更新所有权重，而参数高效微调（如 LoRA）仅更新少量新增参数。

**FP16（Float16，半精度浮点数）**
IEEE 754 标准的 16 位浮点格式，具有 5 位指数和 10 位尾数。相比 FP32 显存占用减半，但动态范围较小，训练中可能出现溢出问题，通常需要配合损失缩放（Loss Scaling）使用。

## G

**GGUF（GPT-Generated Unified Format）**
llama.cpp 项目定义的模型文件格式，是 GGML 格式的后继者。GGUF 文件将模型权重、tokenizer 信息和元数据整合在单个文件中，支持多种量化方案，便于在 CPU 和边缘设备上部署推理。Unsloth 提供了从 Hugging Face 格式到 GGUF 的一键导出功能。

**梯度累积（Gradient Accumulation）**
将多个小批次的梯度累加后再执行一次参数更新的技术。等效于使用更大的批次大小训练，但显存占用与单个小批次相同。在 GPU 显存有限时尤为实用。

**梯度检查点（Gradient Checkpointing）**
一种以计算换显存的技术。前向传播时仅保存部分层的激活值，反向传播时重新计算被丢弃的激活值。Unsloth 实现了优化版本的梯度检查点，相比 PyTorch 原生实现进一步减少了显存开销。

## H

**Hugging Face Hub**
Hugging Face 运营的模型和数据集托管平台。Unsloth 深度集成 Hub 生态，支持从 Hub 加载模型和直接推送微调结果。

## I

**推理（Inference）**
使用训练好的模型对新输入进行预测的过程。与训练不同，推理阶段不需要计算梯度，显存占用更低。Unsloth 微调后的模型可导出为多种格式用于高效推理。

## K

**KV Cache（键值缓存）**
在自回归生成过程中，缓存已计算的 Key 和 Value 向量以避免重复计算的技术。KV Cache 的显存占用随序列长度线性增长，是长文本推理的主要显存瓶颈之一。

**内核融合（Kernel Fusion）**
将多个独立的 GPU 计算内核合并为单个内核执行的优化手段。减少了内核启动开销和中间结果的显存读写，是 Unsloth 实现性能提升的核心技术之一。

## L

**LoRA（Low-Rank Adaptation）**
由 Hu et al. (2021) 提出的参数高效微调方法。核心思想是冻结预训练权重，仅训练注入的低秩矩阵对（A 和 B），使可训练参数量降低数十至数百倍。Unsloth 对 LoRA 的前向传播和反向传播均进行了深度优化。

**LoRA 秩（LoRA Rank）**
LoRA 中低秩分解的维度大小，通常用 `r` 表示。秩越大，LoRA 的表达能力越强，但可训练参数量和计算开销也相应增加。

**LoRA Alpha**
LoRA 的缩放超参数。实际的缩放系数为 `alpha / r`，用于控制 LoRA 更新对模型输出的影响强度。

**损失缩放（Loss Scaling）**
混合精度训练中的一种技术。将损失值乘以一个较大的缩放因子，使梯度在 FP16 精度下不至于下溢为零，参数更新前再除以该因子恢复原始量级。

## M

**混合精度训练（Mixed Precision Training）**
同时使用多种数值精度进行训练的技术。典型做法是前向和反向传播使用 FP16/BF16 以提升速度和节省显存，权重更新则在 FP32 下进行以保证数值精度。

**猴子补丁（Monkey Patching）**
在运行时动态替换模块或函数的编程技术。Unsloth 通过猴子补丁将 Transformers 库中的标准模块替换为优化版本，无需修改原始库的源代码。这是 Unsloth 架构设计的基石。

**MLP（多层感知机，Multi-Layer Perceptron）**
Transformer block 中注意力层之后的前馈网络。在 Llama 等模型中采用 SwiGLU 变体，包含 gate_proj、up_proj 和 down_proj 三个投影矩阵。

## N

**NF4（Normal Float 4-bit）**
bitsandbytes 库实现的 4-bit 量化数据类型。NF4 假设权重服从正态分布，据此设计了信息论上最优的 4-bit 量化区间。QLoRA 默认使用 NF4 量化。

## O

**优化器状态（Optimizer States）**
优化器在训练过程中维护的辅助变量。例如 AdamW 为每个参数维护一阶动量和二阶动量，其显存占用等于参数量的两倍。这是大模型训练中的重要显存开销来源。

## P

**参数高效微调（Parameter-Efficient Fine-Tuning, PEFT）**
一类仅训练少量参数即可适配下游任务的微调方法的统称。包括 LoRA、Prefix Tuning、Prompt Tuning 等。Hugging Face 的 PEFT 库提供了统一的接口，Unsloth 在此基础上进行了性能优化。

## Q

**量化（Quantization）**
将模型权重从高精度（如 FP32）映射到低精度（如 INT8、INT4）表示的技术。量化能大幅减少模型体积和显存占用，代价是一定程度的精度损失。

**QLoRA（Quantized LoRA）**
由 Dettmers et al. (2023) 提出的方法，将 4-bit 量化与 LoRA 结合。基础模型以 4-bit 精度加载，仅 LoRA 适配器以高精度训练。使得在消费级 GPU 上微调数十亿参数的模型成为可能。

## R

**RMS Norm（Root Mean Square Normalization）**
一种层归一化的变体，仅使用均方根进行归一化，省略了均值中心化步骤。Llama 等现代 LLM 广泛采用 RMS Norm。Unsloth 提供了融合的 RMS Norm 内核。

**RoPE（Rotary Position Embedding，旋转位置编码）**
由 Su et al. 提出的位置编码方法。通过对查询和键向量施加旋转变换来编码位置信息，具有良好的外推性质。Unsloth 实现了高效的 RoPE 计算内核。

**RSLoRA（Rank-Stabilized LoRA）**
LoRA 的一种改进。将缩放因子从 `alpha/r` 改为 `alpha/sqrt(r)`，在使用高秩时训练更加稳定。Unsloth 通过 `use_rslora` 参数支持此变体。

## S

**SFT（Supervised Fine-Tuning，监督微调）**
使用标注好的"指令-回答"数据对对模型进行微调的过程。这是将通用语言模型转变为能遵循指令的助手模型的关键步骤。Unsloth 与 TRL 库的 `SFTTrainer` 深度集成。

**共享内存（Shared Memory）**
GPU 上每个线程块（Thread Block）内线程共享的高速片上内存。访问速度远快于全局显存，但容量有限（通常 48-228 KB）。Unsloth 的 Triton 内核大量使用共享内存来缓存中间结果。

## T

**分词器（Tokenizer）**
将原始文本拆分为模型可处理的 token 序列的工具。常见的分词算法包括 BPE（Byte Pair Encoding）和 SentencePiece。Unsloth 在加载时会自动修复部分模型 tokenizer 的已知兼容性问题。

**Transformer**
由 Vaswani et al. (2017) 提出的神经网络架构，由自注意力层和前馈网络层交替堆叠而成。当前几乎所有大语言模型均基于 Transformer 架构的变体。

**Triton**
由 OpenAI 开发的 GPU 编程语言和编译器。Triton 允许用类 Python 的语法编写高效的 GPU 内核，大幅降低了 GPU 编程的门槛。Unsloth 的大部分自定义内核使用 Triton 编写。

## V

**vLLM**
一个高性能的 LLM 推理服务引擎，采用 PagedAttention 技术优化 KV Cache 管理。Unsloth 微调后导出的模型可直接用 vLLM 加载部署。

## W

**权重合并（Weight Merging）**
将 LoRA 适配器的权重与基础模型权重合并为一组完整权重的操作。合并后的模型可以像普通模型一样加载，无需额外的 LoRA 推理开销。计算公式为 `W_merged = W_base + B @ A * (alpha / r)`。
