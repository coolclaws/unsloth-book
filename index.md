---
layout: home
hero:
  name: Unsloth 源码解析
  text: 极速 LLM 微调框架
  tagline: 自定义 CUDA Kernel 与显存优化深度剖析
  image:
    src: /logo.png
    alt: Unsloth
  actions:
    - theme: brand
      text: 开始阅读
      link: /chapters/01-overview
    - theme: alt
      text: GitHub
      link: https://github.com/unslothai/unsloth

features:
  - title: 🔥 CUDA Kernel 深度剖析
    details: 逐行解读 Unsloth 自定义 Triton kernel，揭示 2-5 倍训练加速的核心秘密
  - title: 🧠 显存优化全景
    details: 从梯度检查点到 4-bit 量化，系统讲解如何在消费级 GPU 上微调大模型
  - title: 🔧 LoRA/QLoRA 源码解析
    details: 深入 Unsloth 对 LoRA 的定制化实现，理解高效参数微调的工程细节
  - title: 📦 模型导出与部署
    details: 覆盖 GGUF 导出、vLLM 集成等生产部署全链路
---
