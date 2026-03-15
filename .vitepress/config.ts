import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'Unsloth 源码解析',
  description: '极速 LLM 微调框架——自定义 CUDA Kernel 与显存优化深度剖析',
  lang: 'zh-CN',
  base: '/',

  head: [
    ['link', { rel: 'icon', href: '/logo.png' }],
  ],

  themeConfig: {
    logo: { src: '/logo.png', alt: 'Unsloth' },

    nav: [
      { text: '首页', link: '/' },
      { text: '开始阅读', link: '/chapters/01-overview' },
    ],

    sidebar: [
      {
        text: '第一部分：基础架构',
        items: [
          { text: '第1章 Unsloth 全景概览', link: '/chapters/01-overview' },
          { text: '第2章 仓库结构导览', link: '/chapters/02-repo-structure' },
          { text: '第3章 核心设计哲学', link: '/chapters/03-core-philosophy' },
        ],
      },
      {
        text: '第二部分：CUDA Kernel 与算子优化',
        items: [
          { text: '第4章 自定义 CUDA Kernel', link: '/chapters/04-custom-kernels' },
          { text: '第5章 RoPE 实现', link: '/chapters/05-rope-implementation' },
          { text: '第6章 注意力机制优化', link: '/chapters/06-attention-optimization' },
        ],
      },
      {
        text: '第三部分：LoRA 与量化',
        items: [
          { text: '第7章 Unsloth LoRA', link: '/chapters/07-lora-unsloth' },
          { text: '第8章 QLoRA 4-bit 微调', link: '/chapters/08-qlora-4bit' },
          { text: '第9章 模型 Patching 机制', link: '/chapters/09-model-patching' },
        ],
      },
      {
        text: '第四部分：训练与显存管理',
        items: [
          { text: '第10章 训练循环', link: '/chapters/10-training-loop' },
          { text: '第11章 梯度检查点', link: '/chapters/11-gradient-checkpointing' },
          { text: '第12章 显存管理', link: '/chapters/12-memory-management' },
        ],
      },
      {
        text: '第五部分：导出与部署',
        items: [
          { text: '第13章 量化技术', link: '/chapters/13-quantization' },
          { text: '第14章 GGUF 导出', link: '/chapters/14-gguf-export' },
          { text: '第15章 支持的模型', link: '/chapters/15-supported-models' },
          { text: '第16章 vLLM 集成', link: '/chapters/16-vllm-integration' },
        ],
      },
      {
        text: '第六部分：进阶',
        items: [
          { text: '第17章 基准测试分析', link: '/chapters/17-benchmark-analysis' },
          { text: '第18章 扩展指南', link: '/chapters/18-extension-guide' },
        ],
      },
      {
        text: '附录',
        items: [
          { text: '附录A 阅读路径推荐', link: '/chapters/appendix-a-reading-path' },
          { text: '附录B API 参考', link: '/chapters/appendix-b-api-reference' },
          { text: '附录C 术语表', link: '/chapters/appendix-c-glossary' },
        ],
      },
    ],

    socialLinks: [
      { icon: 'github', link: 'https://github.com/unslothai/unsloth' },
    ],

    outline: {
      level: [2, 3],
      label: '本章目录',
    },

    footer: {
      message: '基于 Unsloth 开源项目的源码解析',
      copyright: '© 2026 Unsloth 源码解析',
    },

    search: {
      provider: 'local',
    },
  },
})
