import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'Transformers 源码解析',
  description: '🤗 Hugging Face 模型定义框架——预训练模型加载、微调与推理的工程实现深度剖析',
  lang: 'zh-CN',
  lastUpdated: true,

  head: [
    ['link', { rel: 'icon', href: '/logo.png' }],
  ],

  themeConfig: {
    logo: '/logo.png',
    siteTitle: 'Transformers 源码解析',

    nav: [
      { text: '首页', link: '/' },
      { text: '开始阅读', link: '/chapters/01-overview' },
      { text: 'GitHub', link: 'https://github.com/huggingface/transformers' },
    ],

    sidebar: [
      {
        text: '第一部分：基础架构',
        items: [
          { text: '第 1 章 项目概览', link: '/chapters/01-overview' },
          { text: '第 2 章 Repo 结构与代码组织', link: '/chapters/02-repo-structure' },
          { text: '第 3 章 PreTrainedModel 基类', link: '/chapters/03-pretrained-model' },
          { text: '第 4 章 配置系统', link: '/chapters/04-config' },
          { text: '第 5 章 Tokenizer 架构', link: '/chapters/05-tokenizer' },
          { text: '第 6 章 模型权重加载与保存', link: '/chapters/06-from-pretrained' },
        ],
      },
      {
        text: '第二部分：模型实现',
        items: [
          { text: '第 7 章 BERT 实现剖析', link: '/chapters/07-bert' },
          { text: '第 8 章 GPT-2 实现剖析', link: '/chapters/08-gpt2' },
          { text: '第 9 章 LLaMA/Mistral 实现', link: '/chapters/09-llama-mistral' },
          { text: '第 10 章 视觉模型', link: '/chapters/10-vision' },
          { text: '第 11 章 多模态模型架构', link: '/chapters/11-multimodal' },
        ],
      },
      {
        text: '第三部分：抽象与生成',
        items: [
          { text: '第 12 章 Pipeline 抽象层', link: '/chapters/12-pipeline' },
          { text: '第 13 章 AutoClass 机制', link: '/chapters/13-autoclass' },
          { text: '第 14 章 注意力机制实现', link: '/chapters/14-attention' },
          { text: '第 15 章 量化支持', link: '/chapters/15-quantization' },
          { text: '第 16 章 生成策略', link: '/chapters/16-generation' },
          { text: '第 17 章 采样方法', link: '/chapters/17-sampling' },
        ],
      },
      {
        text: '第四部分：训练与工程',
        items: [
          { text: '第 18 章 Trainer API', link: '/chapters/18-trainer' },
          { text: '第 19 章 PEFT 与 LoRA', link: '/chapters/19-peft-lora' },
          { text: '第 20 章 分布式训练', link: '/chapters/20-distributed' },
          { text: '第 21 章 设备管理', link: '/chapters/21-device-map' },
          { text: '第 22 章 模型导出', link: '/chapters/22-export' },
          { text: '第 23 章 Hub 集成', link: '/chapters/23-hub' },
          { text: '第 24 章 性能优化技巧', link: '/chapters/24-performance' },
        ],
      },
      {
        text: '附录',
        items: [
          { text: '附录 A 推荐阅读路径', link: '/chapters/appendix-a' },
          { text: '附录 B 常用 API 速查', link: '/chapters/appendix-b' },
          { text: '附录 C 名词解释', link: '/chapters/appendix-c' },
        ],
      },
    ],

    outline: {
      level: [2, 3],
      label: '本页目录',
    },

    footer: {
      message: '基于 Hugging Face Transformers 开源项目',
      copyright: '© 2024-2026 Transformers 源码解析',
    },

    search: {
      provider: 'local',
      options: {
        translations: {
          button: { buttonText: '搜索', buttonAriaLabel: '搜索' },
          modal: {
            noResultsText: '未找到结果',
            resetButtonTitle: '清除查询',
            footer: { selectText: '选择', navigateText: '导航', closeText: '关闭' },
          },
        },
      },
    },

    docFooter: {
      prev: '上一章',
      next: '下一章',
    },

    editLink: {
      pattern: 'https://github.com/coolclaws/transformers-book/edit/main/:path',
      text: '在 GitHub 上编辑此页',
    },
  },
})
