---
layout: home

hero:
  name: Transformers 源码解析
  text: 预训练模型加载、微调与推理的工程实现深度剖析
  tagline: 🤗 Hugging Face 模型定义框架源码全景解读
  image:
    src: /logo.png
    alt: Transformers
  actions:
    - theme: brand
      text: 开始阅读
      link: /chapters/01-overview
    - theme: alt
      text: GitHub
      link: https://github.com/huggingface/transformers

features:
  - icon:
      src: /icons/unified-interface.svg
    title: 模型统一接口
    details: 深入剖析 PreTrainedModel 基类设计，理解数百个模型如何共享统一的加载、保存与推理接口。
  - icon:
      src: /icons/pretrained-loading.svg
    title: 预训练加载
    details: 逐行解读 from_pretrained 的完整流程，揭示权重映射、分片加载与设备分配的工程细节。
  - icon:
      src: /icons/fine-tuning.svg
    title: 灵活微调
    details: 从 Trainer API 到 PEFT/LoRA 集成，全面理解 Transformers 微调生态的代码实现。
  - icon:
      src: /icons/ecosystem.svg
    title: 生态完备
    details: Pipeline、AutoClass、Hub 集成、量化与分布式训练——覆盖从开发到部署的完整工程链路。
---
