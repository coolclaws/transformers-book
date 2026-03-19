# 附录 C：名词解释

> "定义清晰是理解的起点。当我们对术语达成共识，技术交流才能真正高效。"
>
> 本附录收录了全书中出现的关键术语，提供简明的中文解释，帮助读者在阅读过程中随时查阅。术语按英文字母顺序排列。

## A

**Attention（注意力机制）**
Transformer 的核心组件，通过计算 Query、Key、Value 之间的相似度来决定每个 token 应该"关注"序列中哪些位置的信息。Self-Attention 是其最常见的形式。

**AutoClass（自动类）**
Transformers 框架提供的一组工厂类（如 `AutoModel`、`AutoTokenizer`、`AutoConfig`），能够根据模型名称或路径自动推断并实例化对应的具体类，是框架动态分发机制的核心体现。

**AWQ（Activation-aware Weight Quantization）**
一种基于激活值感知的权重量化方法，通过分析激活值的分布来确定量化参数，在低精度下能较好地保持模型性能。

## B

**BPE（Byte Pair Encoding，字节对编码）**
一种子词分词算法，通过反复合并语料中出现频率最高的相邻字符对来构建词表。GPT 系列模型采用的分词方式即基于 BPE。

**BitsAndBytesConfig**
Transformers 中用于配置 bitsandbytes 量化参数的类，支持 4-bit 和 8-bit 量化，常与 QLoRA 微调方案配合使用。

## C

**Causal LM（因果语言模型）**
一种只能从左到右（单向）生成文本的语言模型，每个 token 只能看到它之前的 token。GPT 系列和 LLaMA 都属于因果语言模型。

**Checkpoint（检查点）**
模型训练过程中保存的权重快照，包含模型参数、优化器状态等信息。也常泛指 Hugging Face Hub 上预训练好的模型文件。

**Config（配置）**
描述模型架构超参数的对象，如隐藏层维度、注意力头数量、层数等。每个模型类都有对应的 Config 类，配置信息通常序列化为 `config.json` 文件。

## D

**device_map**
`from_pretrained()` 方法中的参数，用于指定模型各层应加载到哪个设备（CPU / GPU）上。设为 `"auto"` 时，框架会自动根据可用显存进行分配。

**DeepSpeed**
由 Microsoft 开发的深度学习优化库，提供 ZeRO 优化器、流水线并行等功能，可与 Transformers 的 Trainer 深度集成。

## E

**Embedding（嵌入）**
将离散的 token ID 映射为连续的稠密向量的过程或层。在 Transformer 中，输入嵌入层将词表索引转换为模型可处理的向量表示。

## F

**Flash Attention**
由 Tri Dao 提出的一种高效 Attention 实现，通过 IO 感知的分块计算策略减少 GPU 高带宽内存（HBM）的访问次数，在保持数学等价性的同时显著提升计算速度并降低显存占用。

**FSDP（Fully Sharded Data Parallelism）**
PyTorch 原生支持的完全分片数据并行策略，将模型参数、梯度和优化器状态分片存储到多个 GPU 上，是训练大模型时常用的分布式方案。

**from_pretrained()**
Transformers 框架中最核心的方法之一，负责从本地路径或 Hugging Face Hub 下载并加载预训练模型权重、分词器或配置文件。其内部涉及文件解析、权重映射、设备分配等一系列操作。

## G

**GenerationConfig（生成配置）**
封装文本生成相关参数的类，包括最大生成长度、采样温度、top-k、top-p 等。可独立保存为 `generation_config.json` 文件。

**Gradient Checkpointing（梯度检查点）**
一种以时间换空间的显存优化技术，在前向传播时不保存所有中间激活值，而是在反向传播时重新计算，从而大幅降低训练时的显存消耗。

**GQA（Grouped Query Attention，分组查询注意力）**
一种介于 MHA 和 MQA 之间的注意力变体，将 Query 头分成若干组，每组共享一组 Key-Value 头。LLaMA 2 70B 等模型采用了这种设计以平衡性能与效率。

## H

**Hub（Hugging Face Hub）**
Hugging Face 提供的模型托管平台，用户可以上传、下载和共享模型、数据集和 Space 应用。`from_pretrained()` 默认从 Hub 获取资源。

## K

**KV Cache（键值缓存）**
在自回归生成过程中，缓存已计算过的 Key 和 Value 矩阵，避免每生成一个新 token 时重新计算整个序列的注意力，是推理加速的关键技术。

## L

**LoRA（Low-Rank Adaptation）**
一种参数高效微调方法，在冻结原始权重的基础上，向模型的线性层注入低秩分解矩阵进行训练，通常只需训练不到 1% 的参数即可达到接近全量微调的效果。

## M

**Masked LM（掩码语言模型）**
一种预训练目标，随机遮掩输入序列中的部分 token，让模型预测被遮掩的内容。BERT 采用的就是这种训练方式，它使模型能够学习双向上下文表示。

**MoE（Mixture of Experts，混合专家模型）**
一种模型架构设计，使用门控机制在每个输入上只激活部分专家子网络，从而在增加模型总参数量的同时保持可控的计算开销。Mixtral 是其典型代表。

## O

**ONNX（Open Neural Network Exchange）**
一种开放的神经网络模型交换格式，支持跨框架部署。Transformers 模型可以导出为 ONNX 格式，借助 ONNX Runtime 实现高效推理。

## P

**PEFT（Parameter-Efficient Fine-Tuning，参数高效微调）**
一类只更新少量参数来适配下游任务的微调方法的统称，也是 Hugging Face 提供的同名开源库。常见的 PEFT 方法包括 LoRA、Prefix Tuning 和 Adapter 等。

**Pipeline（管道）**
Transformers 框架提供的高层推理接口，将分词、模型前向传播和后处理封装为一个端到端的调用，用户只需一行代码即可完成常见 NLP 任务。

**PreTrainedModel**
所有 Transformers 模型的基类，提供了模型加载、保存、参数初始化、梯度检查点等通用功能。理解这个类是阅读任何模型源码的基础。

## Q

**Quantization（量化）**
将模型权重或激活值从高精度（如 FP32）转换为低精度（如 INT8、INT4）表示的技术，目的是减少显存占用和提升推理速度，同时尽量保持模型精度。

## R

**RMSNorm（Root Mean Square Normalization）**
一种比 LayerNorm 更高效的归一化方法，省去了均值中心化的步骤，只对均方根进行归一化。LLaMA 等现代大模型普遍采用 RMSNorm 替代传统 LayerNorm。

**RoPE（Rotary Position Embedding，旋转位置编码）**
一种相对位置编码方法，通过对 Query 和 Key 向量施加旋转变换来编码位置信息。它兼具绝对位置编码的实现简洁性和相对位置编码的理论优势，被 LLaMA、Qwen 等模型广泛采用。

## S

**Safetensors**
Hugging Face 推出的一种安全高效的模型权重存储格式，相比传统的 pickle 序列化方式，它不会执行任意代码，加载速度更快，且支持内存映射（mmap）方式读取。

**SDPA（Scaled Dot-Product Attention）**
PyTorch 2.0 引入的原生高效注意力实现（`torch.nn.functional.scaled_dot_product_attention`），会自动选择最优的底层内核（Flash Attention、Memory-Efficient Attention 或数学实现）。

**Seq2Seq（Sequence-to-Sequence，序列到序列）**
一种由编码器和解码器组成的模型架构，将输入序列映射为输出序列。T5 和 BART 是典型的 Seq2Seq 模型，适用于翻译、摘要等任务。

**SwiGLU**
一种结合了 Swish 激活函数和门控线性单元（GLU）的前馈网络变体，相比传统的 ReLU 前馈层能带来更好的训练效果，被 LLaMA 和 PaLM 等模型采用。

## T

**Tokenizer（分词器）**
将原始文本转换为模型可处理的 token ID 序列的组件。不同模型使用不同的分词算法（BPE、WordPiece、SentencePiece 等），选择与模型匹配的分词器至关重要。

**Trainer**
Transformers 框架提供的高层训练 API，封装了训练循环、评估、日志记录、分布式训练、混合精度等功能，大幅简化了模型训练的代码量。

## W

**WordPiece**
一种与 BPE 类似的子词分词算法，通过最大化语言模型似然来选择合并规则。BERT 使用的分词方式即为 WordPiece。

## Z

**ZeRO（Zero Redundancy Optimizer）**
DeepSpeed 提供的一种分布式优化策略，通过将优化器状态（Stage 1）、梯度（Stage 2）和模型参数（Stage 3）分片存储到多个 GPU 上，消除数据并行中的内存冗余。

## 小结

本附录涵盖了全书涉及的 35 个核心术语，从基础概念（Attention、Embedding）到工程实践（Quantization、KV Cache），从框架机制（AutoClass、Pipeline）到训练优化（ZeRO、FSDP）。这些术语构成了理解 Transformers 源码和大模型技术栈的基础词汇表。在阅读正文时如遇不熟悉的术语，可随时翻阅本附录获取快速解释。
