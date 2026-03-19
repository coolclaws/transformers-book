# 附录 B：常用 API 速查

> "优秀的工具书不需要从头读到尾，只需在你需要时翻到正确的那一页。"
>
> 本附录系统整理了 Transformers 框架中最常用的核心 API，按照功能类别组织，配合简洁的代码示例和参数说明，方便你在日常开发中快速查阅。无论你是初次接触还是经验丰富的使用者，这份速查表都能帮你在关键时刻找到正确的接口调用方式。

## 模型加载与保存

模型的加载与保存是使用 Transformers 框架最基本也是最高频的操作。框架提供了多种 Auto 类来覆盖不同的任务场景，同时 `from_pretrained` 方法支持丰富的参数配置。

| API | 说明 | 所属模块 |
|-----|------|----------|
| `AutoModel.from_pretrained()` | 根据模型名称自动推断架构并加载权重 | `transformers` |
| `AutoModelForCausalLM.from_pretrained()` | 加载因果语言模型（如 GPT、LLaMA） | `transformers` |
| `AutoModelForSeq2SeqLM.from_pretrained()` | 加载序列到序列模型（如 T5、BART） | `transformers` |
| `AutoModelForSequenceClassification.from_pretrained()` | 加载文本分类模型 | `transformers` |
| `AutoModelForTokenClassification.from_pretrained()` | 加载序列标注模型（如命名实体识别） | `transformers` |
| `model.save_pretrained()` | 将模型权重和配置保存到本地目录 | `PreTrainedModel` |
| `model.push_to_hub()` | 将模型直接上传到 Hugging Face Hub | `PreTrainedModel` |

**常用参数详解：**

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    torch_dtype=torch.float16,        # 指定权重加载精度，减少显存占用
    device_map="auto",                 # 自动将模型层分配到可用的 GPU 和 CPU
    trust_remote_code=True,            # 允许执行模型仓库中的自定义代码
    attn_implementation="flash_attention_2",  # 使用 Flash Attention 2 加速
    low_cpu_mem_usage=True,            # 降低加载过程中的 CPU 内存峰值
)
```

保存模型时，可以选择保存格式。推荐使用更安全高效的 Safetensors 格式：

```python
model.save_pretrained("./my_model", safe_serialization=True)
```

## Tokenizer 分词器

分词器负责将原始文本转换为模型可处理的数值输入，是模型推理和训练的第一步。选择与模型匹配的分词器至关重要，因为不同模型使用不同的词表和分词算法。

| API | 说明 |
|-----|------|
| `AutoTokenizer.from_pretrained()` | 自动加载与模型匹配的分词器 |
| `tokenizer(text)` | 调用 `__call__` 方法，返回包含 `input_ids` 和 `attention_mask` 的字典 |
| `tokenizer.encode()` | 将文本编码为 token ID 列表（返回纯列表） |
| `tokenizer.decode()` | 将 token ID 列表解码还原为可读文本 |
| `tokenizer.batch_encode_plus()` | 批量编码多条文本，支持自动填充和截断 |
| `tokenizer.convert_tokens_to_ids()` | 将 token 字符串转换为对应的数值 ID |
| `tokenizer.convert_ids_to_tokens()` | 将数值 ID 转换回 token 字符串，便于调试 |
| `tokenizer.get_vocab()` | 获取完整的词表字典 |
| `tokenizer.save_pretrained()` | 保存分词器的全部文件到本地目录 |

**典型用法：**

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese")

# 单条文本编码
inputs = tokenizer("Transformers 源码解析", return_tensors="pt")
# 返回: {"input_ids": tensor(...), "attention_mask": tensor(...)}

# 批量编码并自动对齐序列长度
batch = tokenizer(
    ["第一句话", "第二句话比较长一些"],
    padding=True,          # 短序列自动填充到批次中最长序列的长度
    truncation=True,       # 超过 max_length 的序列自动截断
    max_length=128,        # 最大序列长度限制
    return_tensors="pt",   # 返回 PyTorch 张量格式
)

# 解码查看分词结果，方便调试
tokens = tokenizer.tokenize("Transformers 源码解析")
print(tokens)  # 查看具体的分词情况
```

## 文本生成

文本生成是大语言模型最核心的能力。Transformers 提供了功能强大的 `generate` 方法，支持从简单的贪心搜索到复杂的采样策略等多种解码方式，还支持流式输出以提升用户体验。

| API | 说明 |
|-----|------|
| `model.generate()` | 核心文本生成方法，支持贪心、束搜索、采样等多种解码策略 |
| `GenerationConfig` | 封装所有生成相关参数的配置类 |
| `TextStreamer` | 同步流式输出，将生成的文本实时打印到终端 |
| `TextIteratorStreamer` | 异步迭代器式流式输出，适合集成到 Web 服务中 |
| `StoppingCriteria` | 自定义生成停止条件的基类 |
| `LogitsProcessor` | 自定义对输出概率分布进行后处理的基类 |

**生成配置与流式输出示例：**

```python
from transformers import GenerationConfig, TextStreamer

# 配置生成参数
generation_config = GenerationConfig(
    max_new_tokens=256,       # 最多生成 256 个新 token
    do_sample=True,           # 启用采样模式（关闭则为贪心搜索）
    temperature=0.7,          # 控制采样随机性，越低越确定
    top_p=0.9,                # 核采样，仅从累积概率前 90% 的 token 中采样
    top_k=50,                 # 仅从概率最高的 50 个 token 中采样
    repetition_penalty=1.1,   # 重复惩罚系数，抑制重复生成
)

# 使用流式输出，边生成边显示
streamer = TextStreamer(tokenizer, skip_special_tokens=True)
output = model.generate(
    **inputs,
    generation_config=generation_config,
    streamer=streamer,
)
```

## Trainer 训练体系

`Trainer` 是 Transformers 框架提供的高层训练封装，内部处理了训练循环、梯度累积、混合精度、分布式训练、日志记录和检查点保存等复杂逻辑。对于大多数微调场景，使用 Trainer 可以大幅减少样板代码。

| API | 说明 |
|-----|------|
| `TrainingArguments` | 训练超参数的完整配置类，涵盖学习率、批次大小、保存策略等 |
| `Trainer` | 封装完整训练和评估循环的高层 API |
| `Trainer.train()` | 启动模型训练 |
| `Trainer.evaluate()` | 在验证集上运行评估并返回指标 |
| `Trainer.predict()` | 在测试集上运行推理并返回预测结果 |
| `Trainer.save_model()` | 将当前模型保存为检查点 |
| `EarlyStoppingCallback` | 当验证指标不再改善时自动停止训练的回调 |
| `TrainerCallback` | 自定义回调的基类，可在训练各阶段插入自定义逻辑 |

**训练配置示例：**

```python
from transformers import TrainingArguments, Trainer

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="steps",           # 按步数触发评估
    eval_steps=500,
    save_strategy="steps",           # 按步数保存检查点
    save_steps=500,
    logging_steps=100,
    bf16=True,                       # 使用 BF16 混合精度训练
    gradient_accumulation_steps=4,   # 梯度累积步数，等效增大批次
    dataloader_num_workers=4,        # 数据加载的并行工作进程数
    report_to="tensorboard",         # 将日志发送到 TensorBoard
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    compute_metrics=compute_metrics,  # 传入自定义的评估指标计算函数
)

trainer.train()
```

## Pipeline 推理管道

Pipeline 是 Transformers 提供的最简洁的推理接口，它将分词、模型前向传播和结果后处理封装为一个端到端的调用流程。对于快速原型验证和简单的推理场景非常方便。

| API | 说明 |
|-----|------|
| `pipeline()` | 创建推理管道的工厂函数，根据任务名称自动选择合适的管道类 |
| `TextClassificationPipeline` | 文本分类推理管道 |
| `TextGenerationPipeline` | 文本生成推理管道 |
| `QuestionAnsweringPipeline` | 抽取式问答推理管道 |
| `TranslationPipeline` | 机器翻译推理管道 |
| `FillMaskPipeline` | 掩码语言模型填充推理管道 |
| `ZeroShotClassificationPipeline` | 零样本文本分类推理管道 |

**快速使用示例：**

```python
from transformers import pipeline

# 一行代码完成文本分类推理
classifier = pipeline("text-classification", model="bert-base-chinese")
result = classifier("这部电影非常好看")

# 加载大模型进行文本生成，指定设备和精度
generator = pipeline(
    "text-generation",
    model="Qwen/Qwen2-7B-Instruct",
    torch_dtype=torch.float16,
    device_map="auto",
)
output = generator("请介绍一下 Transformers 框架", max_new_tokens=200)
```

## Config 配置系统

配置对象描述了模型架构的全部超参数，包括隐藏层维度、注意力头数量、层数、词表大小等。理解配置系统有助于你在不加载权重的情况下快速了解一个模型的结构信息。

| API | 说明 |
|-----|------|
| `AutoConfig.from_pretrained()` | 根据模型名称自动加载对应的配置类 |
| `PretrainedConfig` | 所有模型配置类的基类 |
| `config.to_dict()` | 将配置对象序列化为 Python 字典 |
| `config.to_json_string()` | 将配置序列化为格式化的 JSON 字符串 |
| `config.save_pretrained()` | 将配置保存为 `config.json` 文件 |

```python
from transformers import AutoConfig

config = AutoConfig.from_pretrained("bert-base-uncased")
print(config.hidden_size)          # 768，隐藏层维度
print(config.num_attention_heads)  # 12，注意力头数量
print(config.num_hidden_layers)    # 12，Transformer 层数
```

## 量化配置

量化技术通过降低权重精度来减少模型的显存占用，使大模型可以在消费级显卡上运行。Transformers 支持多种主流的量化方案，每种方案都有对应的配置类。

| API | 说明 |
|-----|------|
| `BitsAndBytesConfig` | 配置 bitsandbytes 量化参数，支持 4-bit 和 8-bit 量化 |
| `GPTQConfig` | 配置 GPTQ 后训练量化参数 |
| `AwqConfig` | 配置 AWQ 激活值感知量化参数 |

```python
from transformers import BitsAndBytesConfig

# 常用的 4-bit 量化配置，适合搭配 QLoRA 微调使用
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                    # 启用 4-bit 量化
    bnb_4bit_quant_type="nf4",            # 使用 NF4 量化类型
    bnb_4bit_compute_dtype=torch.float16, # 计算时使用的精度
    bnb_4bit_use_double_quant=True,       # 启用双重量化进一步节省显存
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=bnb_config,
    device_map="auto",
)
```

## 其他实用工具

以下是一些在日常开发中经常用到的辅助工具函数和方法，虽然它们不属于某个特定的功能类别，但在实践中使用频率很高。

| API | 说明 |
|-----|------|
| `set_seed()` | 设置全局随机种子，确保实验结果可复现 |
| `logging.set_verbosity_info()` | 将日志级别设为详细信息，便于调试 |
| `logging.set_verbosity_warning()` | 将日志级别设为仅显示警告，减少输出噪音 |
| `model.num_parameters()` | 返回模型的总参数量，可选是否只统计可训练参数 |
| `model.gradient_checkpointing_enable()` | 启用梯度检查点以降低训练时的显存占用 |
| `model.enable_input_require_grads()` | 启用输入梯度，使用 LoRA 等适配器时通常需要调用 |

## 本章小结

本附录按照模型加载、Tokenizer 分词器、文本生成、Trainer 训练、Pipeline 推理管道、Config 配置系统和量化配置等七个核心类别，系统汇总了 Transformers 框架中最高频使用的 API 接口。每个类别都包含 API 列表、参数说明和可运行的代码示例。建议将本附录作为日常开发的速查手册，遇到接口使用问题时快速定位对应的类别和用法。如需了解每个参数的完整文档和更多高级用法，请参考 Hugging Face 官方的 API Reference 文档。
