# 第 12 章 Pipeline 抽象层

> "好的抽象让复杂的事情变得简单，而不是让简单的事情变得复杂。" —— Alan Kay

Pipeline 是 Hugging Face Transformers 提供给用户的最高层推理接口。只需一行代码 `pipeline("sentiment-analysis")("I love this!")`，就能完成模型加载、文本分词、模型推理、结果后处理的全部流程。对于大多数用户而言，Pipeline 是他们与 Transformers 交互的第一个也是最常用的入口。然而，这种看似简单的接口背后，隐藏着一套精心设计的抽象层。本章将深入剖析 Pipeline 的内部架构，揭示它是如何在保持接口简洁的同时支撑起丰富的功能特性的。

## 12.1 pipeline() 工厂函数

整个 Pipeline 体系的入口是定义在 `pipelines/__init__.py` 中的 `pipeline()` 工厂函数：

```python
# src/transformers/pipelines/__init__.py
def pipeline(
    task: str = None,
    model = None,
    config = None,
    tokenizer = None,
    feature_extractor = None,
    ...
) -> Pipeline:
```

这个函数采用了经典的工厂模式。它接受一个 `task` 字符串参数，例如 `"text-classification"` 或 `"text-generation"`，然后根据任务类型自动选择合适的 Pipeline 子类、模型和分词器进行组装。

**为什么这么设计？** 从用户体验的角度看，大多数使用者只关心"我要完成什么任务"，并不想深入了解底层应该使用哪个模型类、哪种分词器。`pipeline()` 函数内部维护了一个名为 `SUPPORTED_TASKS` 的字典，它将任务名称映射到一个包含 Pipeline 子类、模型类和默认模型名称的三元组。这种设计实现了任务描述与具体实现的彻底解耦，用户只需要说明意图，框架负责所有的技术决策。

在这个工厂函数内部，还有大量的参数推断逻辑。比如，如果用户只传入了一个模型名称而没有指定 `task`，函数会尝试从模型的配置信息或者 Hub 上的模型卡片中推断出该模型适合的任务类型。这种智能推断大大降低了使用门槛。

## 12.2 Pipeline 基类与 __call__ 方法

所有具体 Pipeline 的公共行为定义在 `Pipeline` 基类中：

```python
# src/transformers/pipelines/base.py
class Pipeline(_ScikitCompat):
    def __call__(self, inputs, **kwargs):
        preprocess_params, forward_params, postprocess_params = self._sanitize_parameters(**kwargs)
        # ... 根据是否 batching 选择执行路径
```

基类定义了 `__call__` 方法作为统一的调用入口，这意味着 Pipeline 实例可以像函数一样被直接调用。在 `__call__` 内部，首先通过 `_sanitize_parameters` 方法将用户传入的关键字参数分配到前处理、前向传播和后处理三个阶段中。这个分配过程由各个子类根据自身需求实现。

值得注意的是，`Pipeline` 继承了 `_ScikitCompat` 类，这是为了提供与 scikit-learn 的 `Transformer` 接口的兼容性。这样用户可以将 Hugging Face 的 Pipeline 嵌入到 scikit-learn 的工作流中，体现了框架对生态兼容性的重视。

## 12.3 三阶段模式：preprocess → _forward → postprocess

Pipeline 设计中最核心的架构决策，是将推理流程拆分为三个明确的阶段：

```python
# src/transformers/pipelines/base.py
class Pipeline:
    def preprocess(self, input_, **preprocess_params) -> Dict:
        raise NotImplementedError

    def _forward(self, input_tensors, **forward_params) -> Dict:
        raise NotImplementedError

    def postprocess(self, model_outputs, **postprocess_params) -> Any:
        raise NotImplementedError
```

**为什么要拆分成三个阶段？** 这个设计决策背后有三层考量。首先，从硬件利用的角度看，`preprocess` 负责文本分词等操作，运行在 CPU 上；`_forward` 执行神经网络前向传播，运行在 GPU 上；`postprocess` 负责解码和格式化输出，又回到 CPU。将这三个阶段分离后，可以独立控制每个阶段的设备放置策略，避免不必要的数据搬运。其次，从批处理的角度看，分离后天然支持 batching 模式——多个输入各自经过 `preprocess`，合并为一个 batch 后统一执行 `_forward`，最后再各自进行 `postprocess`。第三，从代码组织的角度看，这种模板方法模式让每个子类只需要关注三个阶段的具体逻辑实现，完全不需要关心调度、设备管理和批处理等横切关注点。

以文本分类为例，`TextClassificationPipeline` 的实现非常简洁：

```python
# src/transformers/pipelines/text_classification.py
class TextClassificationPipeline(Pipeline):
    def preprocess(self, inputs, **kwargs):
        return self.tokenizer(inputs, return_tensors=self.framework, ...)

    def _forward(self, model_inputs):
        return self.model(**model_inputs)

    def postprocess(self, model_outputs):
        # softmax + label mapping
```

`preprocess` 将原始文本转换为模型输入张量，`_forward` 执行模型推理，`postprocess` 将模型输出的 logits 转换为人类可读的标签和置信度分数。这种清晰的职责划分使得编写新的 Pipeline 子类变得非常简单直观。

## 12.4 Batching 与 ChunkPipeline

当用户传入一个包含多条文本的列表时，Pipeline 会自动启用批处理模式以提升吞吐量。在 `__call__` 方法内部，框架会创建一个 `PipelineIterator` 来管理批处理流程：

```python
# src/transformers/pipelines/pt_utils.py
class PipelineIterator(Dataset):
    def __iter__(self):
        for item in self.loader:
            yield item
```

`PipelineIterator` 与 PyTorch 的 `DataLoader` 配合，实现了高效的批量数据加载和处理。用户可以通过 `batch_size` 参数控制每个批次的大小，框架会自动处理数据的分组和合并。

除了标准的 `Pipeline`，框架还提供了 `ChunkPipeline` 这个变种。它的特殊之处在于允许 `preprocess` 阶段为单个输入产出多个数据块。这在处理长文本时特别有用——例如问答任务中，长文档需要通过滑动窗口切分成多个片段，每个片段独立送入模型推理，最后在 `postprocess` 阶段合并结果。这种设计避免了长文本超出模型最大输入长度的限制。

## 12.5 设备放置策略

Pipeline 通过 `device` 参数控制模型运行在 CPU 还是 GPU 上。这个参数可以是整数（表示 GPU 编号）、字符串（如 `"cuda:0"`）或 `torch.device` 对象。在每次调用 `_forward` 之前，Pipeline 基类会自动将 `preprocess` 输出的张量移动到目标设备上：

```python
# src/transformers/pipelines/base.py
def ensure_tensor_on_device(self, inputs, device):
    # 递归地将 dict/list 中所有 tensor 移动到指定设备
```

这个递归方法能够处理嵌套的字典和列表结构，确保所有张量都被正确放置到目标设备。**为什么不直接让用户自己管理设备？** 因为 Pipeline 的核心设计目标是"零配置即可使用"。设备管理是基础设施层面的关注点，不应该泄露到用户的业务逻辑中。用户只需要告诉 Pipeline 使用哪个设备，数据搬运的细节由框架全权处理。

## 12.6 自动模型与分词器选择

当用户没有显式传入 `model` 和 `tokenizer` 参数时，`pipeline()` 工厂函数会进行智能的自动选择：

```python
# src/transformers/pipelines/__init__.py
if model is None:
    model = get_default_model_and_revision(targeted_task, ...)
```

每个预定义任务在 `SUPPORTED_TASKS` 字典中都注册了一个默认模型。例如，`"text-classification"` 任务默认使用 `distilbert-base-uncased-finetuned-sst-2-english` 这个经过情感分析微调的模型。这种默认值的设定经过了仔细考量，选择的都是在对应任务上表现良好且推理速度较快的轻量级模型，确保用户开箱即用时就能获得不错的效果。

如果用户传入了模型名称但没有指定分词器，框架会通过 `AutoTokenizer.from_pretrained(model_name)` 自动加载与模型匹配的分词器。这背后依赖的是下一章将详细讲解的 AutoClass 机制。

## 12.7 Pipeline 注册机制

除了框架内置的任务类型，Transformers 还提供了一套注册机制，允许用户和第三方库注册自定义的 Pipeline：

```python
# src/transformers/pipelines/__init__.py
PIPELINE_REGISTRY = PipelineRegistry(
    supported_tasks=SUPPORTED_TASKS, task_aliases=TASK_ALIASES
)

# 用户自定义注册
PIPELINE_REGISTRY.register_pipeline(
    "my-task",
    pipeline_class=MyPipeline,
    pt_model=AutoModel,
)
```

这种注册表模式是开闭原则的完美体现：框架对扩展开放（可以注册新的 Pipeline），对修改封闭（无需改动任何核心代码）。通过注册机制，整个社区都可以为 Pipeline 生态贡献新的任务类型，而框架本身的代码保持稳定。注册后的自定义 Pipeline 可以像内置 Pipeline 一样通过 `pipeline("my-task")` 来使用，享受完全相同的基础设施支持。

## 12.8 Task-Specific Pipelines 概览

Transformers 内置了非常丰富的 Pipeline 子类，覆盖了自然语言处理、计算机视觉和音频处理等多个领域。在自然语言处理方面，有 `TextClassificationPipeline` 用于文本分类、`TokenClassificationPipeline` 用于命名实体识别等序列标注任务、`QuestionAnsweringPipeline` 用于抽取式问答、`TextGenerationPipeline` 用于文本生成、`Text2TextGenerationPipeline` 用于序列到序列的生成任务、`SummarizationPipeline` 用于文本摘要、`TranslationPipeline` 用于机器翻译。在计算机视觉方面，有 `ImageClassificationPipeline` 和 `ObjectDetectionPipeline` 等。在语音领域，有 `AutomaticSpeechRecognitionPipeline` 用于语音识别。

每个子类只需要实现 `preprocess`、`_forward` 和 `postprocess` 三个方法，就能自动获得批处理、设备管理、错误处理、流式输出等全部基础设施能力。这种极低的扩展成本是三阶段架构最重要的工程价值所在。

## 本章小结

Pipeline 抽象层的核心设计思想是：**用最少的代码完成最常见的推理任务**。`pipeline()` 工厂函数通过任务名称自动选择模型和分词器，将用户从繁琐的类名记忆中解放出来。`Pipeline` 基类通过 `preprocess → _forward → postprocess` 三阶段模板方法将推理流程标准化，既实现了关注点分离，又天然支持批处理和设备管理。`PipelineIterator` 和 `ChunkPipeline` 分别处理了批量输入和长文本切分的场景。注册机制让整个生态可以无限扩展而不修改核心代码。这种分层设计让新增一个任务类型的 Pipeline 成本极低，同时保持了对外接口的高度一致性。理解 Pipeline 层的设计，是理解 Transformers "面向用户" 设计哲学的最佳入口。
