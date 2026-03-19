# 第 11 章 多模态模型架构

> "多模态的核心挑战不是分别理解图像和文本，而是如何让两种表示在同一个模型中融合与交互。"

前一章介绍的 CLIP 通过独立的编码器将图像和文本映射到共享空间，但它无法进行复杂的跨模态推理。真正的多模态大模型需要让视觉信息深度参与语言模型的生成过程。本章以 LLaVA（Large Language and Vision Assistant）为核心案例，剖析 Transformers 库中多模态模型的设计模式。

## 11.1 多模态融合的三种范式

在深入代码之前，需要理解多模态融合的三种主要范式：

**晚期融合（Late Fusion）**：各模态独立编码后在最终阶段合并。CLIP 就是典型的晚期融合——图像和文本分别编码，只在相似度计算时交互。优点是简单高效，缺点是无法进行细粒度的跨模态推理。

**早期融合（Early Fusion）**：将不同模态的 token 拼接成一个序列，从最底层开始联合处理。这种方式让模型从第一层就能进行跨模态注意力，但代价是序列长度大幅增加。

**交叉注意力融合（Cross-Attention Fusion）**：在 Transformer 层中插入交叉注意力模块，让一种模态的 query 去 attend 另一种模态的 key/value。Flamingo 就是这种设计的代表，它在冻结的语言模型层之间插入了 gated cross-attention 层。

LLaVA 选择了早期融合的路线——将图像特征映射为视觉 token，与文本 token 拼接后送入语言模型。这种设计的优势在于完全复用现有的语言模型架构，无需修改模型内部结构。

## 11.2 LlavaForConditionalGeneration 总体架构

```python
# src/transformers/models/llava/modeling_llava.py
class LlavaForConditionalGeneration(LlavaPreTrainedModel):
    def __init__(self, config):
        self.vision_tower = AutoModel.from_config(config.vision_config)
        self.multi_modal_projector = LlavaMultiModalProjector(config)
        self.language_model = AutoModelForCausalLM.from_config(config.text_config)
```

架构清晰地分为三个部分：

1. **视觉编码器**（`vision_tower`）：通常是一个 CLIP ViT，负责将图像编码为视觉特征序列
2. **投影层**（`multi_modal_projector`）：将视觉特征的维度对齐到语言模型的隐藏维度
3. **语言模型**（`language_model`）：通常是 LLaMA 或 Mistral，负责理解和生成

为什么不直接把视觉特征送入语言模型？因为视觉编码器和语言模型的隐藏维度通常不同（例如 CLIP ViT 的 1024 维与 LLaMA 的 4096 维），需要投影层做维度适配。更重要的是，投影层还起到了"语义对齐"的作用——将视觉表示从 CLIP 的语义空间映射到语言模型能理解的语义空间。

## 11.3 多模态投影器

```python
# src/transformers/models/llava/modeling_llava.py
class LlavaMultiModalProjector(nn.Module):
    def __init__(self, config):
        self.linear_1 = nn.Linear(config.vision_config.hidden_size, config.text_config.hidden_size, bias=True)
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(config.text_config.hidden_size, config.text_config.hidden_size, bias=True)

    def forward(self, image_features):
        hidden_states = self.linear_1(image_features)
        hidden_states = self.act(hidden_states)
        hidden_states = self.linear_2(hidden_states)
        return hidden_states
```

投影器是一个简单的两层 MLP。为什么不用更复杂的结构？LLaVA 的实验表明，一个简单的 MLP 投影器就足以达到很好的效果，而更复杂的设计（如 Q-Former）并没有带来显著提升。这体现了一个重要的工程原则——当简单方案有效时，没必要增加复杂度。

## 11.4 图像 Token 占位符机制

LLaVA 的输入处理是其设计中最精巧的部分。用户输入的文本中包含一个特殊的图像占位符 `<image>`，模型需要将其替换为真实的视觉 token：

```python
# src/transformers/models/llava/modeling_llava.py
def _merge_input_ids_with_image_features(self, image_features, inputs_embeds, input_ids):
    # 1. 找到 input_ids 中 image_token 的位置
    # 2. 将 inputs_embeds 中对应位置替换为 image_features
    # 3. 同时更新 attention_mask 和 position_ids
```

这个过程的关键在于维度匹配：一个 `<image>` token 在 `input_ids` 中只占一个位置，但经过视觉编码器后会产生多个视觉 token（例如 ViT 的 576 个 patch token）。因此替换操作实际上是"一对多"的展开——序列长度会在图像位置处膨胀。

为什么用占位符机制而非固定位置？占位符让图像可以出现在对话的任意位置，甚至支持多张图像的场景。这比固定"图像在前、文本在后"的方案灵活得多，也更符合自然对话中图文交替的模式。

## 11.5 Processor 类：多模态预处理的统一接口

```python
# src/transformers/models/llava/processing_llava.py
class LlavaProcessor(ProcessorMixin):
    def __init__(self, image_processor, tokenizer):
        self.image_processor = image_processor
        self.tokenizer = tokenizer

    def __call__(self, text=None, images=None, **kwargs):
        # 处理文本：分词，保留 <image> 占位符
        # 处理图像：resize, normalize 等
        # 返回统一的 BatchFeature
```

`LlavaProcessor` 继承自 `ProcessorMixin`，负责协调图像和文本的预处理。它的设计遵循了 Transformers 库的一贯模式——让用户通过一个统一的入口完成所有预处理，不需要手动分别处理不同模态。

Processor 内部还需要处理对话模板（chat template）的问题。不同的模型使用不同的对话格式，Processor 通过 tokenizer 的 `apply_chat_template` 方法来处理这种差异，确保 `<image>` 占位符被正确地嵌入到对话结构中。

## 11.6 前向传播的完整流程

一次多模态前向传播的完整流程如下：

1. **预处理**：Processor 将图像转为像素张量，将文本分词为 `input_ids`
2. **视觉编码**：`vision_tower` 将图像编码为形状 `(batch, num_patches, vision_hidden_size)` 的特征
3. **维度投影**：`multi_modal_projector` 将视觉特征映射为 `(batch, num_patches, text_hidden_size)`
4. **序列融合**：将视觉 token 嵌入到文本嵌入序列的 `<image>` 位置
5. **语言模型**：融合后的序列送入语言模型，正常执行自回归生成

```python
# src/transformers/models/llava/modeling_llava.py
class LlavaForConditionalGeneration(LlavaPreTrainedModel):
    def forward(self, input_ids=None, pixel_values=None, ...):
        # Step 2: 视觉编码
        image_outputs = self.vision_tower(pixel_values)
        image_features = image_outputs.last_hidden_state

        # Step 3: 投影
        image_features = self.multi_modal_projector(image_features)

        # Step 4: 融合
        inputs_embeds = self._merge_input_ids_with_image_features(...)

        # Step 5: 语言模型前向
        outputs = self.language_model(inputs_embeds=inputs_embeds, ...)
```

注意语言模型接收的是 `inputs_embeds` 而非 `input_ids`——因为序列中的视觉 token 没有对应的词表 ID，只能以嵌入向量的形式传入。这就是第 5 章中提到的 `inputs_embeds` 参数的核心使用场景。

## 11.7 多模态模型如何扩展基础架构

从架构演进的角度看，多模态模型的设计哲学是"最小修改"——尽可能复用已有的预训练组件，只在必要的连接处添加新的模块。LLaVA 没有修改语言模型内部的任何一层，只是在外部添加了视觉编码器和投影层。这种设计使得：

- 可以直接利用预训练好的视觉模型和语言模型
- 训练成本大幅降低——只需训练投影层和微调部分参数
- 升级底座模型时无需重新设计架构

交叉注意力方案（如 Flamingo）虽然在理论上能实现更深度的融合，但需要在语言模型内部插入新的层，这增加了工程复杂度，也使得底座模型的升级变得困难。这解释了为什么当前主流的开源多模态模型大多采用类似 LLaVA 的早期融合方案。

## 本章小结

本章以 LLaVA 为案例，剖析了多模态模型在 Transformers 库中的实现。我们对比了三种融合范式（晚期融合、早期融合、交叉注意力融合），详细分析了视觉编码器、投影层和语言模型的组合方式，以及图像 token 占位符机制的实现细节。多模态模型的核心设计原则是"最小修改"——在不改变基础架构的前提下，通过外部模块的组合实现跨模态能力。这种务实的设计哲学，让多模态模型能够快速跟进底座模型的迭代，也让 Transformers 库的架构抽象经受住了从单模态到多模态的考验。
