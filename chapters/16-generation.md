# 第 16 章 生成策略（GenerationMixin）

> "预测下一个词元，直到停下来为止。" —— 自回归语言模型的全部秘密

文本生成是大语言模型最核心的能力，也是用户与模型交互最直接的方式。在 Transformers 框架中，所有生成逻辑都集中在 `GenerationMixin` 这个混入类中，它的核心方法 `generate()` 承载了从贪心搜索到束搜索、从对比搜索到辅助生成的全部解码策略。本章将深入这个框架中最复杂的方法之一，剖析它的内部编排架构和各个扩展点的设计考量。

## 16.1 GenerationMixin 的角色与定位

`GenerationMixin` 是一个典型的混入类，被 `PreTrainedModel` 继承后为模型注入生成能力：

```python
# src/transformers/generation/utils.py
class GenerationMixin:
    def generate(self, inputs=None, generation_config=None, ...):
        ...
```

**为什么使用混入模式而不是将生成逻辑直接写在 `PreTrainedModel` 中？** 因为生成是一个独立的功能关注点，并非所有模型都需要它。编码器模型如 BERT 专注于理解任务，不需要自回归生成能力。混入模式允许按需组合功能——只有自回归模型和序列到序列模型才混入生成能力，保持了基类职责的清晰。从代码组织的角度看，生成相关的所有代码（工具函数、配置类、停止条件、logits 处理器等）集中在 `generation/` 子目录下，形成了一个内聚的功能模块，便于独立开发和维护。

## 16.2 GenerationConfig 与配置解耦

在早期版本中，生成参数（如 `max_length`、`temperature`）混在模型配置 `PretrainedConfig` 中。现在这些参数被提取到专门的 `GenerationConfig` 对象中：

```python
# src/transformers/generation/configuration_utils.py
class GenerationConfig:
    max_length: int = 20
    max_new_tokens: int = None
    do_sample: bool = False
    num_beams: int = 1
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    ...
```

**为什么要将生成配置从模型配置中分离出来？** 这个分离决策有深层的架构考量。模型配置描述的是模型的结构属性——层数、隐藏维度、注意力头数等，这些是模型训练完成后就固定下来的不变量。而生成配置描述的是推理行为——采样温度、最大长度、束搜索宽度等，同一个模型在不同应用场景下需要完全不同的生成参数。将两类本质不同的配置混在一起，既违反了单一职责原则，也给用户的使用带来了困惑。

分离后带来了额外的好处：`GenerationConfig` 可以像模型权重一样保存到 Hub 并与他人共享。模型作者可以为自己的模型提供推荐的生成配置，用户加载模型时自动获得经过调优的默认参数。不同的应用场景（对话、创作、翻译等）可以各自维护一份生成配置，切换场景时只需要替换配置对象而无需修改任何代码。

## 16.3 generate() 方法的主流程

`generate()` 方法是一个大型的编排器，其简化流程如下：

```python
# src/transformers/generation/utils.py（简化）
def generate(self, inputs=None, generation_config=None, ...):
    # 1. 准备 generation_config
    generation_config = generation_config or self.generation_config

    # 2. 设置 stopping criteria
    stopping_criteria = self._get_stopping_criteria(generation_config, ...)

    # 3. 设置 logits processors
    logits_processor = self._get_logits_processor(generation_config, ...)

    # 4. 根据配置选择生成模式
    if generation_config.num_beams == 1:
        if generation_config.do_sample:
            return self._sample(input_ids, logits_processor, stopping_criteria, ...)
        else:
            return self._greedy_search(input_ids, logits_processor, stopping_criteria, ...)
    else:
        if generation_config.do_sample:
            return self._beam_sample(input_ids, ...)
        else:
            return self._beam_search(input_ids, ...)
```

在这个编排过程中，`generate()` 承担了大量的前置准备工作：验证和填充参数默认值、处理输入格式的兼容性、构建停止条件列表、构建 logits 处理器链、根据模型类型处理编码器输出等。实际的解码循环则委托给 `_greedy_search`、`_sample`、`_beam_search` 等具体的私有方法来执行。这种关注点分离使得每个具体解码方法只需要专注于自己的核心循环逻辑。

## 16.4 Stopping Criteria（停止条件）

停止条件决定了生成过程何时终止。框架将其抽象为可扩展的组件：

```python
# src/transformers/generation/stopping_criteria.py
class StoppingCriteria:
    def __call__(self, input_ids, scores, **kwargs) -> Union[bool, torch.BoolTensor]:
        raise NotImplementedError

class MaxLengthCriteria(StoppingCriteria):
    def __init__(self, max_length):
        self.max_length = max_length

    def __call__(self, input_ids, scores, **kwargs):
        return input_ids.shape[-1] >= self.max_length

class EosTokenCriteria(StoppingCriteria):
    def __init__(self, eos_token_id):
        self.eos_token_id = eos_token_id

    def __call__(self, input_ids, scores, **kwargs):
        # 检查每个序列是否已生成 EOS token
```

多个停止条件通过 `StoppingCriteriaList` 组合在一起，当任何一个条件满足时生成即停止。**为什么要用组合模式而不是将停止逻辑硬编码在生成循环中？** 因为停止条件的需求是开放且多样的。除了最基本的长度限制和结束符检测，用户可能需要在检测到特定文本模式时停止，或者在外部信号触发时停止，甚至根据实时计算的文本质量指标来决定是否停止。可扩展的停止条件列表让用户能够通过实现一个简单的回调类来注入任意复杂的停止逻辑，无需修改框架的任何代码。

## 16.5 Logits Processors（对数概率处理器）

Logits 处理器在每一步生成中对模型输出的原始 logits 进行修改，从而影响下一个 token 的选择概率分布：

```python
# src/transformers/generation/logits_process.py
class TemperatureLogitsWarper(LogitsProcessor):
    def __call__(self, input_ids, scores):
        return scores / self.temperature

class RepetitionPenaltyLogitsProcessor(LogitsProcessor):
    def __call__(self, input_ids, scores):
        for i in range(scores.shape[0]):
            for token_id in set(input_ids[i].tolist()):
                if scores[i, token_id] > 0:
                    scores[i, token_id] /= self.penalty
                else:
                    scores[i, token_id] *= self.penalty
        return scores
```

框架内置了非常丰富的处理器实现。`TemperatureLogitsWarper` 通过温度缩放控制分布的尖锐程度；`RepetitionPenaltyLogitsProcessor` 降低已出现 token 的概率以抑制重复；`TopKLogitsWarper` 只保留概率最高的 K 个候选；`TopPLogitsWarper` 根据累积概率动态截断；`NoRepeatNGramLogitsProcessor` 禁止生成已出现过的 N-gram；`ForcedEOSTokenLogitsProcessor` 在达到最大长度时强制生成结束符。这些处理器通过 `LogitsProcessorList` 按顺序依次应用，形成一个灵活的处理管道。

## 16.6 prepare_inputs_for_generation 钩子

每个具体的模型类需要实现 `prepare_inputs_for_generation` 方法，告诉生成循环如何从当前状态构造下一步的模型输入：

```python
# src/transformers/models/llama/modeling_llama.py
class LlamaForCausalLM(LlamaPreTrainedModel, GenerationMixin):
    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, ...
    ):
        if past_key_values is not None:
            input_ids = input_ids[:, -1:]  # 只取最后一个 token

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
        }
```

这个钩子方法的核心作用是实现 KV cache 机制下的增量推理。当 `past_key_values` 存在时，说明前面所有 token 的键值对已经被缓存，只需要将最后一个新生成的 token 送入模型即可。这将每一步生成的计算量从 O(序列长度) 降低到 O(1)，是自回归推理的关键优化。

**为什么需要这个钩子方法而不是在生成循环中统一处理？** 因为不同架构的模型对输入的需求差异很大。GPT 类模型需要 `position_ids`，编码器-解码器模型需要 `encoder_outputs`，视觉语言模型需要 `pixel_values`，语音模型需要 `input_features`。这些差异无法在通用循环中穷举覆盖，通过钩子方法将输入准备的责任下放到具体模型类，是处理这种多态性最优雅的方式。

## 16.7 _update_model_kwargs_for_generation

每完成一步生成后，需要更新传递给下一步的各项参数，这个工作由 `_update_model_kwargs_for_generation` 方法完成：

```python
# src/transformers/generation/utils.py
def _update_model_kwargs_for_generation(self, outputs, model_kwargs, ...):
    model_kwargs["past_key_values"] = outputs.past_key_values
    if "attention_mask" in model_kwargs:
        model_kwargs["attention_mask"] = torch.cat([
            model_kwargs["attention_mask"],
            model_kwargs["attention_mask"].new_ones((batch_size, 1))
        ], dim=-1)
```

这个方法完成两件关键的事情：将模型输出中的 `past_key_values` 传递给下一步（这就是 KV cache 的传递通道），以及将注意力掩码扩展一个位置（因为序列长度增加了一个 token）。虽然看起来简单，但这个方法是自回归生成循环能够正确运转的基石。如果 KV cache 的传递出错或者注意力掩码没有同步增长，生成结果将完全错误。

## 16.8 Assisted Generation（辅助生成与投机解码）

辅助生成是一种利用小模型加速大模型推理的技术，其核心思想来源于投机解码。基本原理是：用一个推理速度快但质量稍低的"草稿模型"快速生成多个候选 token，然后让目标大模型对这些候选 token 进行并行验证：

```python
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-70b")
assistant_model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b")

outputs = model.generate(
    input_ids, assistant_model=assistant_model, do_sample=False,
)
```

在 `generate()` 方法内部，当检测到 `assistant_model` 参数时，会进入 `_assisted_decoding` 分支。该方法的核心循环是：先让辅助模型自回归地生成 N 个候选 token，然后将包含这 N 个 token 的完整序列送入目标大模型做一次前向传播进行验证。由于大模型的前向传播是并行处理所有位置的，验证 N 个 token 的计算开销与生成单个 token 几乎相同。如果候选序列中的前 K 个 token 与大模型的预测一致，那么这 K 个 token 就被一次性接受。

**为什么这种方法能加速推理？** 大语言模型推理的主要瓶颈是串行的自回归解码——每一步都要执行一次完整的前向传播。辅助生成将多次串行的大模型前向传播替换为多次快速的小模型前向传播加一次大模型并行验证，总体延迟显著降低。当辅助模型与目标模型的预测高度一致时（这在连续文本中是很常见的），加速效果尤为明显，实测可达两到三倍的速度提升。

## 16.9 Contrastive Search（对比搜索）

对比搜索是一种旨在平衡文本质量和多样性的解码策略。它在选择下一个 token 时同时考虑两个因素：模型对该 token 的置信度（概率）和该 token 与已生成上下文的差异度（通过隐藏状态的余弦相似度衡量）：

```python
# 选择得分 = (1 - alpha) * 模型置信度 - alpha * 与上文的最大余弦相似度
```

当超参数 `alpha` 为零时退化为贪心搜索，`alpha` 越大则越鼓励选择与上文差异大的 token。这种设计有效缓解了语言模型常见的重复退化问题，在保持语义连贯性的同时显著提升了生成文本的多样性和信息量。与纯随机采样相比，对比搜索提供了更可控的多样性注入方式，不会像高温度采样那样产生不连贯的输出。

## 本章小结

`GenerationMixin.generate()` 是 Transformers 框架中最复杂也最核心的方法之一。它通过精心设计的分层架构编排了完整的文本生成流程。`GenerationConfig` 将生成参数从模型配置中解耦，使得同一个模型可以灵活适配不同的应用场景。`StoppingCriteria` 和 `LogitsProcessor` 通过组合模式提供了高度可扩展的停止条件和概率分布处理能力。`prepare_inputs_for_generation` 和 `_update_model_kwargs_for_generation` 作为钩子方法，巧妙地解决了不同模型架构之间输入格式差异的问题。辅助生成和对比搜索则展示了框架对前沿生成技术的快速集成能力。理解 `generate()` 方法的架构设计，是掌握大语言模型推理全流程的关键所在。
