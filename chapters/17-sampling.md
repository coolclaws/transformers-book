# 第 17 章 采样方法（beam search/greedy/sampling）

> "语言模型给出的是概率分布，而我们需要的是确定性的文本。从分布到文本的这一步，决定了生成质量的上限。"

上一章我们分析了 `generate()` 方法如何编排整个生成流程。本章将深入每一种具体的解码策略，剖析它们的实现细节和设计权衡，理解框架如何通过参数组合自动选择解码模式。

## 17.1 生成模式的自动选择

`generate()` 方法不要求用户直接指定使用哪种解码算法，而是根据 `GenerationConfig` 中的参数组合来推断最合适的生成模式：

```python
# src/transformers/generation/utils.py（简化逻辑）
def _get_generation_mode(generation_config):
    if generation_config.num_beams == 1:
        if generation_config.do_sample:
            return GenerationMode.SAMPLE
        else:
            return GenerationMode.GREEDY_SEARCH
    else:
        if generation_config.do_sample:
            return GenerationMode.BEAM_SAMPLE
        else:
            return GenerationMode.BEAM_SEARCH
```

除了上述四种基本模式外，框架还支持 `GROUP_BEAM_SEARCH`（多样性束搜索）、`CONTRASTIVE_SEARCH`（对比搜索）和 `ASSISTED_GENERATION`（辅助生成）等进阶模式。

**为什么不让用户直接指定解码方法的名称？** 这是一个有意为之的接口设计决策。用户设置的是语义清晰的参数——`num_beams` 表示"我希望同时考虑多少个候选序列"，`do_sample` 表示"我希望引入随机性"。这些参数描述的是用户的意图而非实现细节。框架根据意图的组合自动映射到最合适的底层算法。这种声明式的接口比命令式的方法名指定更加直觉化，也更不容易出错。

## 17.2 Greedy Search（贪心搜索）

贪心搜索是最简单的解码策略：在每一步中，选择概率最高的那个 token 作为输出。

```python
# src/transformers/generation/utils.py（简化）
def _greedy_search(self, input_ids, logits_processor, stopping_criteria, ...):
    while True:
        model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)
        outputs = self(**model_inputs)

        next_token_logits = outputs.logits[:, -1, :]
        next_token_scores = logits_processor(input_ids, next_token_logits)
        next_tokens = torch.argmax(next_token_scores, dim=-1)

        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        model_kwargs = self._update_model_kwargs_for_generation(outputs, model_kwargs)

        if stopping_criteria(input_ids, scores):
            break

    return input_ids
```

循环的每一轮包含四个关键操作：首先通过 `prepare_inputs_for_generation` 构造模型输入（利用 KV cache 实现增量推理）；然后执行模型前向传播获取最后一个位置的 logits；接着通过 `logits_processor` 应用各种处理器（如重复惩罚）后取 argmax；最后更新模型参数并检查停止条件。

贪心搜索的优点是确定性和计算效率——每步只需要一次前向传播和一次 argmax 操作。但它的核心缺陷在于只做了局部最优选择，无法考虑全局序列的质量。在实践中，贪心搜索经常产生重复循环——模型陷入一个高概率的局部模式后不断重复相同的短语。这也是为什么实际应用中很少单独使用纯贪心搜索，而是会搭配重复惩罚等处理器来缓解退化问题。

## 17.3 Sampling（随机采样）

随机采样不是确定性地选择概率最高的 token，而是从概率分布中按概率进行随机抽取：

```python
# src/transformers/generation/utils.py（简化）
def _sample(self, input_ids, logits_processor, stopping_criteria, logits_warper, ...):
    while True:
        outputs = self(**model_inputs)
        next_token_logits = outputs.logits[:, -1, :]

        next_token_scores = logits_processor(input_ids, next_token_logits)
        next_token_scores = logits_warper(input_ids, next_token_scores)

        probs = F.softmax(next_token_scores, dim=-1)
        next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)

        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        ...
```

需要特别注意的是，采样模式中 logits 会经过两层处理。第一层是 `logits_processor`，负责施加硬性约束，例如重复惩罚、禁止特定词汇等；第二层是 `logits_warper`，负责调节概率分布的形状，例如温度缩放、top-k 截断、top-p 截断等。两层的分离是有意义的：处理器施加的是必须满足的约束条件，而变形器调节的是分布的统计特性，两类操作的性质不同，分开管理使得逻辑更加清晰。

## 17.4 Temperature Scaling（温度缩放）

温度参数通过缩放 logits 来控制采样的随机程度：

```python
# src/transformers/generation/logits_process.py
class TemperatureLogitsWarper(LogitsWarper):
    def __call__(self, input_ids, scores):
        return scores / self.temperature
```

当温度小于一时，logits 被等比放大，softmax 之后分布变得更加尖锐集中，模型倾向于选择概率最高的几个 token，行为趋近于贪心搜索。当温度大于一时，logits 被缩小，分布变得更加平坦均匀，低概率 token 获得更多被选中的机会，输出更加多样但可能缺乏连贯性。温度等于一时就是模型的原始概率分布。

**为什么温度缩放在 softmax 之前而不是之后操作？** 在 softmax 之前对 logits 除以温度，数学上等价于对概率分布取一个幂次变换。这个变换有良好的理论性质——它保持了 token 之间的相对排序，只改变概率的集中程度。如果在 softmax 之后直接修改概率值，不仅需要重新归一化以保证概率之和为一，还可能引入不可预测的数值问题。

## 17.5 Top-k 和 Top-p 过滤

温度缩放改变了整个分布的形状，但没有截断尾部的低概率 token。Top-k 和 Top-p 通过不同的策略来实现概率分布的截断：

```python
# src/transformers/generation/logits_process.py
class TopKLogitsWarper(LogitsWarper):
    def __call__(self, input_ids, scores):
        top_k = min(self.top_k, scores.size(-1))
        indices_to_remove = scores < torch.topk(scores, top_k)[0][..., -1, None]
        scores = scores.masked_fill(indices_to_remove, self.filter_value)
        return scores

class TopPLogitsWarper(LogitsWarper):
    def __call__(self, input_ids, scores):
        sorted_logits, sorted_indices = torch.sort(scores, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > self.top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        ...
```

Top-k 的逻辑很直接：只保留概率最高的 k 个 token，其余全部设为负无穷。Top-p（又称 nucleus sampling）则更加精巧：将 token 按概率从大到小排序，累加概率直到超过阈值 p，保留累积概率在阈值内的所有 token。

**为什么 top-p 在实践中通常优于 top-k？** 关键区别在于对分布形状的自适应能力。Top-k 使用固定的候选数量，无法适应不同的分布形态。当模型对下一个 token 非常确定时（例如"中华人民共和"之后几乎必然是"国"），前几个 token 的概率已经占据了绝大部分质量，保留 50 个候选引入了大量不必要的噪声。反过来，当模型不确定时（例如句子开头可以有很多合理的选择），50 个候选可能又过于保守。Top-p 根据实际的概率分布动态调整候选集的大小——确定时候选少，不确定时候选多——天然地适应了分布的置信度。

## 17.6 Repetition Penalty（重复惩罚）

重复惩罚通过降低已经出现过的 token 的概率来抑制生成中的重复现象：

```python
# src/transformers/generation/logits_process.py
class RepetitionPenaltyLogitsProcessor(LogitsProcessor):
    def __call__(self, input_ids, scores):
        score = torch.gather(scores, 1, input_ids)
        score = torch.where(score > 0, score / self.penalty, score * self.penalty)
        scores.scatter_(1, input_ids, score)
        return scores
```

这段实现中对正负分值的区分处理非常精妙，值得仔细理解。对于正的 logit 分值，除以惩罚系数使其减小；对于负的 logit 分值，乘以惩罚系数使其更负。两种操作的效果一致——都是降低该 token 被选中的概率。如果不区分正负而统一使用乘法，负分值乘以大于一的惩罚系数反而会变得更大（更接近零），导致概率不降反升，完全违背了惩罚的初衷。这个细节体现了看似简单的算法在工程实现中需要考虑的边界情况。

## 17.7 Beam Search（束搜索）

束搜索同时维护多个候选序列，在每一步扩展所有候选，然后只保留总得分最高的 `num_beams` 个。这种策略通过有限的搜索宽度在计算效率和全局最优性之间取得平衡：

```python
# src/transformers/generation/utils.py（简化）
def _beam_search(self, input_ids, beam_scorer, logits_processor, stopping_criteria, ...):
    batch_beam_size = input_ids.shape[0]  # batch_size * num_beams

    while True:
        outputs = self(**model_inputs)
        next_token_logits = outputs.logits[:, -1, :]
        next_token_scores = F.log_softmax(next_token_logits, dim=-1)

        next_token_scores = logits_processor(input_ids, next_token_scores)
        next_token_scores = next_token_scores + beam_scores[:, None]

        vocab_size = next_token_scores.shape[-1]
        next_token_scores = next_token_scores.view(batch_size, num_beams * vocab_size)

        next_token_scores, next_tokens = torch.topk(
            next_token_scores, 2 * num_beams, dim=1, largest=True, sorted=True
        )

        beam_outputs = beam_scorer.process(
            input_ids, next_token_scores, next_tokens, ...
        )
```

注意这里使用的是 `log_softmax` 而非 `softmax`——因为束搜索的得分是各步概率的乘积，取对数后变为加法，避免了连乘导致的数值下溢问题。将所有 beam 的得分展平为 `(batch_size, num_beams * vocab_size)` 后取 top-k，等价于在所有候选的所有可能扩展中选出最优的若干个。

`BeamSearchScorer` 是束搜索的核心管理组件，它负责三项关键工作：从候选扩展中筛选保留哪些 beam、将生成了结束符的 beam 移入完成列表、在搜索结束时从所有完成和未完成的 beam 中选出最终结果。

```python
# src/transformers/generation/beam_search.py
class BeamSearchScorer:
    def process(self, input_ids, next_scores, next_tokens, next_indices, ...):
        # 对每个 batch 元素，选择 num_beams 个最优 beam
        ...

    def finalize(self, input_ids, final_beam_scores, ...):
        # 从完成和未完成的 beam 中选出最终输出
        ...
```

**为什么在 top-k 选择时取 `2 * num_beams` 个候选而不是恰好 `num_beams` 个？** 因为其中一部分候选可能以结束符 EOS 结尾。这些完成的 beam 会被放入完成列表中，不再参与后续的搜索扩展。如果只取恰好 `num_beams` 个候选，某些 beam 完成后可能导致活跃 beam 数量不足。取两倍数量提供了足够的冗余，确保即使有多个 beam 同时完成，搜索依然能正常进行。

## 17.8 Beam Sample（束采样）

束采样将束搜索和随机采样结合在一起：在每一步扩展 beam 时，不是确定性地取概率最高的候选，而是从概率分布中随机采样：

```python
probs = F.softmax(next_token_scores, dim=-1)
next_tokens = torch.multinomial(probs, num_samples=2 * num_beams)
```

这种方法兼具束搜索的质量保证和随机采样的多样性，适合需要生成多个高质量候选的场景。

## 17.9 LogitsProcessor 与 LogitsWarper 的分层设计

框架将 logits 的处理操作明确分为两个层次，这种分层设计反映了两类操作本质上的不同：

**LogitsProcessor** 施加的是硬性约束。`MinLengthLogitsProcessor` 在序列长度未达到最小要求时将结束符的 logit 设为负无穷，确保生成不会过早终止。`NoBadWordsLogitsProcessor` 禁止生成特定的敏感词汇。`ForcedBOSTokenLogitsProcessor` 强制第一个生成的 token 为指定的起始符。这些约束在所有生成模式下（包括贪心和束搜索）都需要生效。

**LogitsWarper** 调节的是分布的统计形状。温度缩放、top-k 截断、top-p 截断都属于这一类。它们只在采样模式下有意义——贪心搜索直接取最大值，调节分布形状对结果没有任何影响。

```python
# src/transformers/generation/utils.py
def _get_logits_warper(self, generation_config):
    warpers = LogitsProcessorList()
    if generation_config.temperature > 0 and generation_config.temperature != 1.0:
        warpers.append(TemperatureLogitsWarper(generation_config.temperature))
    if generation_config.top_k > 0:
        warpers.append(TopKLogitsWarper(top_k=generation_config.top_k))
    if generation_config.top_p < 1.0:
        warpers.append(TopPLogitsWarper(top_p=generation_config.top_p))
    return warpers
```

这段构建逻辑展示了另一个设计细节：只有参数偏离默认值时才会添加对应的 warper。温度为一时不添加温度 warper，top-p 为一时不添加 top-p warper，这避免了不必要的恒等变换计算开销。

## 本章小结

本章详细剖析了 Transformers 中各种采样方法的实现原理和设计权衡。贪心搜索以其确定性和效率适合对输出一致性要求高的场景，但容易产生重复退化。随机采样通过温度、top-k 和 top-p 三个维度控制随机性，在创造性任务中表现优异。束搜索通过同时维护多个候选序列来逼近全局最优解，适合机器翻译等对精确性要求高的任务。框架通过 `GenerationConfig` 的参数组合声明式地选择生成模式，通过 `LogitsProcessor` 和 `LogitsWarper` 的分层设计实现了灵活而清晰的概率处理管道。`BeamSearchScorer` 封装了束管理的复杂状态逻辑，`RepetitionPenaltyLogitsProcessor` 中正负分值的区分处理展示了工程实现中对边界情况的细致考量。理解这些采样方法的原理与实现，是调优大语言模型生成质量的基础。
