# 第 24 章 性能优化技巧

> "性能优化的艺术在于知道瓶颈在哪里，而不是到处猜测。" —— 盲目优化不如精准剖析，每一个优化决策都应该有数据支撑。

## 24.1 性能优化的全景图

Transformer 模型的推理和训练性能优化可以从多个层次入手：**算子级**（Flash Attention、算子融合）、**编译级**（torch.compile）、**精度级**（混合精度、量化）、**内存级**（梯度检查点、KV cache 优化）、**系统级**（批处理策略）。本章将逐一剖析这些技术的原理和在 Transformers 库中的使用方式。

## 24.2 Flash Attention

标准 Attention 的计算需要 $O(n^2)$ 的显存来存储注意力权重矩阵，当序列长度达到数千甚至数万时，这成为主要瓶颈。Flash Attention 通过**分块计算和内核融合**，将注意力计算的显存复杂度降低到 $O(n)$：

```python
# 在 Transformers 中启用 Flash Attention
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    attn_implementation="flash_attention_2",
    torch_dtype=torch.float16,
)
```

Flash Attention 的核心思想是将 Q、K、V 矩阵分成小块（tiles），在 GPU 的 SRAM 中完成计算，避免将完整的 $n \times n$ 注意力矩阵写回 HBM（高带宽显存）。这是一个 IO-aware 的算法设计，它利用了 GPU 内存层级的带宽差异。

Transformers 库中的集成方式是在模型定义中提供多种 attention 实现：

```python
# src/transformers/models/llama/modeling_llama.py
LLAMA_ATTENTION_CLASSES = {
    "eager": LlamaAttention,          # 标准实现
    "flash_attention_2": LlamaFlashAttention2,  # Flash Attention
    "sdpa": LlamaSdpaAttention,       # PyTorch SDPA
}
```

为什么提供多种实现而不是默认使用最快的？因为 Flash Attention 要求特定硬件（Ampere 及以上 GPU）和数据类型（fp16/bf16），并非所有环境都能使用。

## 24.3 SDPA 与 BetterTransformer

PyTorch 2.0 引入了 `scaled_dot_product_attention`（SDPA），它是一个统一的 attention 接口，能自动选择最佳的后端实现：

```python
# PyTorch 的 SDPA 会自动选择后端
# 优先级：Flash Attention > Memory-Efficient Attention > Math
import torch.nn.functional as F
output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
```

在 Transformers 中，可以通过 `attn_implementation="sdpa"` 启用。`BetterTransformer` 是早期的优化方案，现已被 SDPA 取代：

```python
# 旧方式（BetterTransformer）—— 已不推荐
model = model.to_bettertransformer()

# 新方式（SDPA）—— 推荐
model = AutoModel.from_pretrained("bert-base-uncased", attn_implementation="sdpa")
```

## 24.4 torch.compile

PyTorch 2.0 的 `torch.compile` 通过 TorchDynamo 捕获计算图，再用 TorchInductor 生成优化的内核代码：

```python
# 编译模型
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
model = torch.compile(model, mode="reduce-overhead")

# 首次推理会触发编译（较慢），后续推理会加速
output = model(**inputs)  # 编译 + 推理
output = model(**inputs)  # 纯推理，明显加速
```

`torch.compile` 的优化包括算子融合、内存规划优化、以及针对特定硬件的代码生成。`mode` 参数控制编译激进程度：

- `"default"`：平衡编译时间和运行速度
- `"reduce-overhead"`：减少 Python 开销，适合推理
- `"max-autotune"`：尝试更多优化策略，编译时间更长

需要注意的是，`torch.compile` 对动态 shape 的支持仍在改善中。在生成式模型中，序列长度每步变化，可能导致频繁重编译。使用 `dynamic=True` 参数可以缓解此问题。

## 24.5 梯度检查点（Gradient Checkpointing）

梯度检查点是一种用计算换显存的技术。正常反向传播需要保存所有中间激活值，而梯度检查点只保存部分层的激活值，其余在反向传播时重新计算：

```python
# 启用梯度检查点
model.gradient_checkpointing_enable()

# 或通过 TrainingArguments
training_args = TrainingArguments(
    gradient_checkpointing=True,
    # ...
)
```

在 Transformers 中，梯度检查点通常以 Transformer 层为粒度：

```python
# src/transformers/models/llama/modeling_llama.py
class LlamaModel(LlamaPreTrainedModel):
    def forward(self, ...):
        for decoder_layer in self.layers:
            if self.gradient_checkpointing and self.training:
                layer_outputs = torch.utils.checkpoint.checkpoint(
                    decoder_layer.__call__, hidden_states, ...
                )
            else:
                layer_outputs = decoder_layer(hidden_states, ...)
```

这大约能节省 60-70% 的激活值显存，代价是约 30% 的额外计算时间。对于显存受限但计算资源充裕的场景，这是一个极有价值的权衡。

## 24.6 混合精度训练（fp16/bf16）

混合精度训练使用较低精度的浮点数来加速计算并减少显存占用：

```python
# 通过 TrainingArguments 启用
training_args = TrainingArguments(
    fp16=True,    # 使用 FP16 混合精度
    # 或
    bf16=True,    # 使用 BF16 混合精度（推荐，Ampere 及以上 GPU）
)
```

BF16 相比 FP16 的优势在于**更大的动态范围**（与 FP32 相同的指数位），这意味着几乎不需要 loss scaling 来防止梯度下溢。对于 Ampere 及以上架构的 GPU，BF16 几乎总是更好的选择。

为什么叫"混合"精度？因为权重主副本仍然以 FP32 保存，只有前向和反向传播使用低精度计算。这确保了参数更新的数值稳定性。

## 24.7 KV Cache 优化

自回归生成中，每生成一个 token 都需要对之前所有 token 计算 attention。KV cache 缓存了已计算的 key 和 value，避免重复计算：

```python
# src/transformers/models/llama/modeling_llama.py
class LlamaAttention:
    def forward(self, hidden_states, past_key_value=None):
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        if past_key_value is not None:
            # 拼接历史 KV
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        return attn_output, (key_states, value_states)
```

Transformers 库引入了 **Static KV Cache** 来进一步优化：

```python
# 使用静态 KV cache（预分配固定大小的缓存）
from transformers import StaticCache

past_key_values = StaticCache(
    config=model.config,
    max_batch_size=1,
    max_cache_len=2048,
    device=model.device,
    dtype=torch.float16,
)
```

静态缓存预先分配固定大小的张量，避免了动态拼接（`torch.cat`）产生的内存碎片和分配开销。这对 `torch.compile` 也更友好，因为静态 shape 使编译器能进行更激进的优化。

## 24.8 Continuous Batching

传统的静态批处理中，一个 batch 内所有请求必须等最长序列生成完毕才能返回，导致短请求被长请求拖累。Continuous batching（连续批处理）允许在生成过程中动态插入和移除请求：

```
时间步 1: [请求A, 请求B, 请求C]  ← 请求 C 完成，移除
时间步 2: [请求A, 请求B, 请求D]  ← 插入新请求 D
时间步 3: [请求A, 请求D, 请求E]  ← 请求 B 完成，插入请求 E
```

这种策略能将 GPU 利用率提升 2-3 倍。虽然 Transformers 库本身不直接实现 continuous batching，但 vLLM 和 TGI（Text Generation Inference）等推理框架建立在 Transformers 模型之上，提供了完整的 continuous batching 支持。

## 24.9 内存分析与实用清单

在优化之前，首先要定位瓶颈：

```python
# 使用 PyTorch 内存分析
torch.cuda.memory_summary(device=0, abbreviated=True)

# 更详细的内存快照
torch.cuda.memory._record_memory_history()
# ... 运行你的代码 ...
torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")
```

最后，给出一份实用的性能优化检查清单：

1. **启用 Flash Attention 或 SDPA** —— 几乎无代价的性能提升
2. **使用 BF16 混合精度** —— 显存减半，速度翻倍
3. **开启梯度检查点** —— 显存不够时的首选方案
4. **尝试 torch.compile** —— 推理场景下通常有 10-30% 的加速
5. **使用静态 KV cache** —— 生成任务的推理优化
6. **调整 batch size** —— 找到显存利用率的最佳平衡点
7. **Profile first, optimize later** —— 用数据而非直觉指导优化

## 本章小结

性能优化是一个多层次的系统工程。Flash Attention 和 SDPA 在算子级减少了注意力计算的 IO 开销；torch.compile 在编译级进行图优化和代码生成；混合精度在数值级压缩存储和计算；梯度检查点和 KV cache 优化在内存级精细管理显存；continuous batching 在系统级提升吞吐量。这些技术可以叠加使用，但优化的第一步永远是 profiling——找到真正的瓶颈，而不是凭直觉猜测。
