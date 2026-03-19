# 第 9 章 LLaMA/Mistral 实现剖析

> "如果说 GPT-2 定义了自回归模型的基本范式，那么 LLaMA 则代表了这一范式在工程上的极致进化。每一处改动都有明确的理由。"

LLaMA 和 Mistral 是当前开源大语言模型的代表。它们在 Transformer 的基础架构上做了多项关键改进：RoPE 旋转位置编码、RMSNorm 归一化、GQA 分组查询注意力、SwiGLU 激活函数。本章将深入 `modeling_llama.py`，逐一剖析这些现代化设计，并解释 Mistral 的滑动窗口注意力机制。

## 9.1 文件结构与核心类

```python
# src/transformers/models/llama/modeling_llama.py
```

LLaMA 的代码结构与 GPT-2 高度相似：`LlamaModel` 作为基础模型，`LlamaForCausalLM` 添加语言模型头。核心组件链为 `LlamaRMSNorm` → `LlamaRotaryEmbedding` → `LlamaAttention` → `LlamaMLP` → `LlamaDecoderLayer` → `LlamaModel`。

但与 GPT-2 相比，每一个组件的内部实现都有显著变化。这些变化并非为了创新而创新，而是经过大规模训练验证后的工程最优解。

## 9.2 RoPE：旋转位置编码

RoPE（Rotary Position Embedding）是 LLaMA 最核心的设计之一，替代了 BERT 和 GPT-2 中的可学习绝对位置编码。

```python
# src/transformers/models/llama/modeling_llama.py
class LlamaRotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000):
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
```

RoPE 的核心思想是通过旋转矩阵将位置信息编码到 query 和 key 中。具体而言，它将相邻的两个维度作为一个二维平面，按照与位置相关的角度进行旋转：

```python
# src/transformers/models/llama/modeling_llama.py
def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None):
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```

为什么 RoPE 优于可学习的绝对位置编码？首先，RoPE 使得注意力分数天然地依赖于两个 token 之间的相对距离，而非绝对位置。其次，RoPE 具备理论上的长度外推能力——虽然实际中仍需配合 NTK-aware scaling 等技巧，但基础框架是支持的。第三，RoPE 不引入额外参数，完全由数学公式确定。

## 9.3 RMSNorm：更简洁的归一化

```python
# src/transformers/models/llama/modeling_llama.py
class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states
```

与 LayerNorm 相比，RMSNorm 去掉了均值中心化步骤，只保留了方差归一化。为什么这么设计？研究表明 LayerNorm 的效果主要来自缩放不变性（scale invariance），而非平移不变性（shift invariance）。去掉均值计算后，RMSNorm 在保持效果的同时减少了约 10-15% 的计算量。在大模型的数十亿次前向传播中，这个优化积少成多。

## 9.4 GQA：分组查询注意力

标准多头注意力（MHA）中，每个注意力头都有独立的 query、key、value。GQA（Grouped Query Attention）让多个 query 头共享同一组 key 和 value 头：

```python
# src/transformers/models/llama/modeling_llama.py
class LlamaAttention(nn.Module):
    def __init__(self, config):
        self.num_heads = config.num_attention_heads           # 例如 32
        self.num_key_value_heads = config.num_key_value_heads # 例如 8
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads  # 4
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
```

当 `num_key_value_heads = 1` 时退化为 MQA（Multi-Query Attention），当 `num_key_value_heads = num_heads` 时退化为标准 MHA。GQA 是两者的折中。

为什么要减少 KV 头？在自回归生成中，KV 缓存的显存占用与 KV 头数成正比。32 个 query 头对应 8 个 KV 头，KV 缓存的显存直接降为原来的 1/4，这对长序列生成至关重要。实验表明，GQA 在大幅减少 KV 缓存的同时，模型质量几乎无损。

## 9.5 SwiGLU 激活函数

LLaMA 的前馈网络采用 SwiGLU 替代了 GPT-2 中的 GELU：

```python
# src/transformers/models/llama/modeling_llama.py
class LlamaMLP(nn.Module):
    def __init__(self, config):
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = nn.SiLU()  # swish 函数

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

SwiGLU 的关键在于引入了门控机制：`gate_proj` 经过 SiLU 激活后与 `up_proj` 逐元素相乘，形成一种"选择性激活"。注意这里用了三个线性层而非两个——多出的 `gate_proj` 提供了门控信号。为了保持总参数量不变，`intermediate_size` 通常设为 `hidden_size` 的 8/3 倍而非传统的 4 倍。另一个细节是所有线性层都不带 bias，这在大模型中是常见做法，既节省参数又简化了张量并行的实现。

## 9.6 Mistral 的滑动窗口注意力

Mistral 在 LLaMA 的基础上引入了滑动窗口注意力（Sliding Window Attention）：

```python
# src/transformers/models/mistral/modeling_mistral.py
# 每个 token 只关注最近 sliding_window 个 token
```

标准因果注意力的计算量随序列长度二次增长。滑动窗口将注意力范围限制在固定大小的窗口内，使计算复杂度从 O(n²) 降至 O(n × w)，其中 w 是窗口大小。尽管单层只能看到窗口内的信息，但通过多层堆叠，信息可以逐层传播——L 层模型的有效感受野为 L × w。Mistral 7B 使用 4096 的窗口大小和 32 层，理论感受野超过 13 万 token。

## 9.7 KV 缓存的现代实现

LLaMA 和 Mistral 的 KV 缓存实现比 GPT-2 更加精细。Transformers 库引入了 `Cache` 类体系来统一管理：

```python
# src/transformers/cache_utils.py
class DynamicCache(Cache):
    def update(self, key_states, value_states, layer_idx):
        # 动态增长缓存
        self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
        self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
```

相比 GPT-2 简单的元组拼接，`DynamicCache` 提供了更好的抽象——支持动态增长、静态预分配、以及滑动窗口缓存等多种策略。这种抽象让不同的模型可以共享缓存管理逻辑，也方便了推理框架（如 vLLM）的集成。

## 本章小结

本章详细剖析了 LLaMA 和 Mistral 的核心实现。RoPE 解决了位置编码的长度外推问题，RMSNorm 简化了归一化计算，GQA 大幅降低了 KV 缓存开销，SwiGLU 通过门控机制提升了表达能力，滑动窗口注意力控制了长序列的计算量。这些改进并非独立发明，而是社区经过大量实验验证后凝聚的共识。理解这些设计选择背后的动机，比记住具体的代码实现更为重要——因为新模型会不断出现，但设计原则是相通的。
