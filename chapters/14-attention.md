# 第 14 章 注意力机制实现（标准/Flash/SDPA）

> "注意力就是你所需要的一切。" —— Vaswani et al., 2017

注意力机制是 Transformer 架构的核心计算原语。然而在工程实现层面，"如何高效地计算注意力"这个问题已经衍生出了多种不同的后端方案：从最朴素的矩阵乘法实现，到 IO 感知的 FlashAttention，再到 PyTorch 原生的 SDPA 接口。Transformers 库需要同时支持这些后端，让用户能够根据自己的硬件环境和性能需求灵活切换，同时保证上层模型代码无需任何修改。本章将完整剖析这套多后端注意力架构的设计思路和实现细节。

## 14.1 标准多头注意力实现

以 LLaMA 模型为例，标准注意力实现严格遵循经典的注意力公式 `Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V`：

```python
# src/transformers/models/llama/modeling_llama.py
class LlamaAttention(nn.Module):
    def __init__(self, config, layer_idx):
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, ...):
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        attn_weights = attn_weights + attention_mask
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, value_states)
```

这个实现直观易懂，但存在一个根本性的问题：`attn_weights` 矩阵的形状为 `(batch, heads, seq_len, seq_len)`。当序列长度增大时，这个矩阵的显存占用呈平方增长。对于一个序列长度为 8192 的模型，仅注意力权重矩阵就需要数 GB 的显存。在长上下文场景下，这种平方级的内存消耗往往成为整个系统的瓶颈，甚至直接导致显存溢出。正是这个痛点催生了后续各种优化后端的出现。

## 14.2 attn_implementation 配置

Transformers 通过一个统一的 `attn_implementation` 配置参数让用户在不同的注意力后端之间切换：

```python
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b",
    attn_implementation="flash_attention_2"  # 或 "sdpa"、"eager"
)
```

在模型内部，不同的后端实现被组织为独立的 Attention 类，通过一个字典映射进行选择：

```python
# src/transformers/models/llama/modeling_llama.py
LLAMA_ATTENTION_CLASSES = {
    "eager": LlamaAttention,
    "flash_attention_2": LlamaFlashAttention2,
    "sdpa": LlamaSdpaAttention,
}
```

模型初始化时根据配置从字典中获取对应的注意力类来构建每一层。**为什么使用字典映射的策略模式而不是简单的条件分支？** 因为策略模式使得新增注意力后端的扩展成本降到最低——只需要编写一个新的 Attention 子类并在字典中注册一条映射，完全无需修改已有的代码。这种设计在框架快速迭代新技术时尤为重要，过去两年中注意力优化领域的进展速度极快，策略模式让框架能够从容应对。

## 14.3 FlashAttention2 集成

FlashAttention 由 Tri Dao 提出，是近年来最具影响力的注意力优化技术之一。它的核心思想是通过 IO 感知的分块计算来避免在高带宽内存中实体化完整的注意力权重矩阵。具体来说，FlashAttention 将 Query、Key、Value 矩阵分成小块，在 SRAM（片上高速缓存）中完成注意力计算，然后通过在线 softmax 算法将各块的结果正确合并：

```python
# src/transformers/models/llama/modeling_llama.py
class LlamaFlashAttention2(LlamaAttention):
    def forward(self, hidden_states, attention_mask=None, ...):
        attn_output = _flash_attention_forward(
            query_states, key_states, value_states,
            attention_mask, q_length,
            dropout=self.attention_dropout,
            is_causal=self.is_causal,
        )
```

FlashAttention 带来了两个层面的收益。从显存角度看，不再需要实体化 `(seq_len, seq_len)` 的注意力权重矩阵，显存使用从 O(N^2) 降低到 O(N)，使得长上下文推理成为可能。从速度角度看，通过减少 GPU 高带宽内存的读写次数，即使在短序列场景下也能获得显著的加速——这是因为现代 GPU 的计算能力远超内存带宽，减少 IO 操作带来的收益往往超过计算层面的优化。

集成 FlashAttention 时需要处理一些特殊的兼容性问题。最重要的是掩码处理：FlashAttention 不支持任意形状的注意力掩码，只支持因果掩码和基于序列长度的填充掩码。因此框架提供了 `_upad_input` 辅助函数，将包含 padding 的输入转换为紧凑的 unpad 格式——即物理上移除所有 padding token，通过 `cu_seqlens`（累积序列长度）数组来记录每个序列的边界。

## 14.4 SDPA 后端

PyTorch 2.0 引入的 `torch.nn.functional.scaled_dot_product_attention` 是一个原生的注意力计算接口，它在底层会自动根据输入形状和硬件环境选择最优的实现方式——可能是 FlashAttention 内核、Memory-Efficient Attention 内核或纯数学实现：

```python
# src/transformers/models/llama/modeling_llama.py
class LlamaSdpaAttention(LlamaAttention):
    def forward(self, hidden_states, attention_mask=None, ...):
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states, key_states, value_states,
            attn_mask=causal_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
        )
```

**为什么框架在支持 SDPA 的同时还要单独集成 FlashAttention？** 两者的定位不同。SDPA 是 PyTorch 官方接口，不需要安装额外依赖，兼容性最好，是大多数用户的默认最优选择。但直接调用 `flash_attn` 库的 FlashAttention 实现在某些场景下能提供更精细的控制——例如滑动窗口注意力的原生支持、更灵活的序列长度处理以及特定硬件上更极致的性能调优。两种方案形成互补而非替代关系：SDPA 覆盖通用场景，FlashAttention 服务于追求极致性能的高级用户。

## 14.5 注意力掩码处理

注意力掩码的处理是注意力实现中最容易出错也最需要仔细理解的部分。Transformer 模型通常需要处理两种类型的掩码：**因果掩码**用于防止模型在生成时看到未来位置的信息，**填充掩码**用于告诉模型忽略批处理中用于对齐长度的 padding token。

```python
# src/transformers/modeling_attn_mask_utils.py
class AttentionMaskConverter:
    def __init__(self, is_causal: bool, sliding_window: int = None):
        self.is_causal = is_causal
        self.sliding_window = sliding_window

    @staticmethod
    def _make_causal_mask(input_ids_shape, dtype, device, past_key_values_length):
        bsz, tgt_len = input_ids_shape
        mask = torch.full((tgt_len, tgt_len), torch.finfo(dtype).min, device=device)
        mask_cond = torch.arange(tgt_len, device=device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(tgt_len, 1), 0)
```

框架提供了 `_prepare_4d_attention_mask` 和 `_prepare_4d_causal_attention_mask` 两个关键函数。它们负责将用户传入的二维掩码 `(batch_size, seq_len)` 扩展为四维格式 `(batch_size, 1, seq_len, seq_len)`。在四维掩码中，需要被屏蔽的位置填充极大的负值（如浮点数类型的最小值 `-3.4e38`），这些位置经过 softmax 变换后权重趋近于零。

**为什么使用极大负值而不是在 softmax 之后直接将对应位置的权重置零？** 这涉及数值稳定性的考量。在 softmax 输入上加极大负值，数学上等价于在输出中将对应位置置零，但这种方式能够与 softmax 的计算自然融合，无需额外的后处理步骤。更重要的是，如果在 softmax 之后置零，需要重新归一化剩余位置的权重，否则权重之和不为一，可能引发梯度计算和数值精度方面的问题。

`AttentionMaskConverter` 还支持滑动窗口注意力的掩码生成。在这种模式下，每个位置只能关注其前方固定窗口大小范围内的位置，超出窗口的位置同样被掩码屏蔽。

## 14.6 Grouped Query Attention（GQA）

现代大语言模型（如 LLaMA 2、Mistral、Gemma 等）普遍采用分组查询注意力机制。在标准多头注意力中，Query、Key 和 Value 的头数相同。GQA 则让 Key 和 Value 使用更少的头数，多个 Query 头共享同一组 Key-Value 头：

```python
# src/transformers/models/llama/modeling_llama.py
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """将 KV head 复制 n_rep 次以匹配 Q head 数量"""
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)
```

`repeat_kv` 函数通过 `expand` 和 `reshape` 操作将 KV 头复制到与 Q 头数量一致，从而复用标准多头注意力的计算逻辑。GQA 是标准多头注意力和多查询注意力之间的一个工程折中：显著减少 KV cache 的显存占用（因为只需要缓存较少数量的 KV 头），同时模型质量的损失非常小。对于推理场景来说，KV cache 的大小往往是制约批处理规模和序列长度的主要瓶颈，GQA 正是针对这个瓶颈做出的优化。

## 14.7 性能对比与选择建议

三种注意力后端各有适用场景，下表总结了它们的关键特性差异：

| 后端 | 额外依赖 | 长序列显存 | 速度 | 兼容性 |
|------|----------|-----------|------|--------|
| eager（标准） | 无 | O(N^2) | 基准 | 最好 |
| SDPA | PyTorch >= 2.0 | 依底层实现而定 | 较快 | 好 |
| FlashAttention2 | flash-attn 库 | O(N) | 最快 | 需要 Ampere 及更新架构的 GPU |

Transformers 的默认选择策略体现了渐进增强的思路：如果检测到 PyTorch 版本支持 SDPA，则默认使用 SDPA 后端，因为它在大多数场景下都能提供较好的性能且无需额外依赖。用户可以通过显式指定 `attn_implementation="flash_attention_2"` 来获得最佳性能。如果框架检测到不兼容的条件——例如不支持的数据类型、不匹配的 head 维度或缺少必要的库——会自动回退到 eager 模式并发出警告，确保模型始终能够正常运行。

## 本章小结

Transformers 的注意力实现体现了 **多后端统一接口** 的工程设计思路。通过 `attn_implementation` 配置参数和策略模式，同一个模型可以在标准实现、FlashAttention2 和 SDPA 三种后端之间无缝切换，上层代码完全无需修改。`AttentionMaskConverter` 将因果掩码、填充掩码和滑动窗口掩码的处理逻辑统一封装，避免了各模型重复实现掩码逻辑。GQA 通过 `repeat_kv` 函数优雅地将 KV 头扩展到与 Q 头匹配的数量，在不改变计算流程的前提下实现了显存优化。这种架构设计使得框架既能快速跟进最新的注意力优化技术，又不会给现有用户带来迁移负担——这正是一个成熟深度学习框架应有的工程品质。
