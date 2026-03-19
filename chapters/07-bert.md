# 第 7 章 BERT 实现剖析

> "理解一个模型最好的方式，不是读论文，而是读它的代码。BERT 是 Transformers 库中最经典的参考实现。"

BERT（Bidirectional Encoder Representations from Transformers）是 Transformers 库中历史最悠久、也最具教学意义的模型实现之一。几乎所有后续的 encoder 类模型都以它为蓝本。本章将逐层拆解 `modeling_bert.py` 的核心结构，帮助读者建立对 Transformer encoder 实现的完整认知。

## 7.1 文件结构总览

BERT 的实现集中在一个文件中：

```python
# src/transformers/models/bert/modeling_bert.py
```

这个文件包含了从底层组件到任务头的完整实现链：`BertEmbeddings` → `BertAttention` → `BertLayer` → `BertEncoder` → `BertModel` → 各种 `BertForXxx` 任务头。这种"自底向上"的组织方式是 Transformers 库的惯例——先定义最小的可复用单元，再逐层组合。

## 7.2 BertEmbeddings：三种嵌入的叠加

```python
# src/transformers/models/bert/modeling_bert.py
class BertEmbeddings(nn.Module):
    def __init__(self, config):
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
```

BERT 的输入是三种嵌入的逐元素相加：词嵌入（word embeddings）、位置嵌入（position embeddings）和段落类型嵌入（token type embeddings）。为什么用相加而不是拼接？因为拼接会使隐藏维度膨胀三倍，而相加保持了维度不变，让后续所有层都可以使用统一的 `hidden_size`。

位置嵌入采用可学习的绝对位置编码，最大长度由 `max_position_embeddings`（默认 512）决定。`token_type_embeddings` 的 `type_vocab_size` 默认为 2，用于区分句对任务中的两个句子。叠加后经过 LayerNorm 和 Dropout，这一"归一化在前"的设计让训练更稳定。

## 7.3 BertAttention：自注意力的标准实现

BertAttention 由两个子模块组成：`BertSelfAttention` 负责计算注意力权重，`BertSelfOutput` 负责投影和残差连接。

```python
# src/transformers/models/bert/modeling_bert.py
class BertSelfAttention(nn.Module):
    def __init__(self, config):
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
```

自注意力的计算遵循经典公式 `Attention(Q,K,V) = softmax(QK^T / sqrt(d_k))V`。代码中通过 `transpose_for_scores` 方法将线性投影的输出从 `(batch, seq_len, hidden_size)` 重塑为 `(batch, num_heads, seq_len, head_size)`，从而实现多头并行计算。

为什么要拆分成多头？单个注意力头只能捕捉一种关联模式，而多头机制允许模型同时关注不同类型的语义关系——比如一个头关注句法依赖，另一个头关注共指关系。

`BertSelfOutput` 则对注意力输出做线性投影后，与输入做残差连接并通过 LayerNorm：

```python
# src/transformers/models/bert/modeling_bert.py
class BertSelfOutput(nn.Module):
    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)  # 残差连接
        return hidden_states
```

## 7.4 BertLayer 与 BertEncoder：层的堆叠

`BertLayer` 组合了 `BertAttention` 和一个前馈网络（`BertIntermediate` + `BertOutput`）。前馈网络将隐藏维度先扩展到 `intermediate_size`（通常是 `hidden_size` 的 4 倍），经过 GELU 激活后再压缩回来。这种"先扩展再压缩"的 bottleneck 设计提供了更大的表达能力。

`BertEncoder` 则简单地将 `config.num_hidden_layers` 个 `BertLayer` 堆叠在一起，并支持通过 `output_hidden_states` 返回每一层的隐藏状态，通过 `output_attentions` 返回注意力权重——这些调试接口在分析模型行为时非常有用。

## 7.5 BertModel 与 BertPooler

`BertModel` 是最核心的类，组合了 `BertEmbeddings`、`BertEncoder` 和可选的 `BertPooler`。它继承自 `BertPreTrainedModel`，获得了权重加载、配置管理等能力。

`BertPooler` 的设计值得关注：它取 `[CLS]` token 对应的隐藏状态，通过一个全连接层和 Tanh 激活得到固定长度的句子表示。为什么用 Tanh 而不是其他激活函数？这是一个历史遗留设计——原始 BERT 预训练中的 NSP（Next Sentence Prediction）任务使用了 Tanh，后续的研究表明这个 pooler 对下游任务的帮助有限，但为了兼容性保留了下来。

## 7.6 任务头：从通用到专用

BERT 提供了丰富的任务头类：

- `BertForSequenceClassification`：在 pooled output 上加线性分类层
- `BertForTokenClassification`：在每个 token 的隐藏状态上加分类层
- `BertForQuestionAnswering`：预测答案的起始和结束位置
- `BertForMaskedLM`：预测被 mask 的 token

这些任务头的模式高度一致：内部持有一个 `BertModel` 实例，从其输出中取所需的表示，再经过任务特定的线性层得到 logits。这种设计让预训练模型和任务头解耦，同一个预训练权重可以适配多种下游任务。

## 7.7 为什么 BERT 是最佳参考实现

BERT 的代码之所以值得反复研读，是因为它展示了 Transformers 库的核心设计范式：config 驱动的模块化构建、自底向上的组件组合、统一的输入输出接口、以及预训练模型与任务头的分离。后续章节中我们会看到，GPT-2、LLaMA 等模型虽然在细节上有很大差异，但在架构组织上都遵循了 BERT 建立的这套范式。

## 本章小结

本章完整拆解了 BERT 在 Transformers 库中的实现。从三种嵌入的叠加，到多头自注意力的分头计算，再到层的堆叠和任务头的组合，每一个设计选择都有其背后的考量。BERT 的实现不仅是理解 encoder 架构的最佳入口，更是理解整个 Transformers 库设计哲学的基石。掌握了 BERT 的代码结构，读者将具备快速理解库中任何其他模型实现的能力。
