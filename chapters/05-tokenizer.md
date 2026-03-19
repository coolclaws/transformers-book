# 第 5 章 Tokenizer 架构（PreTrainedTokenizer）

> "Between the idea and the reality, between the motion and the act, falls the shadow."
> —— T.S. Eliot
>
> 在模型的理想世界与原始文本的现实之间，Tokenizer 就是那道桥梁。

## 5.1 为什么 Tokenizer 如此重要

模型无法直接理解文本。"Hello world" 对模型而言毫无意义，它需要的是 `[101, 7592, 2088, 102]` 这样的整数序列。Tokenizer 的职责就是在人类语言和模型语言之间做翻译。

看似简单的翻译过程，实际上暗藏复杂性：不同模型使用不同的分词算法（BPE、WordPiece、SentencePiece）；需要正确处理特殊标记（`[CLS]`、`[SEP]`、`<s>`）；还要处理变长输入的填充（padding）和截断（truncation）。Transformers 的 Tokenizer 架构就是为了统一管理这些复杂性。

## 5.2 双轨制：Python 与 Rust

Transformers 为 Tokenizer 提供了两种实现：

```python
# 纯 Python 实现
# src/transformers/tokenization_utils.py
class PreTrainedTokenizer(PreTrainedTokenizerBase):
    """纯 Python 实现，易于调试和修改"""

# Rust 加速实现
# src/transformers/tokenization_utils_fast.py
class PreTrainedTokenizerFast(PreTrainedTokenizerBase):
    """基于 HuggingFace tokenizers (Rust) 库的快速实现"""
```

具体到模型层面：

```python
# src/transformers/models/bert/tokenization_bert.py
class BertTokenizer(PreTrainedTokenizer):
    """纯 Python 的 BERT Tokenizer"""

# src/transformers/models/bert/tokenization_bert_fast.py
class BertTokenizerFast(PreTrainedTokenizerFast):
    """Rust 加速的 BERT Tokenizer"""
```

为什么要维护两套实现？这是历史演进与工程权衡的结果。纯 Python 版本出现在前，代码可读性好，方便研究者理解和修改分词逻辑。Rust 版本（基于 `tokenizers` 库）出现在后，分词速度提升 10-100 倍，适合生产环境。二者共享同一个基类 `PreTrainedTokenizerBase`，保证了接口一致。

这种双轨制的设计体现了 Transformers 对不同用户群体的关注。研究者在开发新的分词策略时，需要逐步调试分词逻辑，纯 Python 实现允许他们在任意位置打断点。而在生产部署中，数据预处理往往是性能瓶颈，Rust 实现可以充分利用多核 CPU 进行并行分词。用户可以在开发阶段使用 Python 版本，在部署时无缝切换到 Fast 版本，因为两者的输出完全一致。

## 5.3 分词流水线（Tokenization Pipeline）

一段文本从输入到变成 token ID，经历四个阶段：

```
"Hello, World!"
    │
    ▼ Normalization（标准化）
"hello, world!"     ← 小写化、Unicode 规范化
    │
    ▼ Pre-tokenization（预分词）
["hello,", "world!"] ← 按空格等规则初步拆分
    │
    ▼ Model（分词模型）
["hello", ",", "world", "!"] ← BPE / WordPiece / Unigram
    │
    ▼ Post-processing（后处理）
["[CLS]", "hello", ",", "world", "!", "[SEP]"] ← 添加特殊标记
    │
    ▼ 转换为 ID
[101, 7592, 1010, 2088, 999, 102]
```

在 Rust `PreTrainedTokenizerFast` 中，这四个阶段由 `tokenizers` 库的对应组件处理，每个阶段都可以独立配置。在纯 Python 的 `PreTrainedTokenizer` 中，这些逻辑被编写在 `tokenize()` 和 `_tokenize()` 方法中。

为什么要拆分成四个阶段？因为不同模型可能在某个阶段有差异但在其他阶段相同。例如，BERT 和 RoBERTa 使用不同的分词模型（WordPiece vs BPE），但它们的 normalization 和 post-processing 逻辑可以复用。流水线设计实现了阶段级别的组合复用。

## 5.4 __call__ 方法：统一入口

用户最常接触的是 Tokenizer 的 `__call__` 方法：

```python
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
encoded = tokenizer("Hello world", padding=True, truncation=True, return_tensors="pt")
# 返回: {"input_ids": tensor(...), "attention_mask": tensor(...), "token_type_ids": tensor(...)}
```

`__call__` 定义在基类 `PreTrainedTokenizerBase` 中，它是一个功能极其丰富的统一入口：

```python
# src/transformers/tokenization_utils_base.py
class PreTrainedTokenizerBase:
    def __call__(
        self,
        text,
        text_pair=None,
        add_special_tokens=True,
        padding=False,
        truncation=False,
        max_length=None,
        return_tensors=None,
        # ...更多参数
    ) -> BatchEncoding:
```

它支持单条文本、文本对、批量文本等多种输入形式，并统一返回 `BatchEncoding` 对象。`BatchEncoding` 继承自 Python 字典，同时支持属性访问和张量索引。

为什么要把如此多的功能塞进一个 `__call__`？因为 Transformers 的设计哲学是"简单的事情简单做"。对于 90% 的使用场景，用户只需要一行调用就能完成全部预处理。当然，对于需要精细控制的高级用户，`tokenize()`、`encode()`、`encode_plus()` 等更底层的方法依然可用。`__call__` 实际上是对这些底层方法的编排和封装，它根据输入类型（单条文本、文本对、批量文本）自动分发到不同的内部处理路径。

## 5.5 填充与截断策略

处理批量输入时，不同文本长度不同，需要对齐：

```python
# 填充策略
tokenizer(texts, padding="max_length", max_length=128)  # 填充到固定长度
tokenizer(texts, padding="longest")                       # 填充到批次中最长的长度
tokenizer(texts, padding=True)                            # 等同于 "longest"

# 截断策略
tokenizer(texts, truncation=True, max_length=512)         # 超过 512 截断
```

填充使用 `pad_token_id`，并生成 `attention_mask` 来标记哪些位置是真实 token、哪些是填充。为什么 `attention_mask` 如此重要？因为 Transformer 的 self-attention 会计算所有位置间的注意力，如果不用 mask 遮蔽填充位置，模型就会把填充 token 当作有意义的输入，导致结果偏差。

## 5.6 encode 与 decode

`encode` 和 `decode` 是一对互逆操作：

```python
# 编码：文本 → ID
ids = tokenizer.encode("Hello world")  # [101, 7592, 2088, 102]

# 解码：ID → 文本
text = tokenizer.decode([101, 7592, 2088, 102])  # "[CLS] hello world [SEP]"
text = tokenizer.decode([101, 7592, 2088, 102], skip_special_tokens=True)  # "hello world"
```

`encode` 内部调用 `tokenize()` 得到 token 列表，再通过 `convert_tokens_to_ids()` 查词表转换。`decode` 则反向操作，先查表得到 token 字符串，再拼接还原。

## 5.7 特殊标记管理

不同模型使用不同的特殊标记：

| 模型 | 开始标记 | 分隔标记 | 填充标记 |
|------|---------|---------|---------|
| BERT | `[CLS]` | `[SEP]` | `[PAD]` |
| GPT-2 | `<|endoftext|>` | - | `<|endoftext|>` |
| LLaMA | `<s>` | `</s>` | - |

`PreTrainedTokenizerBase` 通过一组标准属性统一管理：

```python
# src/transformers/tokenization_utils_base.py
class SpecialTokensMixin:
    bos_token: str    # 序列开始
    eos_token: str    # 序列结束
    unk_token: str    # 未知 token
    sep_token: str    # 分隔符
    pad_token: str    # 填充
    cls_token: str    # 分类标记
    mask_token: str   # 掩码标记（MLM 任务）
```

为什么要在基类中统一定义这些属性？因为下游代码（如数据预处理流水线）需要以模型无关的方式获取特殊标记。写 `tokenizer.pad_token_id` 比写 `tokenizer.convert_tokens_to_ids("[PAD]")` 更通用，也更安全。

## 5.8 词表管理

Tokenizer 的核心资产是词表（vocabulary）。不同的分词算法对应不同的词表文件格式：

```python
# src/transformers/models/bert/tokenization_bert.py
class BertTokenizer(PreTrainedTokenizer):
    vocab_files_names = {"vocab_file": "vocab.txt"}  # WordPiece 词表

# src/transformers/models/gpt2/tokenization_gpt2.py
class GPT2Tokenizer(PreTrainedTokenizer):
    vocab_files_names = {
        "vocab_file": "vocab.json",   # BPE 词表
        "merges_file": "merges.txt",  # BPE 合并规则
    }
```

`save_pretrained` 和 `from_pretrained` 会自动处理这些词表文件的保存与加载。`vocab_files_names` 属性声明了需要哪些文件，这是一个简洁的声明式接口——子类只需说"我需要什么"，基类负责"怎么获取"。

## 5.9 Rust tokenizers 集成架构

`PreTrainedTokenizerFast` 是对 Rust `tokenizers` 库的 Python 封装：

```python
# src/transformers/tokenization_utils_fast.py
class PreTrainedTokenizerFast(PreTrainedTokenizerBase):
    def __init__(self, *args, **kwargs):
        tokenizer_object = kwargs.pop("tokenizer_object", None)
        # 内部持有一个 Rust tokenizer 实例
        self._tokenizer = tokenizer_object  # tokenizers.Tokenizer

    def _batch_encode_plus(self, batch_text_or_text_pairs, **kwargs):
        # 调用 Rust 实现，批量编码
        encodings = self._tokenizer.encode_batch(batch_text_or_text_pairs)
```

Rust 实现的性能优势来源于：无 GIL 限制的真正并行处理、零拷贝内存管理、以及 Rust 编译器的极致优化。在大批量处理场景下，Fast 版本比 Python 版本快 20-100 倍。

从架构角度看，`PreTrainedTokenizerFast` 的设计是一个经典的适配器模式（Adapter Pattern）应用。Rust `tokenizers` 库有自己完整的 API 体系，与 Transformers 的接口并不完全匹配。`PreTrainedTokenizerFast` 充当了二者之间的适配层：对外暴露 Transformers 标准接口（`__call__`、`encode`、`decode`），对内委托给 Rust 实例完成实际工作。这种设计使得 Rust 库可以独立演进，而 Transformers 用户完全不需要感知底层实现的变化。

另一个值得关注的细节是 `tokenizer.json` 文件。Fast 版本的 Tokenizer 可以将完整的分词器配置（包括词表、合并规则、标准化器、预分词器等所有组件）序列化为一个 JSON 文件。这个文件可以被 Rust `tokenizers` 库直接加载，实现了跨语言的分词器可移植性。

## 本章小结

Tokenizer 是连接原始文本和模型数字世界的桥梁。Transformers 通过双轨制（Python / Rust）平衡了可读性与性能，通过四阶段流水线实现了分词逻辑的模块化组合，通过 `__call__` 统一入口简化了用户体验。特殊标记和词表的标准化管理使得上层代码可以以模型无关的方式处理文本。理解了 Tokenizer 的架构，你就掌握了数据进入模型前的最后一道处理环节。
