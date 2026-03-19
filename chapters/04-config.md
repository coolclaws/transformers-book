# 第 4 章 配置系统（PretrainedConfig）

> "Give me six hours to chop down a tree and I will spend the first four sharpening the axe."
> —— Abraham Lincoln
>
> 在构建模型之前，你必须先定义它的蓝图。Config 就是 Transformers 世界里的斧头——看似简单，却决定了一切后续工作的质量。

## 4.1 Config 的定位与职责

在 Transformers 的三元组（Config / Model / Tokenizer）中，Config 扮演着"蓝图"的角色。一个 Config 对象完整描述了模型的结构：有多少层、隐层维度多大、注意力头有几个、激活函数用哪种。模型类根据这份蓝图构建出对应的网络结构。

```python
# src/transformers/configuration_utils.py
class PretrainedConfig:
    model_type: str = ""
    is_composition: bool = False

    def __init__(self, **kwargs):
        # 通用属性
        self.output_hidden_states = kwargs.pop("output_hidden_states", False)
        self.output_attentions = kwargs.pop("output_attentions", False)
        self.use_cache = kwargs.pop("use_cache", True)
        self.return_dict = kwargs.pop("return_dict", True)
        # ...
```

为什么不直接将超参数作为模型构造函数的参数传入？因为超参数的数量太多了。以 BERT 为例，配置项多达二十余个。如果全部放在构造函数中，函数签名将极其臃肿，调用时也容易出错。更重要的是，Config 对象可以独立序列化——它能被保存为 `config.json` 文件，在不加载模型权重的情况下传输和复用。

从软件设计的角度看，Config 模式属于"参数对象"（Parameter Object）设计模式。它将一组相关的参数封装成一个对象，既简化了函数签名，又提供了参数验证和默认值管理的集中入口。在 Transformers 的语境中，Config 还承担了更多的职责：它是模型身份的标识符（通过 `model_type`），是模型结构的完整描述（足以从零重建网络），也是跨系统传输模型元信息的载体。

## 4.2 Config 的具体实现：以 BERT 为例

```python
# src/transformers/models/bert/configuration_bert.py
class BertConfig(PretrainedConfig):
    model_type = "bert"

    def __init__(
        self,
        vocab_size=30522,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        hidden_act="gelu",
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        max_position_embeddings=512,
        type_vocab_size=2,
        initializer_range=0.02,
        layer_norm_eps=1e-12,
        pad_token_id=0,
        **kwargs,
    ):
        super().__init__(pad_token_id=pad_token_id, **kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        # ...
```

几个关键设计点值得注意：

第一，所有参数都有默认值。这意味着 `BertConfig()` 无参调用就能生成一个 BERT-base 的标准配置。为什么这么设计？因为大多数用户使用标准预训练模型，默认值应该对应最常用的配置。

第二，`model_type = "bert"` 是类级别的字符串常量。这个字符串是 AutoConfig 路由的关键——`config.json` 中的 `"model_type": "bert"` 决定了反序列化时使用 `BertConfig` 类。

第三，`**kwargs` 被传递给父类。这使得用户可以在创建 Config 时传入 `output_hidden_states=True` 等通用控制参数，而子类无需显式声明它们。

## 4.3 config.json：Config 的持久化形态

当你从 Hub 下载一个模型时，`config.json` 长这样：

```json
{
  "architectures": ["BertForMaskedLM"],
  "model_type": "bert",
  "vocab_size": 30522,
  "hidden_size": 768,
  "num_hidden_layers": 12,
  "num_attention_heads": 12,
  "intermediate_size": 3072,
  "hidden_act": "gelu",
  "hidden_dropout_prob": 0.1,
  "attention_probs_dropout_prob": 0.1,
  "max_position_embeddings": 512,
  "type_vocab_size": 2,
  "initializer_range": 0.02,
  "layer_norm_eps": 1e-12,
  "pad_token_id": 0,
  "torch_dtype": "float32"
}
```

Config 的序列化与反序列化通过 `to_json_string` / `from_dict` 实现：

```python
# src/transformers/configuration_utils.py
def save_pretrained(self, save_directory):
    output_config_file = os.path.join(save_directory, "config.json")
    self.to_json_file(output_config_file)

@classmethod
def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
    config_dict, kwargs = cls.get_config_dict(pretrained_model_name_or_path, **kwargs)
    return cls.from_dict(config_dict, **kwargs)
```

为什么选择 JSON 而非 YAML 或 Protocol Buffers？JSON 是人类可读且无需额外依赖的格式。研究者经常需要手动查看或修改配置文件，JSON 在这方面比二进制格式友好得多。与 YAML 相比，JSON 的语法更加严格，不存在缩进敏感带来的歧义问题，也避免了 YAML 特有的安全漏洞（如隐式类型转换）。虽然 JSON 不支持注释，但 Config 的字段名通常已经足够自解释。

值得一提的是，`config.json` 中包含了一个特殊字段 `architectures`，它是一个字符串列表，记录了使用此配置训练的模型类名。这个字段虽然不影响模型结构的构建，但在 `AutoModel` 的路由中发挥着重要作用——它帮助系统判断应该实例化哪个具体的任务模型类。

## 4.4 model_type 注册与 AutoConfig 路由

`AutoConfig` 的魔法在于：给定一个 `config.json`，它能自动推断并返回正确的 Config 子类实例。这依赖于全局注册表：

```python
# src/transformers/models/auto/configuration_auto.py
CONFIG_MAPPING_NAMES = OrderedDict([
    ("bert", "BertConfig"),
    ("gpt2", "GPT2Config"),
    ("llama", "LlamaConfig"),
    # ...数百个映射
])
```

路由流程非常直接：

```python
# src/transformers/models/auto/configuration_auto.py
class AutoConfig:
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        config_dict, _ = PretrainedConfig.get_config_dict(pretrained_model_name_or_path)
        model_type = config_dict.get("model_type")
        config_class = CONFIG_MAPPING[model_type]  # 查表
        return config_class.from_dict(config_dict, **kwargs)
```

为什么不用 Python 的类注册装饰器模式？早期版本确实考虑过，但显式的有序字典映射表有两个优势：一是便于 CI 脚本检查一致性，二是映射关系一目了然，不需要在各个文件间跳转来追踪注册调用。这种"声明优于隐式"的风格贯穿整个 Transformers 代码库。在一个由数百人维护的项目中，显式声明减少了因对隐式行为理解不一致而产生的 bug。

## 4.5 属性访问模式

Config 使用 Python 原生的属性访问，而非字典式访问：

```python
config = BertConfig()
print(config.hidden_size)       # 768，属性访问
print(config.num_hidden_layers) # 12
```

模型内部直接通过 `self.config.xxx` 读取配置来构建网络层：

```python
# src/transformers/models/bert/modeling_bert.py
class BertSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.query = nn.Linear(config.hidden_size, config.hidden_size)
        self.key = nn.Linear(config.hidden_size, config.hidden_size)
        self.value = nn.Linear(config.hidden_size, config.hidden_size)
```

为什么 Config 驱动模型构建如此重要？因为它实现了"声明式"的模型定义——你通过修改 Config 中的数值就能创建不同规模的模型，而不需要修改任何模型代码。`BertConfig(hidden_size=1024, num_hidden_layers=24)` 就是 BERT-large，`BertConfig()` 就是 BERT-base。

## 4.6 Config 与构造函数参数的关系

一个常见的困惑是：什么时候该修改 Config，什么时候该传构造函数参数？

规则很清晰：**Config 存储模型结构的固有属性**（隐层维度、层数），它们在模型整个生命周期中不变，且需要持久化。**构造函数参数**则用于传入运行时依赖或一次性配置。

实际上，大多数 Transformers 模型的构造函数只接受一个参数——Config 本身：

```python
# src/transformers/models/bert/modeling_bert.py
class BertModel(BertPreTrainedModel):
    def __init__(self, config, add_pooling_layer=True):
        super().__init__(config)
        self.config = config
        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)
        # ...
```

`config` 被存储为 `self.config`，这是 `PreTrainedModel.__init__` 自动完成的，确保每个模型实例都能访问自己的配置。这个看似简单的设计实际上有深远的影响：它保证了模型在被序列化和反序列化后，配置信息始终与模型绑定在一起。无论模型经历了多少次保存和加载，`self.config` 永远是准确的。

## 4.7 动态属性与向后兼容

Config 还通过 `__getattr__` 提供了一定的动态属性能力，用于处理向后兼容：

```python
# src/transformers/configuration_utils.py
class PretrainedConfig:
    @property
    def num_labels(self):
        return len(self.id2label)

    @num_labels.setter
    def num_labels(self, num_labels):
        if not hasattr(self, "id2label") or len(self.id2label) != num_labels:
            self.id2label = {i: f"LABEL_{i}" for i in range(num_labels)}
            self.label2id = dict(zip(self.id2label.values(), self.id2label.keys()))
```

`num_labels` 被设计为 property 而非普通属性，因为它与 `id2label` 存在联动关系。这种设计避免了两个属性不一致的风险。

向后兼容性在 Transformers 的配置系统中占据重要地位。随着项目演进，某些配置字段可能被重命名或弃用。`PretrainedConfig` 通过在 `__init__` 中检测旧字段名并自动映射到新字段名的方式，确保使用旧版本保存的 `config.json` 在新版本中依然可以正确加载。这种不破坏已有生态的承诺，是 Transformers 能够在快速迭代的同时保持用户信任的关键。

## 本章小结

配置系统是 Transformers 架构的基石。`PretrainedConfig` 通过 JSON 序列化实现了配置的持久化与跨环境传输，通过 `model_type` 注册表支撑了 Auto 类的路由机制，通过属性访问模式实现了声明式的模型构建。一个 Config 对象完整描述了模型的"是什么"，而 Model 类定义了"怎么做"。这种数据与行为的分离，是整个库可扩展性的关键。
