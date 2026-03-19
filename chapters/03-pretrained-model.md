# 第 3 章 PreTrainedModel：模型基类设计

> "All models are wrong, but some are useful."
> —— George E. P. Box
>
> 在 Transformers 中，所有模型都继承自同一个基类。这个基类本身不能直接使用，但它定义了一切有用的通用行为。

## 3.1 继承层次

每个 Transformers 模型的继承链如下：

```
torch.nn.Module
    └── PreTrainedModel
            └── BertPreTrainedModel
                    ├── BertModel
                    ├── BertForSequenceClassification
                    └── BertForTokenClassification
```

`PreTrainedModel` 继承自 PyTorch 的 `nn.Module`，因此每个 Transformers 模型天然就是一个标准的 PyTorch 模块。你可以对它调用 `.parameters()`、`.to(device)`、`.state_dict()` 等所有 `nn.Module` 原生方法。

为什么不直接让 `BertModel` 继承 `nn.Module`？因为有大量通用逻辑需要在所有模型间共享：权重加载与保存、权重初始化、梯度检查点、权重绑定等。将这些逻辑上提到 `PreTrainedModel`，每个具体模型只需要关注自身的网络结构定义。

```python
# src/transformers/modeling_utils.py
class PreTrainedModel(nn.Module, ModuleUtilsMixin, GenerationMixin, PushToHubMixin):
    config_class = None        # 子类必须指定对应的 Config 类
    base_model_prefix = ""     # 基础模型在子模型中的属性名
    main_input_name = "input_ids"
    _no_split_modules = None   # 不可拆分到不同设备的模块列表
```

注意 `PreTrainedModel` 还混入了多个 Mixin 类。`GenerationMixin` 提供 `generate()` 方法用于文本生成；`PushToHubMixin` 提供推送到 Hub 的能力；`ModuleUtilsMixin` 提供参数计数、内存估算等实用方法。这种 Mixin 设计将不同维度的功能解耦到独立的类中，避免了单一基类过于膨胀的问题。

为什么选择 Mixin 而不是组合（Composition）模式？因为这些功能需要直接访问模型的内部状态（如 `self.parameters()`、`self.config`）。如果使用组合模式，每个辅助对象都需要持有模型引用，增加了不必要的间接层。Mixin 通过多重继承让这些方法成为模型自身的方法，调用方式最为自然。

## 3.2 模型中间层：XxxPreTrainedModel

在 `PreTrainedModel` 和最终模型之间，通常还有一个模型专属的中间基类：

```python
# src/transformers/models/bert/modeling_bert.py
class BertPreTrainedModel(PreTrainedModel):
    config_class = BertConfig
    base_model_prefix = "bert"
    supports_gradient_checkpointing = True

    def _init_weights(self, module):
        """BERT 专属的权重初始化策略"""
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
```

为什么需要这个中间层？因为同一家族的模型（如 `BertModel`、`BertForSequenceClassification`）共享相同的配置类、权重初始化策略和基础模型前缀，但这些属性因模型族而异。中间层避免了在每个任务模型中重复定义这些属性。

## 3.3 核心方法：from_pretrained

`from_pretrained` 是整个库中使用频率最高的方法，其完整流程将在第 6 章深入分析。这里先理解其在 `PreTrainedModel` 中的定位：

```python
# src/transformers/modeling_utils.py
@classmethod
def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
    """
    核心步骤：
    1. 加载配置 (config)
    2. 实例化模型 (cls(config))
    3. 加载预训练权重到模型中
    """
```

它被定义为类方法（`@classmethod`），因此可以通过 `BertModel.from_pretrained(...)` 直接调用，无需先创建实例。这是工厂模式的经典应用。

使用类方法作为工厂的设计还有一个微妙的优势：它支持继承链上的正确实例化。当你调用 `BertForSequenceClassification.from_pretrained(...)` 时，`cls` 参数自动绑定为 `BertForSequenceClassification`，因此创建的实例类型是正确的，无需额外的类型判断逻辑。

## 3.4 save_pretrained：序列化到磁盘

与 `from_pretrained` 对应的是保存方法：

```python
# src/transformers/modeling_utils.py
def save_pretrained(self, save_directory, **kwargs):
    """
    保存模型到目录：
    1. 保存 config.json
    2. 保存模型权重（pytorch_model.bin 或 model.safetensors）
    """
    self.config.save_pretrained(save_directory)
    state_dict = self.state_dict()
    safe_save_file(state_dict, os.path.join(save_directory, "model.safetensors"))
```

为什么 `save_pretrained` 同时保存 Config？因为模型权重离开配置就毫无意义——你无法仅从一堆张量恢复模型结构。将二者绑定保存，确保了后续加载时的自洽性。

## 3.5 权重初始化：init_weights 与 _init_weights

Transformers 的权重初始化采用两层设计：

```python
# src/transformers/modeling_utils.py
def init_weights(self):
    """对整个模型应用权重初始化"""
    self.apply(self._init_weights)  # 递归应用到所有子模块

def _init_weights(self, module):
    """由子类重写，定义具体的初始化策略"""
    pass  # 基类为空实现
```

`init_weights` 使用 PyTorch 的 `apply` 方法递归遍历模型的每个子模块，调用子类定义的 `_init_weights`。为什么分成两个方法？`init_weights` 控制"何时初始化"和"遍历策略"，`_init_weights` 控制"如何初始化某个具体模块"。这种模板方法模式让子类只需关注初始化逻辑本身。

## 3.6 权重绑定：tie_weights

许多语言模型会将输入 Embedding 层和输出 LM Head 的权重绑定（共享同一个张量），以减少参数量：

```python
# src/transformers/modeling_utils.py
def tie_weights(self):
    """绑定输入 Embedding 和输出层权重"""
    output_embeddings = self.get_output_embeddings()
    input_embeddings = self.get_input_embeddings()
    if output_embeddings is not None and input_embeddings is not None:
        output_embeddings.weight = input_embeddings.weight
```

为什么需要在基类中处理权重绑定？因为这种操作必须在 `from_pretrained` 加载权重后执行，且在 `save_pretrained` 时需要特殊处理（避免重复保存同一个张量）。放在基类中可以统一管理时序。

## 3.7 梯度检查点：用时间换空间

梯度检查点（gradient checkpointing）是训练大模型时的关键内存优化技术：

```python
# src/transformers/modeling_utils.py
def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
    """启用梯度检查点，前向传播不保存中间激活值，反向传播时重新计算"""
    self._set_gradient_checkpointing(enable=True)
```

启用后，Transformer 的每一层在前向传播时不再保存中间激活值，而是在反向传播时重新计算。这大约将显存占用减少 60%，代价是训练速度下降约 20%。

在实际训练中，梯度检查点往往是决定模型能否在给定硬件上训练的关键因素。一个 7B 参数的模型在没有梯度检查点的情况下可能需要 80GB 显存来存储激活值，而启用后可能降至 30GB 以内。`PreTrainedModel` 将这一功能集成到基类中，使得每个模型都可以通过一行代码启用，而不需要手动修改前向传播逻辑。模型内部通过 `_set_gradient_checkpointing` 方法将每一层的 Transformer block 包装进 `torch.utils.checkpoint.checkpoint` 调用中。

## 3.8 _keys_to_ignore：优雅处理权重不匹配

实际使用中，预训练权重与目标模型结构常常不完全对应。例如，用 `BertModel` 的权重初始化 `BertForSequenceClassification` 时，分类头的权重在预训练文件中不存在：

```python
# src/transformers/models/bert/modeling_bert.py
class BertForSequenceClassification(BertPreTrainedModel):
    _keys_to_ignore_on_load_missing = [r"classifier"]
```

`_keys_to_ignore_on_load_missing` 告诉 `from_pretrained`：如果这些 key 在预训练权重中缺失，不要报警告。类似地，`_keys_to_ignore_on_load_unexpected` 处理预训练权重中多余的 key。为什么用正则表达式匹配而非精确匹配？因为权重名称可能因前缀不同而变化，正则提供了更灵活的匹配能力。

## 本章小结

`PreTrainedModel` 是 Transformers 最核心的基类，它通过模板方法模式将通用逻辑（权重加载/保存、初始化、绑定、梯度检查点）与具体模型解耦。三层继承结构（`PreTrainedModel` → `XxxPreTrainedModel` → `XxxForTask`）在代码复用和灵活性之间取得了精确的平衡。每一层都有明确的职责边界：`PreTrainedModel` 处理所有模型共有的行为，中间层处理同一家族内共有的属性，最终模型类只定义自己独特的网络结构和前向传播逻辑。理解了这个基类的设计思路，你就掌握了阅读任何 Transformers 模型代码的钥匙，因为无论模型多么复杂，它的骨架都遵循同一个模式。
