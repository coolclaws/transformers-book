# 第 6 章 模型权重加载与保存（from_pretrained）

> "The whole is greater than the sum of its parts."
> —— Aristotle
>
> 一堆浮点数本身毫无意义。只有当它们被正确地放置到正确的网络结构中，才能涌现出智能。`from_pretrained` 就是完成这个"放置"过程的核心方法。

## 6.1 from_pretrained 全流程概览

`from_pretrained` 是 Transformers 中最复杂的单个方法，在 `src/transformers/modeling_utils.py` 中的实现超过一千行。其核心流程可以分为五个阶段：

```
┌────────────────────────────────────────────────────┐
│ 1. 解析仓库路径（Resolve Repository）                │
│    本地路径 / Hub repo ID / 自定义 URL               │
├────────────────────────────────────────────────────┤
│ 2. 下载文件（Download Files）                        │
│    config.json + 权重文件（bin / safetensors）        │
├────────────────────────────────────────────────────┤
│ 3. 加载配置（Load Config）                           │
│    解析 config.json → 实例化 Config 对象              │
├────────────────────────────────────────────────────┤
│ 4. 实例化模型（Instantiate Model）                   │
│    用 Config 创建空模型（随机权重）                     │
├────────────────────────────────────────────────────┤
│ 5. 加载权重（Load State Dict）                       │
│    将预训练权重填入模型参数                             │
└────────────────────────────────────────────────────┘
```

让我们逐一深入。

## 6.2 阶段一：解析仓库路径

```python
# src/transformers/modeling_utils.py
@classmethod
def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
    # 支持三种输入形式：
    # 1. Hub 模型 ID: "bert-base-uncased"
    # 2. 本地目录: "/path/to/saved_model/"
    # 3. 包含权重文件的 URL（已弃用）
```

方法首先判断输入是本地路径还是 Hub 仓库标识。如果是 Hub 标识（如 `"bert-base-uncased"`），它会通过 `huggingface_hub` 库解析为完整的下载 URL。

为什么要同时支持本地路径和远程标识？因为使用场景差异巨大。研究者在训练时需要从本地加载检查点；部署时可能从私有 Hub 拉取；而快速实验时直接使用公开模型标识最方便。统一接口消除了用户在不同场景间切换的成本。

## 6.3 阶段二：下载文件

```python
# src/transformers/modeling_utils.py (简化)
# 确定权重文件名
if os.path.isfile(os.path.join(pretrained_model_name_or_path, SAFE_WEIGHTS_NAME)):
    # 优先使用 safetensors 格式
    resolved_archive_file = os.path.join(pretrained_model_name_or_path, "model.safetensors")
elif os.path.isfile(os.path.join(pretrained_model_name_or_path, WEIGHTS_NAME)):
    # 回退到 PyTorch bin 格式
    resolved_archive_file = os.path.join(pretrained_model_name_or_path, "pytorch_model.bin")
```

下载逻辑由 `huggingface_hub` 处理，支持缓存、断点续传和身份验证。文件下载后缓存在 `~/.cache/huggingface/hub/` 中，后续加载同一模型时直接读取缓存。缓存系统使用基于文件哈希的去重机制，即使同一个权重文件被多个模型引用，磁盘上也只存储一份。

这种缓存优先的策略对用户体验至关重要。在科研环境中，同一个预训练模型可能被数十个实验脚本反复加载，如果每次都从网络下载，不仅浪费带宽，更会严重拖慢实验迭代速度。

## 6.4 权重文件格式：bin vs safetensors

Transformers 支持两种权重文件格式：

**PyTorch bin 格式**（`pytorch_model.bin`）：使用 Python 的 `pickle` 序列化 `state_dict`。优点是与 PyTorch 生态完全兼容；缺点是 pickle 存在安全风险——恶意构造的 pickle 文件可以在反序列化时执行任意代码。

**safetensors 格式**（`model.safetensors`）：由 Hugging Face 开发的安全张量格式。它只存储张量的元数据（名称、形状、数据类型）和原始字节，不使用 pickle，因此不存在代码注入风险。此外，safetensors 支持内存映射（mmap），加载速度比 pickle 快数倍。

```python
# safetensors 加载
from safetensors.torch import load_file
state_dict = load_file("model.safetensors")  # 安全且快速

# pickle 加载
state_dict = torch.load("pytorch_model.bin", map_location="cpu")  # 存在安全风险
```

为什么 safetensors 成为了默认格式？安全性是首要原因。Hub 上的模型来自全球贡献者，无法保证所有模型文件都是良性的。safetensors 从格式层面消除了这一威胁。

## 6.5 分片检查点（Sharded Checkpoints）

大型模型的权重可能超过数十 GB，单个文件不便于下载和管理。Transformers 支持将权重分片为多个文件：

```
model-00001-of-00003.safetensors   # 分片 1
model-00002-of-00003.safetensors   # 分片 2
model-00003-of-00003.safetensors   # 分片 3
model.safetensors.index.json       # 索引文件
```

索引文件 `model.safetensors.index.json` 记录了每个参数名对应的分片文件：

```json
{
  "metadata": {"total_size": 26000000000},
  "weight_map": {
    "model.embed_tokens.weight": "model-00001-of-00003.safetensors",
    "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00003.safetensors",
    "model.layers.31.mlp.down_proj.weight": "model-00003-of-00003.safetensors",
    "lm_head.weight": "model-00003-of-00003.safetensors"
  }
}
```

`from_pretrained` 读取索引文件后，逐个加载分片并将参数填入模型。为什么不一次性加载所有分片？因为内存有限。逐分片加载允许在加载一个分片后立即释放其张量，避免同时持有完整权重的两份拷贝（文件中的和模型中的）。

## 6.6 阶段四：实例化模型

```python
# src/transformers/modeling_utils.py (简化)
config = AutoConfig.from_pretrained(pretrained_model_name_or_path)

# 在 "meta" 设备上创建空模型（不分配实际内存）
with init_empty_weights():
    model = cls(config)
```

当 `low_cpu_mem_usage=True` 时，模型首先在 PyTorch 的 `meta` 设备上创建。`meta` 设备上的张量只有形状和数据类型信息，不占用实际内存。这对于 70B 参数的大模型至关重要——你无法在 CPU 内存中同时容纳一个随机初始化的模型和即将加载的预训练权重。

```python
# src/transformers/modeling_utils.py
if low_cpu_mem_usage:
    # 在 meta 设备上创建模型（零内存占用）
    with torch.device("meta"):
        model = cls(config)
```

为什么默认不总是使用 `meta` 设备？因为对于小模型，常规创建方式更简单直接，且避免了 `meta` 设备带来的一些兼容性问题。

## 6.7 阶段五：加载权重

这是整个流程中最精细的部分：

```python
# src/transformers/modeling_utils.py (简化)
def _load_state_dict_into_model(model, state_dict, start_prefix=""):
    model_state_dict = model.state_dict()
    expected_keys = set(model_state_dict.keys())
    loaded_keys = set(state_dict.keys())

    missing_keys = expected_keys - loaded_keys     # 模型有但权重文件没有
    unexpected_keys = loaded_keys - expected_keys  # 权重文件有但模型没有

    # 逐参数赋值
    for key in loaded_keys & expected_keys:
        model_state_dict[key].copy_(state_dict[key])
```

加载过程会进行 key 匹配，并报告 missing keys 和 unexpected keys。这两类不匹配的处理策略不同：missing keys 通常意味着你正在对模型做迁移学习（如用 BERT 权重初始化一个分类模型，分类头权重缺失是预期行为）；unexpected keys 则可能意味着权重文件与模型结构不兼容。

这种宽容的加载策略是 Transformers 生态繁荣的重要原因之一。研究者经常需要将预训练模型的部分权重迁移到新的模型架构中，如果权重加载器对 key 不匹配采取严格拒绝的策略，这类实验将变得极为繁琐。通过区分 missing 和 unexpected 两种情况并分别处理，`from_pretrained` 在灵活性和安全性之间找到了最佳平衡点。

## 6.8 dtype 转换

`from_pretrained` 支持在加载时指定目标数据类型：

```python
# 以 float16 加载模型
model = AutoModel.from_pretrained("bert-base-uncased", torch_dtype=torch.float16)

# 以 bfloat16 加载
model = AutoModel.from_pretrained("llama-7b", torch_dtype=torch.bfloat16)
```

为什么需要 dtype 转换？因为许多模型以 float32 训练，但推理时使用 float16 或 bfloat16 足够精确，同时节省一半显存。在加载阶段就完成转换，比加载后再转换更节省内存峰值。

## 6.9 device_map：自动设备放置

对于超过单张 GPU 显存的大模型，`device_map` 参数实现了自动的模型并行：

```python
# 自动分配到可用的 GPU
model = AutoModel.from_pretrained("llama-70b", device_map="auto")

# 手动指定每一层的设备
model = AutoModel.from_pretrained("llama-70b", device_map={
    "model.embed_tokens": 0,
    "model.layers.0": 0,
    "model.layers.1": 0,
    "model.layers.2": 1,
    # ...
    "lm_head": 1,
})
```

当 `device_map="auto"` 时，Transformers 使用 `accelerate` 库的 `infer_auto_device_map` 函数，根据每层参数量和可用显存自动计算最优的设备分配方案。模型被分割后，层间通信通过自动插入的 `dispatch` hook 实现——当数据从 GPU 0 上的层流向 GPU 1 上的层时，hook 自动完成跨设备传输。

为什么在 `from_pretrained` 中处理设备放置，而非让用户手动 `.to(device)`？因为大模型根本无法一次性加载到单个设备上。`device_map` 使得加载过程中每个参数直接放到目标设备，避免了先加载到 CPU 再逐层迁移的内存峰值。

## 6.10 错误处理与诊断

`from_pretrained` 的错误处理非常注重可操作性。当出现 key 不匹配时，它不只是抛出异常，而是提供详细的诊断信息：

```python
# 典型的警告信息
"""
Some weights of BertForSequenceClassification were not initialized from the model checkpoint
at bert-base-uncased and are newly initialized: ['classifier.weight', 'classifier.bias']
You should probably TRAIN this model on a down-stream task.
"""
```

这条信息告诉用户：（1）哪些权重缺失了，（2）为什么缺失（模型结构与检查点不完全对应），（3）该怎么办（需要微调）。为什么要如此详细？因为权重加载是用户最容易犯错的环节，清晰的错误信息可以大幅减少社区提问量。

## 本章小结

`from_pretrained` 是 Transformers 中功能最密集的方法。它将路径解析、文件下载、配置加载、模型实例化、权重填充五个阶段无缝串联，同时处理了格式兼容（bin / safetensors）、分片加载、dtype 转换、设备放置等横切关注点。safetensors 格式的引入解决了安全性问题；`device_map` 和 `low_cpu_mem_usage` 使得加载超大模型成为可能；详细的错误诊断降低了用户的排错成本。理解了这个方法，你就理解了 Transformers 最核心的"从文件到可运行模型"的完整链路。
