# 第 19 章 PEFT 与 LoRA 集成

> "与其移动整座山，不如找到山中的关键支点。" —— LoRA 的哲学是：模型的知识更新并不需要修改所有参数，一个低秩子空间就足够了。

## 19.1 为什么参数高效微调如此重要

当模型规模达到数十亿参数时，全量微调面临两个严峻挑战：第一，显存不足——一个 7B 模型的全量微调至少需要数十 GB 显存来存储优化器状态；第二，存储成本——每个下游任务都保存一份完整模型副本，磁盘开销巨大。

参数高效微调（Parameter-Efficient Fine-Tuning, PEFT）的核心思想是：**冻结预训练模型的绝大部分参数，只训练少量新增或选定的参数**。这不仅大幅降低了显存和存储需求，还往往能达到接近全量微调的效果。

## 19.2 LoRA 的数学原理

LoRA（Low-Rank Adaptation）是目前最流行的 PEFT 方法。其核心思想出奇简洁：对于预训练权重矩阵 $W_0 \in \mathbb{R}^{d \times k}$，不直接修改它，而是添加一个低秩分解的增量：

$$W = W_0 + \Delta W = W_0 + BA$$

其中 $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$, 秩 $r \ll \min(d, k)$。

在前向传播中：

```python
# 概念性伪代码
def forward(self, x):
    # 原始路径（冻结）+ LoRA 路径（可训练）
    return F.linear(x, self.weight) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
```

为什么低秩就够了？研究表明，预训练模型在微调过程中的权重变化矩阵具有很低的内在秩（intrinsic rank）。换句话说，微调所需的"知识增量"本身就存在于一个低维子空间中，LoRA 只是显式地利用了这一结构。

## 19.3 PEFT 库与 Transformers 的集成

Hugging Face 的 PEFT 库提供了统一的接口来应用各种参数高效方法。核心流程只需三步：

```python
# 使用 PEFT 库
from peft import LoraConfig, get_peft_model, TaskType

# 第一步：定义 LoRA 配置
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,                          # 秩
    lora_alpha=32,                # 缩放因子
    lora_dropout=0.1,
    target_modules=["q_proj", "v_proj"],  # 目标模块
)

# 第二步：包装模型
model = get_peft_model(base_model, lora_config)

# 第三步：正常训练（只有 LoRA 参数会更新）
model.print_trainable_parameters()
# 输出: trainable params: 4,194,304 || all params: 6,742,609,920 || trainable%: 0.062%
```

`get_peft_model` 的内部逻辑值得深入了解：

```python
# peft/peft_model.py
def get_peft_model(model, peft_config):
    # 1. 冻结所有原始参数
    for param in model.parameters():
        param.requires_grad = False

    # 2. 找到目标模块并注入 LoRA 层
    # 3. 返回 PeftModel 包装器
    return PeftModel(model, peft_config)
```

## 19.4 target_modules 的选择策略

`target_modules` 决定了 LoRA 应用于哪些线性层。常见选择有：

- **仅 attention 的 query 和 value 投影**（`["q_proj", "v_proj"]`）：这是原始 LoRA 论文的推荐配置，效果与成本的平衡点。
- **所有线性层**（`target_modules="all-linear"`）：PEFT 库支持此快捷设置，会自动匹配所有 `nn.Linear` 模块。
- **包含 MLP 层**（`["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`）：在大语言模型微调中，覆盖 MLP 层通常能带来更好的效果。

为什么不默认应用到所有层？因为不同层对任务适配的贡献不同，选择性地应用 LoRA 既能减少可训练参数量，又能通过消融实验找到最优配置。

## 19.5 LoRA 的缩放机制

LoRA 引入了一个缩放因子 `scaling = lora_alpha / r`。这个设计有其深意：

```python
# peft/tuners/lora/layer.py
class LoraLayer:
    def __init__(self, r, lora_alpha):
        self.scaling = lora_alpha / r
        # A 使用 Kaiming 初始化，B 初始化为零
        nn.init.kaiming_uniform_(self.lora_A.weight)
        nn.init.zeros_(self.lora_B.weight)
```

$B$ 初始化为零矩阵确保了训练开始时 $\Delta W = 0$，即模型初始行为与预训练模型完全一致。`lora_alpha` 的作用是将缩放因子与秩 $r$ 解耦——当你调整 $r$ 进行实验时，保持 `lora_alpha` 不变可以减少需要同步调整学习率的麻烦。

## 19.6 merge_and_unload：推理优化

LoRA 在训练时引入了额外的计算路径，但在推理时可以将增量合并回原始权重，消除额外开销：

```python
# 合并 LoRA 权重到基础模型
merged_model = model.merge_and_unload()

# 合并后的模型与全量微调的模型在数学上等价
# W_merged = W_0 + B @ A * scaling
```

这是 LoRA 的一个关键优势：**训练时参数高效，推理时零额外开销**。合并后的模型可以直接用标准方式保存和部署，无需 PEFT 库的支持。

## 19.7 多 Adapter 管理与 Adapter Hub

PEFT 支持在同一个基础模型上加载多个 adapter，并在它们之间切换：

```python
# 加载多个 adapter
model.load_adapter("adapter_a", adapter_name="task_a")
model.load_adapter("adapter_b", adapter_name="task_b")

# 切换 adapter
model.set_adapter("task_a")
```

这意味着一个基础模型可以通过切换不同的 LoRA adapter 来服务多个任务，每个 adapter 只占用几十 MB 的存储空间。Hugging Face Hub 上已经有大量社区贡献的 adapter，用户可以直接下载使用。

这种"一个基座 + 多个轻量适配器"的范式，本质上是将模型的通用知识与任务特定知识解耦，是大模型时代的重要架构模式。

## 19.8 与 Trainer 的配合

PEFT 模型可以直接传入 Trainer 进行训练，无需任何特殊配置：

```python
trainer = Trainer(
    model=peft_model,
    args=training_args,
    train_dataset=dataset,
)
trainer.train()

# 保存时只保存 adapter 权重
trainer.save_model()  # 只保存几十 MB
```

Trainer 会自动识别 PeftModel，在保存检查点时只保存 adapter 权重而非完整模型，这大幅减少了磁盘占用和保存时间。

## 本章小结

PEFT 与 LoRA 代表了大模型时代微调的主流范式。LoRA 通过低秩分解巧妙地将可训练参数压缩到原始模型的不足 1%，同时保持接近全量微调的性能。PEFT 库的 `get_peft_model` 提供了无缝的模型包装，`merge_and_unload` 确保推理时零额外开销，多 adapter 管理则开启了"一个基座服务多任务"的高效部署模式。理解 LoRA 的数学原理和 PEFT 的集成机制，是在资源受限条件下进行有效微调的基础。
