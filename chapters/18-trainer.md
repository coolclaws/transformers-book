# 第 18 章 训练工具（Trainer API）

> "好的抽象不是隐藏复杂性，而是让你在需要时能够轻松地深入细节。" —— Trainer 的设计哲学正是如此：一行代码即可训练，一个方法覆盖即可定制。

## 18.1 为什么需要 Trainer

深度学习的训练循环看似简单——前向传播、计算损失、反向传播、更新参数——但在实际工程中，一个完整的训练流程需要处理大量"周边事务"：梯度累积、混合精度、分布式同步、日志记录、检查点保存、早停策略、学习率调度……如果每个项目都手写这些逻辑，不仅重复劳动，还容易出错。

Trainer 的设计初衷就是**将训练循环中不变的部分固化，将可变的部分开放为钩子**。它不是一个黑盒，而是一个精心设计的骨架，允许用户在关键节点插入自定义逻辑。

## 18.2 TrainingArguments：训练的配置中心

所有训练超参数都集中在 `TrainingArguments` 中管理：

```python
# src/transformers/training_args.py
@dataclass
class TrainingArguments:
    output_dir: str
    learning_rate: float = 5e-5
    per_device_train_batch_size: int = 8
    num_train_epochs: float = 3.0
    fp16: bool = False
    gradient_accumulation_steps: int = 1
    logging_steps: int = 500
    save_steps: int = 500
    evaluation_strategy: str = "no"
    # ... 超过 100 个参数
```

为什么这么设计？将所有训练参数集中到一个 dataclass 中，带来了三个好处：第一，参数可以序列化为 JSON，便于实验复现；第二，IDE 能提供完整的自动补全；第三，参数之间的依赖关系（如 `fp16` 和 `bf16` 互斥）可以在 `__post_init__` 中统一校验。

## 18.3 Trainer 的核心训练循环

Trainer 的训练入口是 `train()` 方法，其内部核心逻辑精简后如下：

```python
# src/transformers/trainer.py
class Trainer:
    def train(self):
        model = self.model
        optimizer = self.create_optimizer()
        scheduler = self.create_scheduler(optimizer)

        for epoch in range(num_epochs):
            for step, inputs in enumerate(train_dataloader):
                loss = self.training_step(model, inputs)
                loss.backward()

                if (step + 1) % gradient_accumulation_steps == 0:
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
```

`training_step` 方法内部调用了 `compute_loss`，这是用户最常覆盖的方法：

```python
# src/transformers/trainer.py
def compute_loss(self, model, inputs, return_outputs=False):
    outputs = model(**inputs)
    loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
    return (loss, outputs) if return_outputs else loss
```

这种设计意味着：如果你的任务需要自定义损失函数（如对比学习损失、多任务加权损失），只需继承 Trainer 并覆盖 `compute_loss` 即可，无需重写整个训练循环。

## 18.4 评估步骤

评估流程通过 `evaluation_loop` 实现，它在每个评估周期收集所有预测结果后，调用 `compute_metrics` 函数计算指标：

```python
# 用户传入的 compute_metrics 函数
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=-1)
    return {"accuracy": (predictions == labels).mean()}

trainer = Trainer(
    model=model,
    compute_metrics=compute_metrics,
)
```

为什么不在每个 batch 中计算指标？因为许多指标（如 F1、BLEU）需要在全量预测上计算才有意义。Trainer 先收集所有预测和标签，再一次性计算。

## 18.5 Optimizer 与 Scheduler 的创建

Trainer 默认使用 AdamW 优化器，并且会自动对参数进行**权重衰减分组**：

```python
# src/transformers/trainer.py
def create_optimizer(self):
    decay_parameters = get_parameter_names(model, ALL_LAYERNORM_LAYERS)
    optimizer_grouped_parameters = [
        {"params": [p for n, p in model.named_parameters()
                    if n in decay_parameters], "weight_decay": self.args.weight_decay},
        {"params": [p for n, p in model.named_parameters()
                    if n not in decay_parameters], "weight_decay": 0.0},
    ]
    return AdamW(optimizer_grouped_parameters, lr=self.args.learning_rate)
```

LayerNorm 和 bias 参数不施加权重衰减，这是 Transformer 训练中广泛采用的最佳实践。Trainer 将这一经验内置，避免用户遗漏。

## 18.6 回调系统（TrainerCallback）

Trainer 的可扩展性很大程度上依赖于回调机制。`TrainerCallback` 定义了一系列钩子方法：

```python
# src/transformers/trainer_callback.py
class TrainerCallback:
    def on_train_begin(self, args, state, control, **kwargs): ...
    def on_step_end(self, args, state, control, **kwargs): ...
    def on_evaluate(self, args, state, control, **kwargs): ...
    def on_save(self, args, state, control, **kwargs): ...
    def on_log(self, args, state, control, **kwargs): ...
```

回调通过修改 `TrainerControl` 对象来影响训练流程，例如设置 `control.should_training_stop = True` 来触发早停。内置的 `EarlyStoppingCallback`、`TensorBoardCallback`、`WandbCallback` 都基于此机制实现。

这种设计的优势在于**正交性**：日志记录、检查点保存、早停策略彼此独立，可以自由组合，不会产生耦合。

## 18.7 日志记录与检查点

Trainer 的日志系统支持多种后端（TensorBoard、Weights & Biases、MLflow 等），通过 `report_to` 参数切换。检查点保存则遵循固定的目录结构：

```
output_dir/
├── checkpoint-500/
│   ├── pytorch_model.bin
│   ├── optimizer.pt
│   ├── scheduler.pt
│   ├── trainer_state.json
│   └── training_args.bin
├── checkpoint-1000/
└── ...
```

`trainer_state.json` 中记录了训练步数、最佳指标等状态信息，使得训练中断后可以精确恢复。`save_total_limit` 参数可以限制保留的检查点数量，避免磁盘溢出。

## 18.8 Trainer vs 手动训练循环

Trainer 并非万能。当你的训练逻辑非常特殊（如 GAN 的双判别器训练、强化学习中的多步交互），Trainer 的抽象反而会成为束缚。此时，使用 Accelerate 库编写手动训练循环是更好的选择。

一个合理的判断标准是：如果你的训练流程可以用"前向 -> 损失 -> 反向 -> 更新"的标准范式描述，Trainer 是首选；如果训练步骤之间有复杂的控制流依赖，手动循环更灵活。

## 本章小结

Trainer 是 Transformers 库中训练流程的核心抽象。TrainingArguments 集中管理超参数，`compute_loss` 开放损失函数定制，回调系统提供非侵入式的扩展点。理解 Trainer 的分层设计——固化不变部分、开放可变部分——是高效使用它的关键。当标准训练范式无法满足需求时，Accelerate 提供的手动循环是自然的退路。
