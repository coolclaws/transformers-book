# 第 20 章 分布式训练支持

> "单兵作战的时代已经过去，大模型的训练是一场精心编排的集体行动。" —— 分布式训练不仅是技术选择，更是大模型时代的生存必需。

## 20.1 为什么需要分布式训练

当模型参数量超过单张 GPU 的显存容量，或者数据集规模使得单卡训练耗时不可接受时，分布式训练就成为必然选择。分布式训练的核心思路可以归纳为两大类：**数据并行**——每张卡上放完整模型，分摊数据；**模型并行**——将模型切分到多张卡上，共同处理同一份数据。

## 20.2 DataParallel vs DistributedDataParallel

PyTorch 提供了两种数据并行方案，Transformers 的 Trainer 对两者都有支持：

**DataParallel（DP）** 是最简单的方案，但存在严重的性能瓶颈：

```python
# 伪代码：DataParallel 的工作流程
# 1. 主 GPU 持有模型，每个 step 将模型复制到所有 GPU
# 2. 数据均分到各 GPU
# 3. 各 GPU 独立前向传播
# 4. 梯度汇聚到主 GPU，主 GPU 更新参数
```

DP 的问题在于主 GPU 成为通信瓶颈，且 GIL 限制了多线程效率。

**DistributedDataParallel（DDP）** 是生产环境的标准选择：

```python
# src/transformers/trainer.py
# Trainer 在检测到多 GPU 时自动使用 DDP
if self.args.parallel_mode == ParallelMode.DISTRIBUTED:
    model = nn.parallel.DistributedDataParallel(
        model,
        device_ids=[self.args.local_rank],
        find_unused_parameters=find_unused_parameters,
    )
```

DDP 使用多进程而非多线程，每个进程独立持有模型副本，通过 AllReduce 同步梯度。其关键优势是**梯度同步与反向传播重叠**——当一层的梯度计算完成后，立即开始该层的通信，不需要等全部梯度算完。

为什么 Trainer 默认选择 DDP？因为 DDP 的通信效率远高于 DP，且能线性扩展到数百张 GPU。

## 20.3 DeepSpeed 集成

DeepSpeed 的 ZeRO（Zero Redundancy Optimizer）技术通过分片策略消除数据并行中的内存冗余。ZeRO 分为三个阶段：

| 阶段 | 分片内容 | 显存节省 |
|------|---------|---------|
| ZeRO-1 | 优化器状态 | ~4x |
| ZeRO-2 | 优化器状态 + 梯度 | ~8x |
| ZeRO-3 | 优化器状态 + 梯度 + 参数 | ~N倍（N 为 GPU 数） |

在 Trainer 中启用 DeepSpeed 非常简便：

```python
# ds_config.json
{
    "zero_optimization": {
        "stage": 2,
        "offload_optimizer": {"device": "cpu"},
        "allgather_partitions": true,
        "allgather_bucket_size": 2e8
    },
    "fp16": {"enabled": true},
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto"
}
```

```bash
# 启动训练
deepspeed --num_gpus=4 train.py \
    --deepspeed ds_config.json \
    --per_device_train_batch_size 4
```

Trainer 内部通过 `deepspeed.initialize()` 来接管优化器和调度器的创建：

```python
# src/transformers/deepspeed.py
def deepspeed_init(trainer, num_training_steps):
    model, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=trainer.model,
        config=ds_config,
        model_parameters=model_parameters,
    )
    return model, optimizer, lr_scheduler
```

为什么 ZeRO-3 能如此大幅度地节省显存？因为在 ZeRO-3 中，每张 GPU 只持有 1/N 的参数分片，需要某层参数时通过 AllGather 临时收集，用完即释放。这是用通信开销换取显存容量的典型权衡。

## 20.4 FSDP（Fully Sharded Data Parallel）

PyTorch 原生的 FSDP 提供了类似 ZeRO-3 的能力，Trainer 同样支持：

```python
# 通过 TrainingArguments 配置 FSDP
training_args = TrainingArguments(
    fsdp="full_shard auto_wrap",
    fsdp_config={
        "fsdp_min_num_params": 1e6,
        "fsdp_transformer_layer_cls_to_wrap": "LlamaDecoderLayer",
    },
)
```

FSDP 的 `auto_wrap` 策略会自动按 Transformer 层粒度进行分片。`fsdp_transformer_layer_cls_to_wrap` 参数告诉 FSDP 以哪个类为边界进行包装，这直接影响了通信粒度和显存效率。

## 20.5 Accelerate 库：统一的抽象层

Accelerate 是 Hugging Face 开发的分布式训练抽象层，它在 Trainer 和底层分布式框架之间扮演桥梁角色：

```python
# src/transformers/trainer.py
from accelerate import Accelerator

class Trainer:
    def __init__(self, ...):
        self.accelerator = Accelerator(
            deepspeed_plugin=deepspeed_plugin,
            fsdp_plugin=fsdp_plugin,
            mixed_precision=mixed_precision,
        )
```

Accelerate 的价值在于**统一接口**：无论底层使用 DDP、FSDP 还是 DeepSpeed，上层代码（包括 Trainer）都不需要修改。它检测运行环境、处理设备放置、管理分布式状态，让 Trainer 可以专注于训练逻辑本身。

## 20.6 Trainer 如何检测分布式环境

Trainer 在初始化时通过一系列环境变量来判断当前运行模式：

```python
# src/transformers/training_args.py
@cached_property
def _setup_devices(self):
    if self.deepspeed:
        return  # DeepSpeed 自行管理设备
    if os.environ.get("LOCAL_RANK") is not None:
        # 分布式环境：torch.distributed 已初始化
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device("cuda", local_rank)
    elif torch.cuda.device_count() > 1:
        # 多 GPU 单机
        device = torch.device("cuda:0")
    ...
```

`LOCAL_RANK` 环境变量是分布式训练的标志性信号，由 `torchrun` 或 `deepspeed` 启动器自动设置。

## 20.7 模型并行与流水线并行

当模型大到单张 GPU 放不下时，需要模型并行：

- **张量并行（Tensor Parallelism）**：将单个层的权重矩阵切分到多张 GPU 上，需要在前向传播中进行 AllReduce 通信。Megatron-LM 是这方面的先驱。
- **流水线并行（Pipeline Parallelism）**：将模型按层分成多个阶段，每个阶段放在不同 GPU 上，通过 micro-batch 流水线来减少 GPU 空闲时间（bubble）。

Transformers 库本身主要通过 `device_map` 提供朴素的模型并行（下一章详述），更高级的张量并行和流水线并行通常依赖外部框架如 Megatron-LM 或 DeepSpeed 的 Pipeline Engine。

在实践中，最常见的组合是**数据并行 + ZeRO-3**（或 FSDP），它能在不修改模型代码的前提下支持大多数规模的训练任务。

## 本章小结

分布式训练是大模型时代的基础设施。DDP 通过多进程和梯度 AllReduce 实现高效数据并行；DeepSpeed ZeRO 和 FSDP 通过参数分片消除内存冗余；Accelerate 在这些方案之上提供统一抽象。Trainer 能自动检测环境并适配相应的分布式策略，使用户只需关注配置参数而非底层实现。理解数据并行、模型并行和流水线并行的适用场景和权衡，是设计大规模训练方案的基础。
