# 第 21 章 设备管理（device_map/accelerate）

> "大模型的第一个挑战不是如何训练，而是如何放得下。" —— 当模型参数超过单张 GPU 的显存，设备管理就从锦上添花变成了刚需。

## 21.1 问题的本质

一个 70B 参数的模型，仅权重就需要约 140 GB 显存（FP16 精度）。即使是最高端的单张 GPU（80 GB），也远远不够。在全量微调场景下，还需要额外的优化器状态和梯度存储，显存需求会翻数倍。

传统做法是使用分布式训练框架进行模型并行，但这对推理场景来说过于重量级。`device_map` 机制提供了一种更轻量的方案：**将模型的不同层自动分配到不同设备（多 GPU、CPU、甚至磁盘），无需修改模型代码**。

## 21.2 device_map="auto" 的魔法

使用 `device_map` 加载大模型只需一行代码：

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b-hf",
    device_map="auto",
    torch_dtype=torch.float16,
)
```

`"auto"` 背后的逻辑是 Accelerate 库的 `infer_auto_device_map` 函数：

```python
# accelerate/utils/modeling.py
def infer_auto_device_map(
    model,
    max_memory: Dict[Union[int, str], Union[int, str]] = None,
    no_split_module_classes: List[str] = None,
    dtype=None,
):
    # 1. 计算每个模块的参数大小
    module_sizes = compute_module_sizes(model, dtype=dtype)

    # 2. 按顺序将模块分配到设备，直到当前设备满
    device_map = {}
    current_device = 0
    current_memory_used = 0

    for module_name, module_size in module_sizes.items():
        if current_memory_used + module_size > max_memory[current_device]:
            current_device += 1  # 切换到下一个设备
        device_map[module_name] = current_device
        current_memory_used += module_size

    return device_map
```

为什么是"按顺序分配"？因为 Transformer 模型的层是顺序执行的，相邻层放在同一设备上可以最小化跨设备通信。`no_split_module_classes` 参数确保某些模块（如 `LlamaDecoderLayer`）不会被拆分到两个设备上，保持计算的原子性。

## 21.3 max_memory 参数

用户可以精确控制每个设备的可用显存：

```python
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b-hf",
    device_map="auto",
    max_memory={0: "24GiB", 1: "24GiB", "cpu": "64GiB"},
)
```

这在多用户共享 GPU 服务器上尤其有用——你不需要独占整张 GPU，可以只声明一部分显存，让 `device_map` 在约束范围内做最优分配。

`max_memory` 的默认值会自动检测各 GPU 的可用显存，并预留一定的安全边距（通常预留 1-2 GB 给 PyTorch 的内部开销和 CUDA 上下文）。

## 21.4 dispatch_model：运行时的设备调度

`device_map` 只解决了"模型放在哪里"的问题。实际推理时，还需要确保数据在正确的设备上流动。这就是 `dispatch_model` 的职责：

```python
# accelerate/big_modeling.py
def dispatch_model(model, device_map, offload_dir=None):
    for module_name, device in device_map.items():
        module = get_module(model, module_name)
        if device == "cpu":
            # CPU offload: 添加 hook 在前向传播时临时加载到 GPU
            add_hook_to_module(module, AlignDevicesHook(
                execution_device=torch.device("cuda:0"),
                offload=True,
            ))
        elif device == "disk":
            # 磁盘 offload: 从磁盘加载到 CPU 再到 GPU
            add_hook_to_module(module, AlignDevicesHook(
                execution_device=torch.device("cuda:0"),
                offload=True,
                offload_dir=offload_dir,
            ))
        else:
            module.to(torch.device(f"cuda:{device}"))
```

关键机制是 **hook**：对于 offload 到 CPU 或磁盘的模块，Accelerate 会注册前向传播 hook，在需要执行该模块时将其权重临时加载到 GPU，执行完毕后再卸载回去。这是一种"按需加载"的策略，以时间换空间。

## 21.5 CPU 和磁盘 Offload

当 GPU 显存和 CPU 内存都不够时，可以将部分权重卸载到磁盘：

```python
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b-hf",
    device_map="auto",
    offload_folder="./offload",
    offload_state_dict=True,
)
```

`offload_folder` 指定了磁盘卸载的目录。权重以 numpy 的 `memmap` 格式存储，可以高效地按需读取。`offload_state_dict` 参数控制加载过程中是否使用磁盘缓冲来减少内存峰值。

offload 的性能层级非常清晰：**GPU >> CPU >> Disk**。磁盘 offload 的推理速度会比全 GPU 方案慢一到两个数量级，但它让"在消费级硬件上运行超大模型"成为可能。

## 21.6 device_map 的几种形式

`device_map` 参数支持多种输入形式：

```python
# 1. 自动分配
device_map = "auto"

# 2. 全部放单卡
device_map = "cuda:0"

# 3. 顺序填充（不使用 CPU offload）
device_map = "sequential"

# 4. 均衡分配到所有 GPU
device_map = "balanced"

# 5. 手动指定每个模块的设备
device_map = {
    "model.embed_tokens": 0,
    "model.layers.0": 0,
    "model.layers.1": 0,
    "model.layers.2": 1,
    # ...
    "model.norm": 1,
    "lm_head": 1,
}
```

`"balanced"` 和 `"sequential"` 的区别在于：`balanced` 尽量让各 GPU 负载均衡，而 `sequential` 优先填满前面的 GPU。在推理场景中，`balanced` 通常更优，因为各 GPU 的计算负载更均匀。

## 21.7 与 from_pretrained 的集成

`device_map` 的深度集成体现在 `from_pretrained` 的加载流程中：

```python
# src/transformers/modeling_utils.py
class PreTrainedModel:
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        device_map = kwargs.get("device_map", None)

        if device_map is not None:
            # 1. 先在 meta 设备上创建模型骨架（不分配实际内存）
            with init_empty_weights():
                model = cls(config)

            # 2. 推断设备映射
            device_map = infer_auto_device_map(model, max_memory=max_memory)

            # 3. 从检查点加载权重，直接放到目标设备
            load_checkpoint_and_dispatch(
                model, checkpoint, device_map=device_map
            )
```

使用 `meta` 设备创建模型骨架是一个精妙的优化：它避免了先在 CPU 上分配完整内存再转移到 GPU 的过程，从而将内存峰值从"2x 模型大小"降低到"1x 模型大小"。

## 21.8 为什么设备管理对大模型至关重要

设备管理机制的出现，本质上反映了一个趋势：**模型增长的速度远超硬件升级的速度**。在这种不对称的发展中，软件层面的智能调度成为弥合差距的关键手段。

`device_map` 机制让研究者可以在有限的硬件上实验远超其显存容量的模型，这对推动大模型的民主化具有重要意义。它不是一个性能最优的方案（分布式训练框架在这方面做得更好），但它是一个**可达性最优的方案**——降低了使用大模型的硬件门槛。

## 本章小结

`device_map` 机制通过 Accelerate 库的 `infer_auto_device_map` 自动将模型层分配到多个设备上，`dispatch_model` 通过 hook 机制实现运行时的按需加载。CPU 和磁盘 offload 进一步扩展了可用的"显存"边界。`from_pretrained` 中的 meta 设备初始化优化了加载时的内存峰值。这套机制虽然以推理速度为代价，但使得在消费级硬件上运行超大模型成为可能，是大模型可达性的重要基石。
