# 第 15 章 量化支持（BitsAndBytes/GPTQ/AWQ）

> "不是模型太大了，而是数字太精确了。" —— Tim Dettmers

一个拥有 700 亿参数的大语言模型，以半精度浮点数存储需要大约 140GB 的显存。这远远超出了大多数硬件的承载能力。量化技术通过降低模型权重的数值精度，在几乎不损失模型能力的前提下，将显存占用减少数倍。Transformers 库深度集成了多种主流量化方案，让用户能够轻松地在有限硬件上运行大模型。本章将完整剖析量化支持的设计架构和各方案的实现原理。

## 15.1 为什么量化对大语言模型至关重要

大语言模型的推理瓶颈往往不在于计算能力而在于 **内存带宽**。现代 GPU 的浮点运算能力增长速度远远超过显存带宽的增长速度，这意味着推理过程中大部分时间花在等待权重从显存加载到计算单元上。将权重从 16 位浮点数量化到 4 位整数，理论上不仅能将显存占用减少四倍，还能将权重加载的吞吐量提升四倍，因为每次内存传输能携带四倍数量的参数。

从实际部署的角度看，量化带来的意义更加直接。一个 70B 的模型量化到 4 位后仅需约 35GB 显存，可以在单张消费级 GPU 上运行，或者在数据中心场景下用更少的 GPU 服务更多的并发请求。量化是让大模型从实验室走向生产环境的关键使能技术之一。

## 15.2 BitsAndBytesConfig 配置

BitsAndBytes 是目前最广泛使用的量化方案之一，因其零校准、即装即用的特点深受社区欢迎。它支持 8 位和 4 位两种量化精度：

```python
from transformers import BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b", quantization_config=quantization_config
)
```

这里有几个关键配置需要理解。`bnb_4bit_quant_type` 设置为 `"nf4"` 表示使用 NormalFloat4 量化类型。**为什么选择 NF4 而不是普通的均匀量化？** Tim Dettmers 的研究发现，预训练语言模型的权重分布近似服从正态分布。NF4 是一种信息论意义上最优的 4 位数据类型，它将量化级别按照正态分布的分位数均匀分布，使得在表示正态分布数据时信息损失最小。相比均匀量化，NF4 能够在同等位宽下保留更多的有效信息。

`bnb_4bit_compute_dtype` 指定了实际计算时使用的数据精度。虽然权重以 4 位存储，但计算时会临时反量化到 bfloat16 或 float16 进行矩阵乘法，确保计算精度不受影响。`bnb_4bit_use_double_quant` 启用双重量化——不仅量化权重本身，还量化用于量化的缩放常数，进一步压缩存储开销。

## 15.3 量化层替换机制

量化的核心操作发生在模型加载过程中。当 `from_pretrained` 检测到传入了 `quantization_config` 参数后，会在加载权重之前将模型中的标准 `nn.Linear` 层替换为量化版本：

```python
# src/transformers/integrations/bitsandbytes.py
def replace_with_bnb_linear(model, quantization_config):
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            new_module = bnb.nn.Linear4bit(
                module.in_features,
                module.out_features,
                bias=module.bias is not None,
                compute_dtype=quantization_config.bnb_4bit_compute_dtype,
                quant_type=quantization_config.bnb_4bit_quant_type,
            )
            setattr(model, name, new_module)
        else:
            replace_with_bnb_linear(module, quantization_config)
```

这个函数递归遍历整个模型的层级结构，将每一个 `nn.Linear` 模块替换为 `bnb.nn.Linear4bit`（或 8 位版本的 `Linear8bitLt`）。

**为什么一定要在加载权重之前而不是之后进行替换？** 这个顺序至关重要。如果先以半精度加载所有权重再进行量化，那么加载过程中需要分配完整的半精度显存空间，这完全违背了量化节省显存的初衷。先创建量化层的空壳结构，再配合 `device_map="auto"` 逐层加载和即时量化权重，就能将峰值显存控制在远低于完整模型大小的水平。这种"边加载边量化"的策略是让消费级硬件运行大模型的关键工程技巧。

## 15.4 Linear4bit 和 Linear8bitLt 的工作原理

`bnb.nn.Linear4bit` 在存储层面将权重压缩为 4 位格式，在计算层面则通过即时反量化恢复到高精度进行矩阵乘法：

```python
# bitsandbytes 库的简化逻辑
class Linear4bit(nn.Module):
    def forward(self, x):
        weight_deq = dequantize_4bit(self.weight, self.weight.quant_state)
        return F.linear(x, weight_deq, self.bias)
```

反量化过程使用经过优化的 CUDA 内核实现，开销很小。`quant_state` 中存储了量化时记录的缩放因子和零点等元信息，这些信息是正确反量化所必需的。

8 位量化方案 `Linear8bitLt` 使用的是 LLM.int8() 算法，它有一个非常巧妙的设计：混合精度异常值处理。研究发现，大语言模型的隐藏状态中会出现少量数值极大的异常值（outlier），这些异常值对模型输出的影响远大于普通数值。如果将它们强行量化到 8 位，会导致严重的精度损失。LLM.int8() 的解决方案是自动检测这些异常值通道，将它们保持在半精度进行计算，而其余绝大多数通道则安全地使用 INT8 矩阵乘法。这种混合精度策略在几乎不增加显存开销的情况下，有效避免了异常值带来的量化误差放大问题。

## 15.5 GPTQConfig 与校准量化

GPTQ 是一种基于校准数据的后训练量化方法。与 BitsAndBytes 的就近取整策略不同，GPTQ 通过最小化量化前后每一层输出的差异来确定最优的量化参数：

```python
from transformers import GPTQConfig

quantization_config = GPTQConfig(
    bits=4,
    dataset="c4",
    group_size=128,
    desc_act=True,
)
```

GPTQ 的校准过程需要一个具有代表性的数据集。算法将这些数据送入模型进行前向传播，收集每一层的输入激活值，然后利用这些信息计算 Hessian 矩阵（二阶梯度信息）。基于 Hessian 矩阵，GPTQ 能够识别哪些权重对输出影响更大，并在量化时给予它们更精确的处理。整个过程逐列进行，每量化一列都会对后续未量化的列进行补偿调整，以最小化整体量化误差。

```python
# src/transformers/quantizers/quantizer_gptq.py
class GptqHfQuantizer(HfQuantizer):
    def _process_model_before_weight_loading(self, model, **kwargs):
        # 将 Linear 替换为 QuantLinear
        ...

    def _process_model_after_weight_loading(self, model, **kwargs):
        # 加载已量化的权重（无需重新校准）
        ...
```

**为什么 GPTQ 需要校准数据而 BitsAndBytes 不需要？** 两种方案的量化策略根本不同。BitsAndBytes 对每个权重独立地进行就近取整，这个操作只依赖权重本身的数值，不需要任何外部信息。GPTQ 则利用校准数据提供的统计信息来做出更聪明的量化决策——它知道哪些权重在实际推理中更重要，因此能在同等位宽下实现更低的精度损失。代价是需要一个离线的校准步骤，通常耗时几十分钟到数小时不等。在实际应用中，用户往往下载社区已经量化好的模型权重，无需自己进行校准。

## 15.6 AWQConfig 与激活感知量化

AWQ（Activation-aware Weight Quantization）基于一个关键的观察：**并非所有权重通道对模型输出同等重要**。那些对应大激活值的权重通道对最终输出的影响远大于对应小激活值的通道。

```python
from transformers import AwqConfig

quantization_config = AwqConfig(
    bits=4,
    group_size=128,
    zero_point=True,
    version="gemm",
)
```

AWQ 的核心思路是对重要的权重通道乘以一个大于一的缩放因子，使其在量化时被映射到更宽的量化区间，从而保留更多的数值精度。量化完成后，对应的激活值会除以相同的缩放因子以保持数学等价性。这个方法巧妙地利用了等价变换来"保护"关键权重，且几乎不增加推理时的计算开销。相比 GPTQ 的逐列优化策略，AWQ 的量化速度更快，精度表现也相当出色。

## 15.7 统一的量化器接口

Transformers 通过一个统一的 `HfQuantizer` 抽象层来管理不同的量化方案，避免了在核心加载逻辑中出现大量的条件分支：

```python
# src/transformers/quantizers/auto.py
AUTO_QUANTIZER_MAPPING = {
    "bitsandbytes": BnbHfQuantizer,
    "gptq": GptqHfQuantizer,
    "awq": AwqHfQuantizer,
}

class AutoHfQuantizer:
    @classmethod
    def from_config(cls, quantization_config):
        quantizer_cls = AUTO_QUANTIZER_MAPPING[quantization_config.quant_method]
        return quantizer_cls(quantization_config)
```

每种量化方案的 `HfQuantizer` 子类需要实现两个核心生命周期方法：`_process_model_before_weight_loading` 负责在权重加载前完成层结构替换，`_process_model_after_weight_loading` 负责加载完成后的后处理工作（如权重格式转换、打包等）。这种插件化的设计使得新增量化方案只需要实现一个 `HfQuantizer` 子类并在映射表中注册，无需修改框架的任何核心代码。

## 15.8 推理时的反量化与计算

量化模型在推理时采用"低精度存储、高精度计算"的策略。权重以压缩格式保存在显存中，在每次前向传播时通过高效的 CUDA 内核临时反量化到计算精度（通常是 bfloat16 或 float16），完成矩阵乘法后立即丢弃反量化的中间结果。不同方案的反量化实现各有优化：BitsAndBytes 使用独立的反量化内核；GPTQ 和 AWQ 则将反量化操作与矩阵乘法融合到同一个 CUDA 内核中，避免了额外的显存读写开销。

这种"存储用低精度、计算用高精度"的方式在显存节省和精度保持之间取得了出色的平衡。实测表明，4 位量化模型在大多数基准测试上的表现与原始半精度模型非常接近，而显存占用仅为后者的四分之一。

## 本章小结

量化是让大语言模型在有限硬件上可用的核心使能技术。Transformers 通过统一的 `quantization_config` 接口和 `HfQuantizer` 插件体系，优雅地集成了 BitsAndBytes、GPTQ 和 AWQ 三种主流量化方案。BitsAndBytes 的优势在于零校准、即装即用，适合快速原型开发和个人使用场景；GPTQ 通过利用 Hessian 信息实现了更精确的量化，适合追求最优精度的生产部署；AWQ 通过激活感知的等价缩放保护关键权重通道，在量化速度和精度之间取得了极好的平衡。三种方案都遵循 **先替换层结构、再逐层加载量化权重** 的流程，配合 `device_map="auto"` 实现了低峰值显存的模型加载。理解量化技术的实现原理，对于在实际生产环境中高效部署大语言模型至关重要。
