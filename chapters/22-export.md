# 第 22 章 模型导出（ONNX/TorchScript）

> "训练是科学，部署是工程。模型导出是连接两个世界的桥梁。" —— 一个模型如果不能高效部署，它的研究价值就只完成了一半。

## 22.1 为什么需要模型导出

PyTorch 模型以 Python 对象的形式存在，推理时依赖 Python 解释器和 PyTorch 运行时。这在研究环境中没有问题，但在生产部署中会带来几个挑战：

- **性能**：Python 的 GIL 和动态特性限制了推理吞吐量。
- **可移植性**：部署环境可能不支持 Python 或 PyTorch（如移动端、嵌入式设备、浏览器）。
- **优化空间**：专用推理引擎（如 ONNX Runtime、TensorRT）可以进行图级优化（算子融合、常量折叠等），但需要静态计算图作为输入。

模型导出的目标就是将 PyTorch 的动态模型转换为静态的、可优化的中间表示。

## 22.2 ONNX 导出：通过 Optimum 库

ONNX（Open Neural Network Exchange）是目前最通用的模型交换格式。Hugging Face 的 Optimum 库提供了针对 Transformers 模型的 ONNX 导出工具：

```python
# 使用 Optimum 导出 ONNX
from optimum.exporters.onnx import main_export

main_export(
    model_name_or_path="bert-base-uncased",
    output="./onnx_model/",
    task="text-classification",
    opset=14,
)
```

也可以通过命令行导出：

```bash
optimum-cli export onnx \
    --model bert-base-uncased \
    --task text-classification \
    ./onnx_model/
```

## 22.3 OnnxConfig：导出配置的核心

每个模型架构都需要定义一个 `OnnxConfig`，它描述了模型的输入输出规格：

```python
# optimum/exporters/onnx/model_configs.py
class BertOnnxConfig(TextEncoderOnnxConfig):
    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "token_type_ids": {0: "batch_size", 1: "sequence_length"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "logits": {0: "batch_size", 1: "sequence_length"},
        }
```

这里的字典值定义了**动态轴（dynamic axes）**——即哪些维度在推理时可以变化。`{0: "batch_size", 1: "sequence_length"}` 表示第 0 维（batch）和第 1 维（序列长度）是动态的，导出的 ONNX 模型可以接受任意大小的输入。

为什么需要动态轴？如果不指定，ONNX 会将导出时使用的 dummy input 尺寸固化为静态维度，导致模型只能处理固定大小的输入，这在实际部署中几乎不可接受。

## 22.4 Dummy Inputs 生成

导出过程需要一组虚拟输入来跟踪（trace）模型的计算图：

```python
# optimum/exporters/onnx/config.py
class OnnxConfig:
    def generate_dummy_inputs(self, framework="pt"):
        batch_size = 2
        sequence_length = 16
        return {
            "input_ids": torch.randint(0, self.vocab_size, (batch_size, sequence_length)),
            "attention_mask": torch.ones(batch_size, sequence_length, dtype=torch.int64),
        }
```

dummy inputs 的尺寸并不影响最终导出模型的能力（因为有动态轴），但它们决定了 trace 过程中执行的代码路径。这意味着如果模型中有条件分支（如 `if input_ids is not None`），只有 dummy input 触发的分支会被捕获。这是 trace-based 导出方法的根本限制。

## 22.5 Opset Version

ONNX 的 opset version 定义了支持的算子集合。不同版本新增了不同的算子支持：

```python
# 指定 opset 版本
main_export(
    model_name_or_path="bert-base-uncased",
    output="./onnx_model/",
    opset=14,  # 推荐 >= 13
)
```

选择 opset 版本需要权衡：更高的版本支持更多算子（减少算子分解的需要），但可能降低与旧版推理引擎的兼容性。一般建议使用 opset 13 或 14，这是大多数推理引擎良好支持的版本范围。

## 22.6 TorchScript 导出

TorchScript 是 PyTorch 自带的模型序列化格式，有两种导出方式：

```python
# 方式一：torch.jit.trace（基于跟踪）
dummy_input = tokenizer("Hello world", return_tensors="pt")
traced_model = torch.jit.trace(
    model,
    example_inputs=(dummy_input["input_ids"], dummy_input["attention_mask"]),
)
traced_model.save("model_traced.pt")

# 方式二：torch.jit.script（基于脚本化）
# Transformers 模型通常不支持 script，因为代码中大量使用了 Python 动态特性
```

`torch.jit.trace` 通过实际执行模型来记录算子调用序列，其局限与 ONNX 导出类似：无法捕获数据依赖的控制流。Transformers 库在部分模型中添加了 `torchscript=True` 配置选项来调整模型代码使其对 trace 更友好：

```python
# src/transformers/models/bert/configuration_bert.py
class BertConfig(PretrainedConfig):
    def __init__(self, ..., torchscript=False, ...):
        self.torchscript = torchscript
```

启用此选项后，模型会避免返回 Python 字典（TorchScript 对字典支持有限），改为返回元组。

## 22.7 导出的验证

导出后需要验证 ONNX 模型的数值正确性：

```python
import onnxruntime as ort
import numpy as np

# 加载 ONNX 模型
session = ort.InferenceSession("./onnx_model/model.onnx")

# 准备输入
inputs = tokenizer("Hello world", return_tensors="np")
onnx_outputs = session.run(None, dict(inputs))

# 与 PyTorch 输出对比
pytorch_outputs = model(**tokenizer("Hello world", return_tensors="pt"))
np.testing.assert_allclose(
    onnx_outputs[0], pytorch_outputs.logits.detach().numpy(), atol=1e-5
)
```

Optimum 的导出工具内置了这一验证步骤，会自动检查 ONNX 模型输出与原始 PyTorch 模型输出的数值误差是否在可接受范围内。

## 22.8 导出的局限性

模型导出并非万能，有几个重要的局限需要注意：

1. **动态控制流**：基于输入数据的条件分支在 trace 时只能捕获一条路径。生成式模型的自回归循环（每步生成一个 token）需要特殊处理。

2. **自定义算子**：如果模型使用了不在 ONNX 标准算子集中的操作，需要注册自定义算子或寻找替代实现。

3. **精度损失**：某些算子在不同运行时中的实现可能存在微小的数值差异，累积后可能影响模型质量。

4. **生成式模型**：带有 KV cache 的自回归生成需要导出 with_past 版本的模型，增加了复杂性。

尽管有这些限制，ONNX 导出仍然是将 Transformers 模型部署到生产环境的主流路径之一，尤其是在需要跨平台部署或需要使用 TensorRT 等加速引擎时。

## 本章小结

模型导出将 PyTorch 的动态模型转换为可部署的静态表示。ONNX 通过 Optimum 库导出，`OnnxConfig` 定义输入输出规格和动态轴；TorchScript 通过 `torch.jit.trace` 捕获计算图。两种方案都受限于 trace-based 方法无法处理动态控制流的本质约束。导出后务必进行数值验证，确保精度损失在可接受范围内。理解导出的能力边界和适用场景，是成功部署 Transformers 模型的前提。
