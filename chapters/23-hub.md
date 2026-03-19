# 第 23 章 Hub 集成（push_to_hub/from_hub）

> "最好的模型不是跑分最高的，而是最多人能用到的。" —— Hugging Face Hub 的核心理念是：让模型的分享像代码的分享一样自然。

## 23.1 Hub 在生态中的位置

Hugging Face Hub 不仅是一个模型托管平台，更是整个 Transformers 生态的中枢。当你调用 `from_pretrained("bert-base-uncased")` 时，库会自动从 Hub 下载模型权重和配置文件；当你训练完模型后，一行 `push_to_hub` 就能将结果分享给全世界。这种无缝集成消除了模型分发的摩擦，使得开源社区的协作效率大幅提升。

Hub 的底层由 `huggingface_hub` 这个独立的 Python 库提供支持，它封装了所有与 Hub API 交互的逻辑。

## 23.2 huggingface_hub 库与 HfApi

`huggingface_hub` 是与 Hub 交互的官方客户端：

```python
from huggingface_hub import HfApi, login

# 登录（需要 token）
login(token="hf_xxx")

# HfApi 是核心接口类
api = HfApi()

# 创建仓库
api.create_repo(repo_id="my-username/my-model", private=True)

# 上传单个文件
api.upload_file(
    path_or_fileobj="./model.safetensors",
    path_in_repo="model.safetensors",
    repo_id="my-username/my-model",
)

# 上传整个文件夹
api.upload_folder(
    folder_path="./my_model_dir",
    repo_id="my-username/my-model",
)
```

`HfApi` 通过 HTTP REST API 与 Hub 后端通信。每个模型仓库本质上是一个 Git LFS 仓库，大文件（如模型权重）通过 Git LFS 管理，小文件（如配置 JSON）直接用 Git 存储。

为什么基于 Git？这个设计选择带来了版本控制、分支管理、差异比较等 Git 生态的所有能力，使得模型的版本管理与代码的版本管理保持一致。

## 23.3 push_to_hub：一行代码分享模型

Transformers 的模型和 tokenizer 都内置了 `push_to_hub` 方法：

```python
# src/transformers/utils/hub.py (PushToHubMixin)
class PushToHubMixin:
    def push_to_hub(self, repo_id, commit_message=None, private=False, **kwargs):
        # 1. 创建或获取仓库
        api.create_repo(repo_id=repo_id, exist_ok=True, private=private)

        # 2. 保存模型到临时目录
        with tempfile.TemporaryDirectory() as tmp_dir:
            self.save_pretrained(tmp_dir)

            # 3. 上传所有文件
            api.upload_folder(
                folder_path=tmp_dir,
                repo_id=repo_id,
                commit_message=commit_message or "Upload model",
            )
```

使用起来极其简单：

```python
# 推送模型
model.push_to_hub("my-username/my-fine-tuned-bert")

# 推送 tokenizer
tokenizer.push_to_hub("my-username/my-fine-tuned-bert")

# Trainer 也支持直接推送
trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir="./results",
        push_to_hub=True,
        hub_model_id="my-username/my-fine-tuned-bert",
    ),
)
# 训练结束后自动推送
trainer.push_to_hub()
```

## 23.4 Model Card 自动生成

每个 Hub 仓库的 README.md 就是它的 Model Card。Trainer 在推送时会自动生成基本的 Model Card：

```python
# src/transformers/trainer.py
def create_model_card(self, **kwargs):
    model_card = f"""
---
tags:
- generated_from_trainer
metrics:
- {self.metrics_name}
model-index:
- name: {model_name}
  results:
  - task:
      type: {task_type}
    metrics:
    - name: {metric_name}
      type: {metric_type}
      value: {metric_value}
---

# {model_name}

This model was trained using the Hugging Face Trainer.
"""
```

YAML front matter 中的元数据遵循 Hub 的规范，使得模型能被正确分类、搜索和展示在排行榜上。虽然自动生成的 Model Card 比较基础，但它提供了一个结构化的起点，用户可以后续补充训练细节、使用示例和限制说明。

## 23.5 版本管理：revision 与 branch

Hub 仓库支持 Git 分支和标签，可以通过 `revision` 参数访问特定版本：

```python
# 加载特定版本的模型
model = AutoModel.from_pretrained(
    "bert-base-uncased",
    revision="v1.0",  # 标签
)

model = AutoModel.from_pretrained(
    "bert-base-uncased",
    revision="refs/pr/42",  # Pull Request 中的版本
)

# 推送到特定分支
model.push_to_hub("my-model", revision="experimental")
```

这种设计允许在不影响主版本的情况下发布实验性模型，或者在 Pull Request 中让社区审查模型变更——这与代码审查的工作流完全一致。

## 23.6 私有仓库

Hub 支持私有仓库，只有授权用户才能访问：

```python
# 创建私有仓库
model.push_to_hub("my-username/my-private-model", private=True)

# 访问私有模型需要 token
model = AutoModel.from_pretrained(
    "my-username/my-private-model",
    token="hf_xxx",  # 或通过 huggingface-cli login 预先认证
)
```

对于企业用户，Hub 还提供了组织（Organization）级别的访问控制，以及专属的推理端点（Inference Endpoints），在安全性和便利性之间取得平衡。

## 23.7 缓存机制：cached_download 与 snapshot_download

Transformers 和 huggingface_hub 都内置了智能缓存机制：

```python
from huggingface_hub import snapshot_download, hf_hub_download

# 下载单个文件
file_path = hf_hub_download(
    repo_id="bert-base-uncased",
    filename="config.json",
    cache_dir="~/.cache/huggingface/hub",
)

# 下载整个仓库快照
snapshot_path = snapshot_download(
    repo_id="bert-base-uncased",
    cache_dir="~/.cache/huggingface/hub",
)
```

缓存目录的结构经过精心设计：

```
~/.cache/huggingface/hub/
├── models--bert-base-uncased/
│   ├── refs/
│   │   └── main          # 指向最新 commit hash
│   ├── blobs/             # 实际文件内容（按 hash 存储）
│   │   ├── abc123...
│   │   └── def456...
│   └── snapshots/
│       └── a1b2c3.../     # 按 commit hash 组织的快照
│           ├── config.json -> ../../blobs/abc123...
│           └── model.safetensors -> ../../blobs/def456...
```

为什么用 blob + symlink 而不是直接存储文件？这种类似 Git 的内容寻址设计避免了重复存储——当同一个文件出现在多个版本中时，blob 只存一份，通过 symlink 引用。`TRANSFORMERS_CACHE` 或 `HF_HOME` 环境变量可以自定义缓存位置。

## 23.8 下载优化

对于大模型，下载速度至关重要。huggingface_hub 实现了多项优化：

```python
# 只下载需要的文件
model = AutoModel.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    ignore_mismatched_sizes=True,  # 忽略尺寸不匹配的权重
)

# 使用 safetensors 格式（支持部分加载）
snapshot_download(
    "meta-llama/Llama-2-7b-hf",
    allow_patterns=["*.safetensors", "*.json"],  # 只下载特定文件
)
```

`safetensors` 格式相比传统的 `pytorch_model.bin`（pickle 格式）有三个优势：安全性（不执行任意代码）、速度（支持 zero-copy 和 lazy loading）、以及可部分读取（不需要加载整个文件到内存）。

## 本章小结

Hugging Face Hub 是 Transformers 生态的中枢，`huggingface_hub` 库提供了完整的程序化交互能力。`push_to_hub` 简化了模型分享，`from_pretrained` 实现了透明的模型获取。基于 Git 的版本管理、智能缓存机制、以及 safetensors 格式的优化，共同构成了一个高效的模型分发体系。理解 Hub 的集成机制，不仅是使用 Transformers 的基本功，也是参与开源社区协作的基础。
