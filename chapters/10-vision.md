# 第 10 章 视觉模型（ViT/CLIP）实现

> "当 Transformer 从文本迈向图像，最关键的问题只有一个：如何把一张图片变成一个序列？"

视觉 Transformer（ViT）证明了一个大胆的假设——纯 Transformer 架构无需卷积就能在图像分类任务上达到最优性能。CLIP 更进一步，将图像和文本统一到同一个语义空间。本章将剖析 ViT 和 CLIP 在 Transformers 库中的实现，揭示视觉模型如何复用文本模型的架构范式。

## 10.1 ViT 的核心问题：图像序列化

Transformer 的输入是一个 token 序列，而图像是一个二维像素网格。ViT 的解决方案优雅而直接——将图像切分为固定大小的 patch，每个 patch 就是一个"视觉 token"：

```python
# src/transformers/models/vit/modeling_vit.py
class ViTPatchEmbeddings(nn.Module):
    def __init__(self, config):
        image_size = config.image_size    # 例如 224
        patch_size = config.patch_size    # 例如 16
        num_patches = (image_size // patch_size) ** 2  # 196
        self.projection = nn.Conv2d(
            config.num_channels, config.hidden_size,
            kernel_size=patch_size, stride=patch_size
        )
```

这里巧妙地使用了一个 `kernel_size = stride = patch_size` 的卷积来实现 patch 切分和线性投影——一次卷积操作同时完成了"切块"和"嵌入"两个步骤。一张 224×224 的图像被切成 14×14 = 196 个 patch，每个 patch 是 16×16 的像素块，经过卷积投影后变成一个 `hidden_size` 维的向量。

为什么选择 patch 而非像素级的 token？一张 224×224 的图像有 50176 个像素，自注意力的 O(n²) 复杂度会使其完全不可计算。而 196 个 patch token 与文本序列的长度相当，可以直接复用标准 Transformer 的所有组件。

## 10.2 CLS Token 与位置编码

```python
# src/transformers/models/vit/modeling_vit.py
class ViTEmbeddings(nn.Module):
    def __init__(self, config):
        self.cls_token = nn.Parameter(torch.randn(1, 1, config.hidden_size))
        self.position_embeddings = nn.Parameter(
            torch.randn(1, num_patches + 1, config.hidden_size)
        )
        self.patch_embeddings = ViTPatchEmbeddings(config)
```

ViT 沿用了 BERT 的 `[CLS]` token 设计：在 patch 序列的最前面插入一个可学习的特殊 token，经过 Transformer 编码后，这个 token 的隐藏状态就作为整张图像的表示。

位置编码是可学习的一维绝对位置编码，与 BERT 完全一致。虽然图像本身是二维的，但实验表明一维位置编码已经足够——模型会自动从数据中学到二维空间关系。这种简洁的设计体现了 ViT 论文的核心理念：尽可能少地引入归纳偏置（inductive bias），让模型从数据中学习。

## 10.3 ViTModel 的架构

```python
# src/transformers/models/vit/modeling_vit.py
class ViTModel(ViTPreTrainedModel):
    def __init__(self, config):
        self.embeddings = ViTEmbeddings(config)
        self.encoder = ViTEncoder(config)
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.pooler = ViTPooler(config)  # 可选
```

如果忽略嵌入层的差异，`ViTModel` 的结构与 `BertModel` 几乎完全一致：嵌入层 → 编码器（多层 Transformer block）→ LayerNorm → 池化器。`ViTEncoder` 内部是标准的多头自注意力加前馈网络，没有任何视觉特有的操作。

这种设计的意义深远——它证明了 Transformer 架构具有跨模态的通用性。一旦解决了输入序列化的问题（文本用 tokenizer，图像用 patch embedding），后续的特征提取完全可以共享同一套机制。

`ViTForImageClassification` 作为任务头，在 `[CLS]` token 的输出上加一个线性分类层，模式与 `BertForSequenceClassification` 完全对应：

```python
# src/transformers/models/vit/modeling_vit.py
class ViTForImageClassification(ViTPreTrainedModel):
    def __init__(self, config):
        self.vit = ViTModel(config, add_pooling_layer=False)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
```

## 10.4 CLIP：双编码器架构

CLIP（Contrastive Language-Image Pre-training）将视觉和语言连接在一起。它的架构是一个对称的双编码器——一个图像编码器和一个文本编码器，各自将输入映射到同一个共享的嵌入空间：

```python
# src/transformers/models/clip/modeling_clip.py
class CLIPModel(CLIPPreTrainedModel):
    def __init__(self, config):
        self.text_model = CLIPTextTransformer(config.text_config)
        self.vision_model = CLIPVisionTransformer(config.vision_config)
        self.visual_projection = nn.Linear(config.vision_config.hidden_size, config.projection_dim, bias=False)
        self.text_projection = nn.Linear(config.text_config.hidden_size, config.projection_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(config.logit_scale_init_value))
```

两个编码器的输出维度可能不同（视觉和文本的 `hidden_size` 可以各自设置），因此需要 `visual_projection` 和 `text_projection` 两个线性层将它们映射到统一的 `projection_dim` 维空间。`logit_scale` 是一个可学习的温度参数，控制对比损失的锐度。

## 10.5 对比学习损失

CLIP 的训练目标是对比学习：在一个 batch 中，图像 i 和文本 i 是正样本对，其余都是负样本对。

```python
# src/transformers/models/clip/modeling_clip.py
def clip_loss(similarity):
    caption_loss = nn.functional.cross_entropy(similarity, torch.arange(len(similarity)))
    image_loss = nn.functional.cross_entropy(similarity.t(), torch.arange(len(similarity)))
    return (caption_loss + image_loss) / 2.0
```

相似度矩阵 `similarity` 的计算是归一化后的图像特征和文本特征的点积，再乘以 `logit_scale`。对比损失的巧妙之处在于：它等价于对行和列分别做交叉熵，目标是让对角线元素最大。这种对称设计确保了图像到文本和文本到图像的检索能力同时被优化。

为什么选择对比学习而非生成式目标？对比学习只需要判断"配不配对"，不需要逐 token 生成，训练效率更高。而且它天然地产出了一个可用于零样本分类的语义空间——只需计算图像和候选标签文本的相似度即可。

## 10.6 CLIPProcessor：统一的预处理

```python
# src/transformers/models/clip/processing_clip.py
class CLIPProcessor:
    def __init__(self, image_processor, tokenizer):
        self.image_processor = image_processor  # 图像预处理
        self.tokenizer = tokenizer              # 文本分词
```

`CLIPProcessor` 封装了图像和文本的预处理逻辑。图像经过 resize、center crop、归一化等操作，文本经过分词。这种 Processor 模式在多模态模型中普遍使用，它隐藏了不同模态预处理的复杂性，提供了统一的调用接口。

## 10.7 视觉模型与 Transformers API 的契合

ViT 和 CLIP 的实现展示了 Transformers 库的强大扩展性。视觉模型完全遵循了文本模型建立的 API 规范：

- 继承 `PreTrainedModel`，获得 `from_pretrained`、`save_pretrained` 等能力
- 使用 `config` 对象管理所有超参数
- 模型输出使用 `ModelOutput` 命名元组
- 任务头与基础模型解耦

这种一致性让用户可以用完全相同的代码模式使用文本和视觉模型，极大地降低了学习成本。

## 本章小结

本章剖析了 ViT 和 CLIP 在 Transformers 库中的实现。ViT 通过 patch embedding 将图像转换为序列，然后使用与 BERT 几乎完全一致的 Transformer 编码器进行特征提取。CLIP 通过双编码器和对比学习将视觉与语言对齐到同一空间。最重要的发现是：视觉模型在架构设计上完全复用了文本模型的范式，差异仅在于输入层的序列化方式。这种跨模态的架构统一，正是 Transformers 库能够支撑如此广泛模型生态的根本原因。
