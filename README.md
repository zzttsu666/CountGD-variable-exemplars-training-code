# CountGD 支持任意长度 Exemplars 输入的全流程说明

基于 [CountGD](https://github.com/niki-amini-naieni/CountGD/) 的训练代码修改，支持**每张图像任意数量的 exemplar 框**（不再在数据加载阶段固定 shot 数或强制 padding）。

## 目录

- [支持任意长度 Exemplars 的实现途径](#支持任意长度-exemplars-的实现途径)
- [模型内部处理可变长度 exemplars 流程概览](#模型内部处理可变长度-exemplars-流程概览)
- [单图 Exemplar 全流程训练详解](#单图-exemplar-全流程训练详解)
- [对比分析：关键代码修改](#对比分析关键代码修改)
- [环境与训练](#环境与训练)

---

## 支持任意长度 Exemplars 的实现途径

当前代码之所以能够自然地支持可变长度的 Exemplars，核心在于**放弃了在数据加载阶段的固定形状 Padding**，转而在 Batch 组织和模型前向计算时采用 `List[Tensor]` 的数据结构，最终依赖 `roi_align` 对变长列表的处理能力提取视觉特征。

### 数据加载：保留原始尺度（`datasets/odvg.py` & `misc.py`）

在自定义的 Dataset 返回数据时，`exemplars` 被读取为二维张量 `Tensor[N, 4]`（$N$ 为该图的 exemplar 数量）。  
在组装 Batch 的 `collate_fn` 函数中，仅对图像进行了 `NestedTensor` 包装以统一大小，而对于目标标签（Targets），则严格保留了 `List[Dict]` 的格式，避免将不同图片的 `exemplars` 强行补齐到相同数量。

### 数据读取阶段（`odvg.py`）

在数据集加载层，从元数据中解析参考框：

- 从 `meta["exemplars"]` 读取原始数据。
- 转换为 Tensor：$\mathbf{E} = \text{as\_tensor}(\text{meta}, \text{float32}).\text{reshape}(-1, 4)$。
- 存入目标字典：`target["exemplars"] = exemplars`。

### 数据增强与变换阶段（`transforms.py`）

`target["exemplars"]` 会进入变换流水线。变换算子会同时作用于 `boxes` 和 `exemplars`，确保坐标在图像 Resize、Crop 或 Flip 后保持几何一致性。

### 批处理阶段（`util/misc.py`）

在 `collate_fn` 函数中：

- `samples` 被封装为 `NestedTensor`。
- `targets` 保持为 `list[dict]` 结构。
- **关键点：** 这种设计保证了可变长度的 `exemplars` 不会被强制 Padding 成统一形状。

### 训练循环：提取 List 传入模型（`engine.py`）

在 `train_one_epoch` 函数中，明确提取 List 结构传入模型：

```python
# 2. 搬运 targets 到 device，保持原始框数
targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]

# 3. 准备模型输入：提取为 List[Tensor]，支持 [1,4], [3,4], [2,4] 等
exemplars = [t["exemplars"] for t in targets]
labels_uncropped = [t["labels_uncropped"] for t in targets]

# 4. 传入模型：exemplars 作为一个 List 传入，完美支持变长
outputs = model(samples, exemplars, labels_uncropped, captions=captions)
```

---

## 模型内部处理可变长度 exemplars 流程概览

按照「传入 → 处理 → 传出」的顺序，说明 `exemplars` 在模型内部的流动路径。

### 从 `train_one_epoch` 传入模型

`exemplars` 以 Python List 的形式保留每张图的可变长度特征；每个元素为形状 `[N_i, 4]` 的 Tensor，$N_i$ 为单图 exemplar 数量。

### `GroundingDINO.forward` 接收数据

```python
def forward(self, samples: NestedTensor, exemplars: List, labels, targets: List = None, **kw):
```

### 文本编码阶段

将 Caption 编码为文本 Embedding，形状为 `[bs, L, hidden_dim]`：

```python
tokenized = self.tokenizer(captions, padding="longest", return_tensors="pt").to(samples.device)
bert_output = self.bert(**tokenized)
encoded_text = self.feat_map(bert_output["last_hidden_state"])
text_token_mask = tokenized.attention_mask.bool()
```

### 图像特征提取阶段

`samples` 为 `NestedTensor`（图像 + mask）。`combine_features` 将 backbone 多层特征汇总为统一特征图：

```python
features, poss = self.backbone(samples)
combined_features = self.combine_features(features)
```

### 可变长度 Exemplars：ROI Align

```python
bs = len(exemplars)
num_exemplars_per_image = [ex.shape[0] if (isinstance(ex, torch.Tensor) and ex.numel() > 0) else 0 for ex in exemplars]
total_exemplars = sum(num_exemplars_per_image)

if total_exemplars > 0:
    roi_out = roi_align(
        combined_features,
        boxes=exemplars,
        output_size=(1, 1),
        spatial_scale=(1 / 8),
        aligned=True,
    )
    roi_out = roi_out.squeeze(-1).squeeze(-1)
    positive_counts = [c for c in num_exemplars_per_image if c > 0]
    splits = torch.split(roi_out, positive_counts, dim=0) if len(positive_counts) > 0 else ()
    # 通过 splits 还原回每张图的 List 结构
```

### 将 Exemplar Token 融入文本：`add_exemplar_tokens`

**统一特征维度：** 必要时通过 `exemplar_proj` 投影到 `hidden_dim`；统计 batch 内最大 exemplar 数 `max_num_exemplars`。

**逐样本插入 Token：**

```python
res_ids = torch.cat([curr_ids[:ind_to_insert], torch.tensor([1008] * max_num_exemplars).to(device), curr_ids[ind_to_insert:]])
if actual_num < max_num_exemplars:
    pad_feat = torch.zeros(max_num_exemplars - actual_num, hidden_dim).to(device)
    full_ex = torch.cat([actual_exemplars, pad_feat], dim=0)
else:
    full_ex = actual_exemplars
res_feat = torch.cat([curr_feat[:ind_to_insert, :], full_ex, curr_feat[ind_to_insert:, :]], dim=0)
```

**生成有效 Token Mask：**

```python
sample_mask = torch.full((len(res_ids),), False).to(device)
sample_mask[:ind_to_insert] = True
sample_mask[ind_to_insert + max_num_exemplars:] = True
sample_mask[ind_to_insert : ind_to_insert + actual_num] = True
```

插入后的序列在 batch 维度上二次 padding，以便 stack 后送入 Transformer。

### Transformer 模块

`memory_text`（含 exemplar 信息）进入 Encoder / Decoder：

```python
memory, memory_text = self.encoder(
    ...,
    memory_text=text_dict["encoded_text"],
    text_attention_mask=~text_dict["text_token_mask"],
    ...
)
```

### 最终输出

- `pred_logits`: `[bs, num_queries, num_classes]`
- `pred_boxes`: `[bs, num_queries, 4]`
- `text_mask`: 用于损失计算与匹配

---

## 单图 Exemplar 全流程训练详解

假设一张图有 3 个汽车 exemplar 框：

- `caption`: `"car ."`
- `labels`: `tensor([0])`
- `exemplars`: `tensor([[x1,y1,x2,y2], ...])`，形状 `[3, 4]`

### Step 1: 数据增强（`datasets/transforms.py`）

`exemplars` 与 `boxes` 经历相同的 Resize / Crop / Flip，框数仍为 3。

### Step 2: ROI Align（`groundingdino.py`）

```python
num_exemplars_per_image = [ex.shape[0] for ex in exemplars]
roi_out = roi_align(combined_features, boxes=exemplars, output_size=(1,1), spatial_scale=(1/8))
exemplar_tokens_list = torch.split(roi_out, num_exemplars_per_image, dim=0)
```

得到 `Tensor[3, hidden_dim]` 的视觉 token；另一张图若有 5 个框，则对应 `Tensor[5, hidden_dim]`。

### Step 3: 视觉-文本融合（`add_exemplar_tokens`）

1. 统计 batch 内 `max_num_exemplars`（例如另一张图为 5，则本 batch 最大为 5）。
2. 根据 `labels` 定位 caption 中类别词后的插入位置。
3. 将 3 个 token 用零向量 pad 到 5 个，再插入文本序列。
4. 更新 `text_token_mask`，使 padding 位置不参与注意力。

### Step 4: 损失与反向传播（`engine.py`）

```python
with torch.cuda.amp.autocast(enabled=args.amp):
    outputs = model(samples, exemplars, labels_uncropped, captions=captions)
    loss_dict = criterion(outputs, targets, cap_list, captions)

scaler.scale(losses).backward()
scaler.step(optimizer)
scaler.update()
```

梯度回传更新文本编码器、图像主干及 `exemplar_proj` 等参数。

---

## 对比分析：关键代码修改

相对原版 CountGD 训练代码，为支持任意长度 exemplars 的主要改动如下。

### `engine.py` — `train_one_epoch`

| 改动 | 说明 |
|------|------|
| targets 搬运 | 改为 `targets = [{k: v.to(device) if torch.is_tensor(v) else v ...}]`，再 `exemplars = [t["exemplars"] for t in targets]` |
| 移除截断 | 删除 `min_exemplars_in_batch`、`shot_num` 及 `exemplars = [exemp[:shot_num] for exemp in exemplars]` |
| 目的 | 保持 exemplars 为可变长度 list |

### `models/GroundingDINO/groundingdino.py` — `forward`

- 增加 `exemplar_proj` / `dynamic_proj` 相关逻辑。
- 使用 `roi_align` 处理 list-of-Tensor，并用 `torch.split` 按每图数量切分。
- 调用 `add_exemplar_tokens` 融合视觉与文本。

### `groundingdino.py` — `add_exemplar_tokens`（重写）

- 动态计算 `max_num_exemplars = max([ex.shape[0] for ex in processed_exemplars])`。
- 逐样本插入、batch 内对齐，并生成 mask 区分真实 token 与 padding。

### `groundingdino.py` — `__init__`

- `self.exemplar_proj = nn.Linear(120, self.hidden_dim)`
- `self.dynamic_proj = nn.ModuleDict()` 及权重初始化

### `models/GroundingDINO/bertwarper.py`

- 在 `generate_masks_with_special_tokens_and_transfer_map` 中：`if row != previous_row: previous_col = 0`，使 batch 各行长度不同时 position 正确重置。

---

## 环境与训练

1. 参考 [CountGD 原仓库](https://github.com/niki-amini-naieni/CountGD/) 安装依赖。
2. 将预训练 GroundingDINO 权重放到 `checkpoints/`（见 `checkpoints/README.md`，**本仓库不包含权重文件**）。
3. 按上游说明准备 FSC-147 图像；标注 JSON/JSONL 见 `data/`。
4. 训练：

```bash
bash train.sh
```

训练输出目录 `gdino_train/` 已在 `.gitignore` 中排除。

## 未纳入版本库的内容

- `gdino_train/`、`gdino_test/`：训练/测试 checkpoint 输出
- `checkpoints/*.pth` 等权重文件
- `*.log`、`logits.npy`、`debug/` 等运行产物

## License

与上游 CountGD 相同（见 `LICENSE`）。
