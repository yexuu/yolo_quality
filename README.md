# yolo_quality

YOLO 数据集质量检测与清洗工具。对检测 / 分割数据集做多维度质检并打分，
定位坏样本，按规则清洗到新目录（原数据集一个字节都不动），再复检给出
清洗前后的分数对比。提供图形界面与命令行两种用法。

## 功能

- **质检打分**：7 个维度逐项检查，给出加权总分（0~100）与每个问题的
  定位。存在严重问题时总分封顶 59（熔断），即「≥ 60 分」等价于
  「没有致命错误」。
- **清洗**：18 条规则可逐条开关，产物输出到新目录，默认用硬链接搬运
  图片，不额外占用磁盘；同时写出审计文件，记录每个文件、每一行的改动。
- **按场景分组重划分**：把同一视频的帧、画面相近的图绑成一组，整组
  放进同一个划分，修复同一场景横跨 train / val / test 造成的验证指标
  虚高。
- **人工复核**：图形界面里可逐条否决误报，被否决的问题不参与清洗。

### 检测维度

| 维度 | 名称 | 检查内容 |
|------|------|----------|
| A | 图像层质量 | 损坏图、过暗过亮、模糊、低信息熵、近重复、分辨率异常 |
| B | 标注合法性 | 坐标越界、类别号越界等标注硬错误 |
| C | 标注几何合理性 | 框过小、宽高比异常、重复框、密集框、多边形自相交 |
| D | 分布与划分 | 类别不均衡、划分间分布差异、跨划分图像泄漏、跨划分场景泄漏 |
| E | 标注语义一致性 | 类内语义分裂、跨类语义混淆、类内离群标注、尺寸双峰与离群 |
| F | 场景与域适配性 | 场景域聚类、域覆盖单一、域簇失衡、域簇跨划分一致性 |
| I | EXIF 方向标记 | EXIF 方向标记导致解码尺寸随读取方式变化 |

E、F 两个维度依赖 CLIP 特征，需要加 `--embed` 并准备模型权重，见
[CLIP 权重](#clip-权重)。

### 清洗规则

| 规则 id | 默认 | 作用 |
|---------|------|------|
| `coord_oob` | 开 | 归一化坐标越界：贴边溢出的裁剪保留，严重错位的删行 |
| `class_oob` | 开 | 删除类别号越界的标注行 |
| `bad_format` | 开 | 删除格式错误的标注行 |
| `zero_wh` | 开 | 删除零面积或负宽高的框 |
| `poly_broken` | 开 | 删除破损的多边形 |
| `dup_box` | 开 | 同类重复框与包含框只留一个 |
| `orphan_label` | 开 | 有标注无图片的标注文件不拷贝 |
| `encoding` | 开 | 标注文件统一转成 UTF-8 |
| `exact_dup` | 开 | 完全相同的图只留一张 |
| `split_leak` | 开 | 同一张图出现在多个划分时保留 train 侧 |
| `near_dup` | 关 | 近似重复的图只留一张 |
| `unlabeled_image` | 关 | 删除未标注的图 |
| `tiny_box` | 关 | 删除极小目标 |
| `blur` / `dark` / `overexposed` / `low_entropy` | 关 | 删除模糊、过暗、过曝、低信息量的图 |
| `scene_resplit` | 关 | 按场景分组，全量重新划分为 8:1:1 |

## 支持的数据集

- 任务类型：检测（每行 `cls x y w h`）与分割（每行 `cls` + 多边形顶点）。
- 图片格式：`.jpg` `.jpeg` `.png` `.bmp` `.tif` `.tiff`。
- 目录布局（自动识别，`valid` 视同 `val`）：

```text
# 划分在外                # 划分在内                # 不分划分
dataset/                  dataset/                  dataset/
├── data.yaml             ├── data.yaml             ├── data.yaml
├── train/                ├── images/               ├── images/
│   ├── images/           │   ├── train/            └── labels/
│   └── labels/           │   └── val/
└── val/                  └── labels/
    ├── images/               ├── train/
    └── labels/               └── val/
```

类别数与类别名读取自 `data.yaml`；没有时按标注推断，此时不做类别号
越界的检查与清洗。

## 安装

需要 Python 3.9+。

```bash
git clone https://github.com/yexuu/yolo_quality.git
cd yolo_quality
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

依赖：opencv-python、numpy、pandas、Pillow、PyYAML、PySide6、torch、
open_clip_torch、scikit-learn、matplotlib、pytest。

Windows 下可以直接双击 `start.bat`：首次运行会自动创建虚拟环境并安装
依赖（包含 torch，下载量较大），之后直接启动图形界面。

## 使用

### 图形界面

```bash
python main.py
```

流程：选目录 → 看质检结论 → 定位坏样本 → 清洗 → 看前后分数。

### 命令行

```bash
# 检测单个数据集，或批量检测父目录下的全部数据集
python cli.py /path/to/dataset
python cli.py /path/to/datasets_parent

# 清洗并输出到 /path/to/dataset_cleaned
python cli.py /path/to/dataset --clean

# 查看全部清洗规则
python cli.py --clean-list-rules

# 额外开启删除未标注图，关闭精确去重
python cli.py /path/to/dataset --clean \
    --clean-on unlabeled_image --clean-off exact_dup

# 按场景分组重划分
python cli.py /path/to/dataset --clean --clean-on scene_resplit
```

常用参数：

| 参数 | 说明 |
|------|------|
| `--clean-out 目录` | 清洗输出目录，默认 `<数据集>_cleaned`；目录已存在时拒绝执行 |
| `--clean-copy` | 强制真实拷贝，不用硬链接 |
| `--dims A,B,D` | 只跑指定维度，默认全部 |
| `--embed` | 启用 CLIP 特征提取（E / F 维度） |
| `--workers N` | 扫描线程数 |
| `--cache 目录` | 扫描结果缓存目录，默认不落盘 |
| `--scene-regex 正则` | 自定义视频帧号后缀的识别规则 |
| `--no-external-links` | 跳过经符号链接指向数据集目录之外的文件 |

清洗日志写在与产物并列的 `<输出目录>_clean_logs/` 下。

### 场景分组与重划分

两张图满足下面任一条件就归入同一场景组：

1. **同一来源视频**：文件名去掉帧号后缀后相同。内置识别 `_frame数字`
   与 `_秒数s` 两种后缀，例如 `clip1_frame0001.jpg` 与
   `clip1_frame0002.jpg`。其他命名方式用 `--scene-regex` 指定，正则以
   `-` 开头时要用等号连接：

   ```bash
   python cli.py /path/to/dataset --scene-regex='-[0-9]+$'
   ```

2. **画面相近**：先用感知哈希（pHash）初筛，再在图上取固定的 256 个
   采样点逐点比较灰度，两步都通过才算相近。

质检时，场景组横跨多个划分会报「跨划分场景泄漏」，涉及图片占比超过
5% 判为严重并熔断。开启 `scene_resplit` 后，清洗会按场景组把全部
图片重新划分为 train / val / test = 8:1:1，同组的图一定落在同一个
划分；固定随机种子，同一输入每次得到相同结果。

### 处理来源不可信的数据集

从网上下载、由他人提供的数据集，建议加 `--no-external-links`：

```bash
python cli.py /path/to/dataset --clean --no-external-links
```

数据集里的符号链接可以指向数据集目录之外的任意文件。默认情况下这类
文件照常读取（用链接组织数据集是常见做法），日志里会告警并给出数量；
加上该参数后，图片或其标注指向目录之外的整对跳过，指向目录之外的
`data.yaml` 也不会拷进清洗产物。

另外几项保护始终生效：标注里的 `inf` / `nan` 与超过 100000 的类别号
按格式错误处理，不会中断扫描或占满内存；写出的 CSV 里以 `=` `+` `-`
`@` 开头的内容会加单引号前缀，避免被表格软件当成公式执行。

## CLIP 权重

E、F 维度使用 CLIP（ViT-B/32）。权重只从本地文件加载，运行时不联网，
仓库里不包含权重文件，需要自行下载后放到固定位置。不加 `--embed`
时不需要权重，其余维度照常工作。

| 项目 | 内容 |
|------|------|
| 模型页面 | <https://huggingface.co/timm/vit_base_patch32_clip_224.openai> |
| 权重直链 | <https://huggingface.co/timm/vit_base_patch32_clip_224.openai/resolve/main/open_clip_pytorch_model.bin> |
| 国内镜像直链 | <https://hf-mirror.com/timm/vit_base_patch32_clip_224.openai/resolve/main/open_clip_pytorch_model.bin> |
| 存放位置 | `models/clip/open_clip_pytorch_model.bin`（相对项目根目录） |
| 文件大小 | 605,225,782 字节（约 577MB） |
| SHA-256 | `9ecdaef325b20e7283dc6a32f92aa638d100899e4f084c2462d3832eeea0b26e` |

下载方式任选其一：

```bash
# 方式一：huggingface-cli（pip install huggingface_hub）
huggingface-cli download timm/vit_base_patch32_clip_224.openai \
    open_clip_pytorch_model.bin --local-dir models/clip

# 方式二：直连 HuggingFace 慢时走镜像
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download \
    timm/vit_base_patch32_clip_224.openai \
    open_clip_pytorch_model.bin --local-dir models/clip

# 方式三：直接下载文件
mkdir -p models/clip
curl -L -o models/clip/open_clip_pytorch_model.bin \
    https://hf-mirror.com/timm/vit_base_patch32_clip_224.openai/resolve/main/open_clip_pytorch_model.bin
```

下载后可以核对文件是否完整：

```bash
sha256sum models/clip/open_clip_pytorch_model.bin
```

hf-mirror.com 是社区维护的第三方镜像，不是 HuggingFace 官方站点；
走镜像下载的文件建议用上面的 SHA-256 核对。

## 测试

```bash
python -m pytest -q
```

## 目录结构

```text
cli.py            命令行入口
main.py           图形界面入口
start.bat         Windows 启动脚本
config/           默认阈值、维度权重、配置校验
core/             扫描、标注解析、场景分组、评分
core/metrics/     各检测维度
core/cleaning/    清洗规则、计划生成、落盘、重划分
ui/               PySide6 图形界面
tests/            测试
docs/             设计文档与实施计划
```
