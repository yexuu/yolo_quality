# 场景分组重划分 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让 yolo_quality 能检出并修复「同一场景的图横跨多个划分」的泄漏：新增质检项「跨划分场景泄漏」与清洗规则 `scene_resplit`。

**Architecture:** 新增 `core/scenes.py` 产出「图 → 场景组」，质检（D 维度）与清洗（重划分）共用。场景 = 同一来源视频 ∪ 画面相近；画面相近 = pHash 初筛 + 固定采样点像素比对确认。扫描阶段为每张图多存 256 个采样点灰度值。

**Tech Stack:** Python 3.9+、numpy、pandas、OpenCV、PySide6、pytest（均为现有依赖，不新增）。

**Spec:** `docs/superpowers/specs/2026-12-20-scene-resplit-design.md`

## Global Constraints

- 不开启 `scene_resplit` 时，清洗产物与改动前逐字节一致。
- 质检项与清洗规则必须调用同一个 `build_scene_groups`，参数相同。
- 划分比例固定 `(0.8, 0.1, 0.1)`，随机种子固定 `0`，不开放配置。
- 不改写 `data.yaml`；不做近重复降采样；人工复核不豁免重划分。
- 代码规范遵循仓库 CLAUDE.md：PEP8、单行 ≤ 80 字符、全部函数有
  type hints 与 Google 风格中文 docstring、函数 ≤ 50 行、用 logging
  不用 print、禁止裸 except、模块头部写使用方法。
- 测试命令：`.venv/bin/python -m pytest -q`（基线 486 通过）。
- 本目录不是 git 仓库，各任务无提交步骤。

## Review Focus

1. **旧缓存或无采样的扫描结果**（`px_samples` 缺失）：不崩溃，画面相近
   一条跳过并在检查项说明里明示，来源视频绑定仍生效。→ Task 2
2. **自定义正则非法**：命令行给出明确错误并以非零码退出，无 traceback。
   → Task 6
3. **自定义正则把整个文件名吃掉**（如 `.*`）：剩余为空串时视为无来源，
   不能把全部图并成一组。→ Task 2
4. **不同划分里的同名文件被分到同一划分**：改名保留两份，不互相覆盖。
   → Task 4
5. **场景组极少或单组超大**（如全部图同一视频）：分配不崩溃，允许某些
   划分为空。→ Task 4

---

### Task 1: 像素采样进入扫描结果

**Files:**
- Modify: `config/defaults.py`、`core/imaging.py`、`core/scanner.py`、
  `core/cache.py`
- Test: `tests/test_imaging.py`、`tests/test_scanner.py`、
  `tests/test_cache.py`

**Interfaces:**
- Produces:
  - `config.defaults`：`PIXEL_SAMPLE_SIZE = 64`、
    `PIXEL_SAMPLE_COUNT = 256`、`PIXEL_SAMPLE_SEED = 0`。
  - `core.imaging.compute_pixel_sample(gray: np.ndarray) -> np.ndarray`：
    返回形状 `(256,)`、dtype `uint8`。
  - `ImageMetrics.px_sample: Optional[np.ndarray] = None`（损坏图为
    None）。
  - `ScanResult.px_samples: Optional[np.ndarray] = None`：形状
    `(图像数, 256)` 的 uint8 矩阵，**行号即 img_id**；损坏图所在行全 0。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_imaging.py
def test_pixel_sample_shape_and_dtype():
    gray = np.random.RandomState(1).randint(0, 256, (480, 640), np.uint8)
    sample = compute_pixel_sample(gray)
    assert sample.shape == (256,) and sample.dtype == np.uint8

def test_pixel_sample_same_points_for_every_image():
    # 固定点位：纯色图的采样全等于该色；同一张图两次结果相同
    flat = np.full((100, 200), 77, np.uint8)
    assert (compute_pixel_sample(flat) == 77).all()
    gray = np.random.RandomState(2).randint(0, 256, (300, 300), np.uint8)
    assert (compute_pixel_sample(gray) == compute_pixel_sample(gray)).all()

def test_pixel_sample_tolerates_small_shift():
    # 先缩放再取点：平移 2 像素后，绝大多数采样点仍在容差内
    base = cv2.GaussianBlur(np.random.RandomState(3).randint(
        0, 256, (720, 1280), np.uint8), (0, 0), 25)
    shifted = np.roll(base, 2, axis=1)
    diff = np.abs(compute_pixel_sample(base).astype(int)
                  - compute_pixel_sample(shifted).astype(int))
    assert (diff <= 16).mean() >= 0.8

# tests/test_scanner.py（沿用该文件已有的造数据集辅助函数）
def test_scan_result_carries_px_samples(tmp_path):
    result = scan_dataset(<已有辅助函数造的 3 图数据集>)
    assert result.px_samples.shape == (len(result.images_df), 256)
    assert result.px_samples.dtype == np.uint8

# tests/test_cache.py
def test_cache_roundtrip_keeps_px_samples(tmp_path): ...
    # save_scan → load_scan 后 px_samples 与原矩阵逐元素相等
def test_load_old_cache_without_px_samples(tmp_path): ...
    # 手写不含 "px_samples" 键的 pickle，load_scan 返回 px_samples is None
```

- [ ] **Step 2: 运行确认失败**：`.venv/bin/python -m pytest -q tests/test_imaging.py tests/test_scanner.py tests/test_cache.py`，预期新用例因名称未定义而失败。

- [ ] **Step 3: 实现**
  - `compute_pixel_sample`：`cv2.resize(gray, (64, 64), INTER_AREA)` 后
    展平，按模块级常量点位取值。点位 =
    `np.sort(np.random.RandomState(PIXEL_SAMPLE_SEED).choice(64*64, 256, replace=False))`。
  - `compute_image_metrics` 在算完 `phash` 后填 `metrics.px_sample`。
  - `scan_dataset` 组表后按任务顺序堆叠成矩阵（`px_sample is None` 的
    行填 0），放入 `ScanResult.px_samples`。
  - `save_scan` 写入 `"px_samples"` 键；`load_scan` 用
    `payload.get("px_samples")`。

- [ ] **Step 4: 运行全部测试确认通过**：`.venv/bin/python -m pytest -q`。

---

### Task 2: 场景分组模块

**Files:**
- Create: `core/scenes.py`
- Modify: `config/defaults.py`
- Test: `tests/test_scenes.py`（新建）、`tests/test_defaults.py`

**Interfaces:**
- Consumes: Task 1 的 `px_samples` 矩阵约定（行号即 img_id）。
- Produces:
  - `DEFAULT_THRESHOLDS` 新增：`"scene_hamming_thresh": 12`、
    `"pixel_diff_tol": 16`、`"pixel_match_ratio": 0.8`、
    `"scene_source_regex": ""`（空串表示用内置规则）。
    `CONFIG_RULES` 对应：`int 0..32`、`int 0..255`、`float 0..1`、
    `{"type": str}`。
  - `core.scenes.DEFAULT_SOURCE_REGEX = r"_(frame\d+|\d+(?:\.\d+)?s)$"`
  - `compile_source_regex(pattern: str) -> Pattern[str]`：空串返回内置
    规则；非法时抛 `ValueError`，信息含原正则与原因。
  - `source_of(stem: str, regex: Pattern[str]) -> Optional[str]`：
    去掉匹配的后缀后返回剩余部分；未匹配或剩余为空串返回 None。
  - `pixel_similar(a: np.ndarray, b: np.ndarray, tol: int, ratio: float) -> bool`
  - `@dataclass SceneGroups`：`group_of: Dict[int, int]`（img_id →
    组号，组号取组内最小 img_id）、`skipped: str`（画面相近未执行的
    原因，已执行为空串）。
  - `build_scene_groups(images: pd.DataFrame, px_samples: Optional[np.ndarray], thresholds: Dict) -> SceneGroups`
  - `leaked_groups(images: pd.DataFrame, groups: SceneGroups) -> Dict[int, List[str]]`：
    横跨 ≥2 个划分的组号 → 排序后的划分名列表。

- [ ] **Step 1: 写失败测试**（`tests/test_scenes.py`，images 用小型
  DataFrame 构造，列：img_id / split / img_path / phash / entropy /
  is_corrupt）

```python
def test_source_of_builtin_suffixes():
    rx = compile_source_regex("")
    assert source_of("vid_a_frame00000026", rx) == "vid_a"
    assert source_of("DJI_0001_V_16.08s", rx) == "DJI_0001_V"
    assert source_of("AA00017", rx) is None

def test_source_of_empty_remainder_is_none():
    assert source_of("anything", compile_source_regex(".*")) is None

def test_compile_invalid_regex_raises():
    with pytest.raises(ValueError, match=r"\("):
        compile_source_regex("(")

def test_same_video_bound_even_if_pictures_differ(): ...
    # 两张图同来源、phash 汉明距离 40 → 同组

def test_phash_near_and_pixels_near_merge(): ...
    # 无来源，phash 距离 3，采样逐点差 ≤ 5 → 同组

def test_phash_near_but_pixels_far_not_merged(): ...
    # 无来源，phash 距离 3，采样一半点差 100 → 不同组

def test_phash_far_not_merged_even_if_pixels_equal(): ...
    # phash 距离 13（> 12），采样完全相同 → 不同组（初筛未过）

def test_zero_phash_and_low_entropy_excluded(): ...
    # phash == 0 的两张图、entropy < low_entropy_thresh 的两张图 → 各自成组

def test_missing_px_samples_skips_similarity(): ...
    # px_samples=None：同来源仍同组；画面相近的不合并；skipped 非空

def test_too_many_images_skips_similarity(): ...
    # thresholds["near_dup_max_images"]=2、3 张图 → skipped 非空

def test_group_id_is_min_img_id_and_transitive(): ...
    # A~B、B~C → 三者同组，组号为最小 img_id

def test_leaked_groups_reports_splits(): ...
    # 同组两图分在 train 与 val → {组号: ["train", "val"]}；单划分组不出现
```

`tests/test_defaults.py` 若有逐键校验用例，新增四个键随之通过即可；
`check_param_valid("scene_source_regex", "")` 须为 True。

- [ ] **Step 2: 运行确认失败**：`.venv/bin/python -m pytest -q tests/test_scenes.py`。

- [ ] **Step 3: 实现 `core/scenes.py`**
  - 并查集合并两类关系。
  - 初筛：把参与比较的 pHash 组成 `uint64` 数组，逐行与其后所有行异或
    并算汉明距离（numpy 向量化，不写 Python 双重循环），距离 ≤
    `scene_hamming_thresh` 的成为候选对；对候选对调用 `pixel_similar`。
  - 参与比较的条件：`is_corrupt` 为假、`phash != 0`、
    `entropy >= low_entropy_thresh`。
  - 跳过条件与文案：`px_samples is None` →「扫描结果不含像素采样
    （旧缓存），已跳过画面相近判定」；图像数 > `near_dup_max_images`
    →「图像数 N 超过上限 M，已跳过画面相近判定」。跳过时记 WARNING。
  - `images` 缺 `entropy` / `is_corrupt` 列时按「全部参与」处理（既有
    测试的假扫描结果不一定带这两列）。

- [ ] **Step 4: 运行全部测试确认通过**。

---

### Task 3: 质检项「跨划分场景泄漏」

**Files:**
- Modify: `core/metrics/distribution.py`
- Test: `tests/test_distribution.py`

**Interfaces:**
- Consumes: `build_scene_groups`、`leaked_groups`、`SceneGroups`。
- Produces: D 维度固定 8 个检查项，新项名称 `"跨划分场景泄漏"`，位于
  「跨划分图像泄漏」之后。

- [ ] **Step 1: 写失败测试**

```python
def test_scene_leak_fatal_when_same_video_spans_splits():
    # 10 张图：vid_a_frame0..5 中 3 张 train、3 张 val，其余无来源各异
    # → 命中 6/10 > 5% 且 ≥ 4 张 → "fatal"，findings 6 条
def test_scene_leak_warn_below_fatal_count():
    # 100 张图里仅 2 张同视频分在 train/val → "warn"
def test_scene_leak_pass_when_groups_stay_in_one_split(): ...
def test_scene_leak_na_for_single_split(): ...
def test_scene_leak_detail_mentions_skip_reason():
    # 假扫描结果无 px_samples 属性 → 该项 detail 含「已跳过画面相近判定」
def test_scene_leak_respects_custom_regex():
    # thresholds={"scene_source_regex": r"-\d+$"}，文件名 clipA-1 / clipA-2
    # 分在两个划分 → 非 pass
def test_eight_checks_always(): ...   # 原 test_seven_checks_always 改名并改为 8
```

- [ ] **Step 2: 运行确认失败**。

- [ ] **Step 3: 实现 `_check_scene_leak(images, split_count, groups) -> CheckResult`**
  - `check_distribution` 里调用
    `build_scene_groups(images, getattr(result, "px_samples", None), conf)`。
  - 判级：`ratio_level(命中图数/总图数, 0.0, 0.05, hit_count=命中图数)`。
  - findings 最多 `_MAX_FINDINGS` 条，detail 形如
    `场景组 12（5 张）分布在划分 train/val`。
  - 检查项 detail 形如 `99 个场景组横跨划分，涉及 1398/2946 张图
    （47.5%），验证指标会虚高`；`groups.skipped` 非空时追加在后。
  - 同步更新模块 docstring 与 `check_distribution` docstring 中的
    「7 个检查项」。

- [ ] **Step 4: 运行全部测试确认通过**。若其他测试因 D 维度项数或
  总分变化而失败，逐个核对是否为本次预期变化后更新断言。

---

### Task 4: 清洗规则 `scene_resplit`（计划层）

**Files:**
- Create: `core/cleaning/resplit.py`
- Modify: `config/defaults.py`、`core/cleaning/rules.py`、
  `core/cleaning/plan.py`
- Test: `tests/test_clean_resplit.py`（新建）、`tests/test_clean_rules.py`、
  `tests/test_clean_assemble.py`

**Interfaces:**
- Consumes: `build_scene_groups`。
- Produces:
  - `config.defaults`：`RESPLIT_RATIOS = (0.8, 0.1, 0.1)`、
    `RESPLIT_SEED = 0`。
  - `rules.LEVEL_L0 = "L0"`（只改所在划分目录，内容不变）；注册
    `CleanRule("scene_resplit", "按场景分组重划分", False, LEVEL_L0)`，
    排在注册表末尾。不加入 `ITEM_TO_RULE`。
  - `plan.KIND_MOVE = "move"`（仅用于审计行）。
  - `FileAction.dst_rel: Optional[Path] = None`：None 表示输出路径同
    `rel_path`。
  - `resplit.assign_splits(groups: List[List[int]]) -> Dict[int, str]`：
    返回 img_id → `"train"`/`"val"`/`"test"`。
  - `resplit.plan_resplit(result: object, kept_ids: Set[int], thresholds: Dict) -> Dict[int, Tuple[Path, Optional[Path]]]`：
    img_id → (图片输出相对路径, 标注输出相对路径或 None)。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_clean_resplit.py
def test_assign_keeps_group_together_and_hits_ratio():
    # 100 个 10 图的组 → 每组全在同一划分；train 占比在 0.78..0.82
def test_assign_is_deterministic(): ...        # 两次调用结果相等
def test_assign_single_giant_group():
    # 仅 1 组 50 图 → 全部 "train"，不抛异常
def test_assign_empty(): ...                   # [] → {}

def test_paths_split_inner(tmp_path):
    # images/val/a.jpg 被分到 train → images/train/a.jpg 与 labels/train/a.txt
def test_paths_split_outer(tmp_path):
    # val/images/a.jpg → train/images/a.jpg 与 train/labels/a.txt
def test_paths_flat_layout(tmp_path):
    # images/a.jpg → images/<划分>/a.jpg
def test_paths_keep_existing_alias_dir(tmp_path):
    # 源数据集用 images/valid → 分到 val 的图落在 images/valid/
def test_paths_keep_subdirs(tmp_path):
    # images/train/cam1/a.jpg → images/<划分>/cam1/a.jpg
def test_same_name_collision_gets_split_suffix(tmp_path):
    # images/train/a.jpg 与 images/val/a.jpg（内容不同、同场景组）
    # → 一个保持 a.jpg，另一个为 a__val.jpg，标注同步为 a__val.txt
def test_image_without_label_file(tmp_path):
    # label_path 为空串的图 → 标注输出路径为 None

# tests/test_clean_assemble.py
def test_resplit_off_leaves_dst_rel_none(tmp_path):
    # 默认规则集 → 所有 FileAction.dst_rel is None
def test_resplit_on_moves_image_and_label_together(tmp_path):
    # 启用 scene_resplit：同视频两帧原在 train/val → 两图 dst_rel 同划分，
    # 各自标注的 dst_rel 与图同划分，rule_ids 含 "scene_resplit"
def test_resplit_ignores_dropped_images(tmp_path):
    # 同时启用 near_dup：被删的图 kind 仍为 skip、dst_rel 为 None

# tests/test_clean_rules.py
# 规则数断言 17 → 18；format_rules_table 行数随之更新
```

- [ ] **Step 2: 运行确认失败**。

- [ ] **Step 3: 实现**
  - `assign_splits`：组内 id 升序、组按首 id 排序得到确定的初始顺序 →
    `random.Random(RESPLIT_SEED).shuffle` → 按组大小降序稳定排序 →
    逐组放入「目标占比 − 当前占比」最大的划分。
  - `plan_resplit`：对 `kept_ids` 的子表调用 `build_scene_groups`
    （`px_samples` 取 `getattr(result, "px_samples", None)`，整矩阵
    原样传入，行号仍是 img_id）→ `assign_splits` → 按 img_id 升序生成
    路径，已占用则在文件名主干后加 `__<原划分>`，仍冲突再加
    `_<img_id>`。
  - 目录名：`spec.splits` 里已有该划分则沿用其实际目录名，否则用规范名。
  - `build_plan`：`"scene_resplit" in enabled` 时，对未删除的图与其
    标注填 `dst_rel`；仅当 `dst_rel != rel_path` 时把
    `"scene_resplit"` 加入 `rule_ids`（相同则置回 None）。孤儿标注与
    `data.yaml` 不动。
  - `plan.py` 模块 docstring 的不变量说明补一句重划分。

- [ ] **Step 4: 运行全部测试确认通过**。

---

### Task 5: 落盘与审计

**Files:**
- Modify: `core/cleaning/apply.py`、`ui/worker.py`（仅当
  `summarize_plan` 需要新增计数时）
- Test: `tests/test_clean_apply.py`、`tests/test_clean_report.py`

**Interfaces:**
- Consumes: `FileAction.dst_rel`、`KIND_MOVE`。
- Produces: 审计行
  `{"rule_id": "scene_resplit", "kind": "move", "rel_path": <原相对路径>, "line_no": "0", "old_text": "", "new_text": <新相对路径>}`；
  `stats.by_rule["scene_resplit"]["moved_files"]`。

- [ ] **Step 1: 写失败测试**

```python
def test_moved_image_lands_at_dst_rel(tmp_path):
    # KIND_LINK + dst_rel=images/train/a.jpg（原 images/val/a.jpg）
    # → 产物只在新路径存在；审计含一条 move 行；moved_files == 1
def test_moved_label_rewrite_lands_at_dst_rel(tmp_path):
    # KIND_REWRITE + dst_rel → 改写后的内容写在新路径；
    # 行级审计行的 rel_path 仍为原路径；另有一条 move 行
def test_no_dst_rel_no_move_row(tmp_path): ...
def test_report_csv_lists_moved_files(tmp_path):
    # _clean_report.csv 含 by_rule,scene_resplit.moved_files,<n>
```

- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现**：`_run_one` 与 `_rewrite_label` 的输出路径改为
  `action.dst_rel or action.rel_path`；`dst_rel` 非 None 时追加 move
  审计行并计数。
- [ ] **Step 4: 运行全部测试确认通过**。

---

### Task 6: 命令行与图形界面入口

**Files:**
- Modify: `cli.py`、`ui/config_tab.py`、`ui/app.py`、`ui/worker.py`、
  `core/pipeline.py`（仅当 `inspect_one` 需透传阈值）
- Test: `tests/test_cli.py`、`tests/test_clean_e2e.py`、
  `tests/test_config_tab.py`、`tests/test_worker.py`

**Interfaces:**
- Consumes: `compile_source_regex`、Task 2 的阈值键。
- Produces:
  - 命令行参数 `--scene-regex PATTERN`；非法正则时记 ERROR 并返回退出
    码 2。
  - `inspect_target(..., thresholds: Optional[Dict] = None)`：同一份
    阈值传给清洗前质检、`build_plan`、清洗后复检，并把 `px_samples`
    随缓存保存。
  - `ConfigTab.scene_regex() -> str`（去首尾空白，留空返回空串）。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_clean_e2e.py —— 真实小数据集端到端
def _make_video_dataset(root):
    # images/{train,val,test} 各含 clip1_frame000{0..n}.jpg 的若干帧
    # （同一张底图加轻微噪声），另加若干互不相同的独立图；带 data.yaml
def test_scene_leak_detected_before_clean(tmp_path):
    # 不加 --clean：报告 D 维度「跨划分场景泄漏」非 pass
def test_resplit_removes_scene_leak(tmp_path):
    # --clean --clean-on scene_resplit：产物重新扫描后该项为 pass；
    # clip1 的全部帧在同一划分目录；图像总数不变
def test_resplit_is_reproducible(tmp_path):
    # 两次清洗到不同输出目录，两份产物的相对路径集合完全相同
def test_default_clean_layout_unchanged(tmp_path):
    # 不启用 scene_resplit：产物相对路径集合 == 源数据集（图与标注）
def test_custom_scene_regex_applies_to_check_and_recheck(tmp_path):
    # 文件名 clipA-1/clipA-2 分在两个划分，画面完全不同；
    # 不传正则时该项 pass，传 --scene-regex '-\d+$' 时非 pass；
    # 加 scene_resplit 清洗后复检 pass
def test_invalid_scene_regex_exits_2(tmp_path):
    assert main([str(ds), "--scene-regex", "("]) == 2

# tests/test_config_tab.py
def test_scene_regex_field_default_empty(qapp): ...
def test_scene_regex_field_strips_whitespace(qapp): ...
```

- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现**
  - `cli.py`：解析后先 `compile_source_regex` 校验；构造
    `thresholds = dict(DEFAULT_THRESHOLDS, scene_source_regex=...)`
    贯穿 `inspect_target` → `run_all_dimensions` / `_clean_and_recheck`
    / `_recheck`。更新文件头使用方法，加一条
    `--clean-on scene_resplit` 与 `--scene-regex` 示例。
  - 界面：检测配置页加「视频来源正则」输入框（占位文字：留空使用内置
    规则 `_frame数字` / `_秒数s`）；`ui/app.py` 把它并入阈值，传给
    `worker.run_scan`、`run_plan`、`run_clean` 的复检。点击开始时正则
    非法则弹出错误提示并不启动。
- [ ] **Step 4: 运行全部测试确认通过**。

---

### Task 7: 用真实数据校准阈值并验收

**Files:**
- Modify: `config/defaults.py`（仅当校准结果要求改初值）、
  `docs/superpowers/specs/2026-12-20-scene-resplit-design.md`（回填
  校准后的取值）

- [ ] **Step 1: 校准。** 对
  `yolo_shuichi/ship_scale/bxt_all_marks` 与 `bxt_beilungang` 扫描后，
  统计：pHash 距离 ≤ 12 的候选对数、其中像素确认通过的比例、最终场景
  组数与最大组大小；与 `clean_dataset.py` 的 `build_groups` 划分组对比
  （组数、被它合并而本工具未合并的图对数）。抽看若干「哈希过、像素
  不过」与「像素过」的图对确认判定合理。据此决定是否调整
  `scene_hamming_thresh` / `pixel_diff_tol` / `pixel_match_ratio`。
- [ ] **Step 2: 验收（对应设计文档的 5 条）。** 输出到临时目录：
  1. 两个数据集 `--clean --clean-on scene_resplit` 后复检「跨划分场景
     泄漏」为通过；另用 `clean_dataset.py` 分组逻辑复核并报告残留数。
  2. 不开规则的清洗产物相对路径集合与改动前（本会话临时目录里的
     `*_def` 产物）一致。
  3. 三个划分图像数占比接近 8:1:1。
  4. 重复清洗两次产物一致。
  5. 已由 Task 2 的单测覆盖。
- [ ] **Step 3: 全量测试** `.venv/bin/python -m pytest -q` 全部通过。
