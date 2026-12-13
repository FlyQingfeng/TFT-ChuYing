# S19 棋盘 / 备战席棋子占位检测

从 `TFT-Vision-Screenshot-Lab` 精简合并进来的生产检测链路。它只做一件事：输入一张 1280×720 的 TFT 客户区截图，输出棋盘 28 格和备战席 9 格是否有己方棋子，以及每个 YOLO 预测框的屏幕坐标。

- 只检测占位（`friendly_unit`），不识别英雄身份、星级或装备；
- 不读游戏进程、不点击、不发送输入；
- `occupied` 表示检测框成功落格，`unknown` 不代表空格；
- 英雄身份仍由主工程原版右键详情识别，数据采集模式会把两者合并成弱标签。

## 目录

```text
native/vision/
  board_pilot.cpp                 原生检测程序（NDJSON stdin/stdout）
  setup-board-detector.ps1        编译 board-pilot 并安装到 .local
  board/
    geometry.json                 1280×720 棋盘 / 备战席参考点和 ROI
    model/friendly-unit.onnx      512×512 FP32 ONNX（YOLO11n）
    dataset/                      750×390 ROI 训练集（train/val/test + YOLO 标签）
    eval/
      truth.json                  验证 / 测试帧的人工赋格真值
      images/                     6 张 val/test 全帧截图
      evaluate.py                 阈值选择、格子指标和报告
      reference-summary.json      合并前的参考指标
    train.py                      训练 + 导出 ONNX
    requirements.txt
```

## 构建

需要主工程 `native/vision/.local` 里已有的 ONNX Runtime SDK 和 JSON 头文件（由 `native/vision/setup.ps1` 准备）：

```powershell
# 只构建棋盘检测器
.\native\vision\setup-board-detector.ps1

# 或者构建全部原生程序（tft-vision + board-pilot）
.\native\vision\setup.ps1 -Runtime directml
```

脚本会编译 `board_pilot.cpp`，把 `board-pilot.exe` 和 CPU ONNX Runtime DLL 放到 `native/vision/.local/board/`。默认使用已有的 LLVM-MinGW 编译器；换机器时可用 `-Compiler`、`-Ninja` 指定。

也可以直接用 CMake 构建 `board-pilot` 目标；`setup-board-detector.ps1` 内部使用的是 `native/vision/.local/build-board`：

```powershell
cmake --build native/vision/.local/build-board --target board-pilot
```

## 协议

每行一个 JSON 请求：

```json
{"version":1,"id":"demo","method":"observe","params":{"imagePath":"D:/path/frame.png","threshold":0.35}}
```

响应：

```json
{"version":1,"id":"demo","result":{"board":{...},"bench":{...},"detections":[...],"timings":{...}}}
```

- `params.imagePath`：1280×720 的 PNG/JPG/BMP 全帧截图；
- `params.threshold`：默认 0.25；留出评估选出的工作阈值是 0.35；
- `board`：`R1_C1` ~ `R4_C7`；`bench`：`SLOT_1` ~ `SLOT_9`；
- `detections[]`：`score`、`xyxy`（原图像素）、`slot`（落格或 null）、`unmappedReason`；
- 结果固定 `authoritative:false`，不能用来覆盖生产虚拟棋盘。

## 训练

```powershell
$env:PYTHONUTF8 = '1'
python -m pip install -r native/vision/board/requirements.txt
python native/vision/board/train.py
```

默认从 `yolo11n.pt` 开始，512×512、CPU、36 轮，训练集 / 验证集 / 测试集为 15 / 3 / 3 帧（82 / 23 / 35 个标注占位）。训练输出在 `board/runs/friendly-unit/`，ONNX 会覆盖 `board/model/friendly-unit.onnx`。

首次训练如果本地没有基础权重，Ultralytics 会自动下载 `yolo11n.pt`；离线环境可把权重放到 `board/model/yolo11n.pt`，或通过 `--base` / `YOLO_BASE` 指定。

身份分类原型使用数据采集导出的槽位裁图：

```powershell
npm run data:export
python native/vision/board/train_identity.py --val-match <对局目录名>
```

结果和限制见 [英雄身份分类器原型结果](../../../docs/IDENTITY_CLASSIFIER_EXPERIMENT.md)。

数据是 750×390 的棋盘 + 备战席 ROI，标签是单类 `friendly_unit`。新增数据时保持同样的 ROI 和 YOLO 标注格式即可。

## 单帧测试

`test_frame.py` 在一张 1280×720 截图上同时跑：

1. `full-state.exe`：回合、阶段、金币、等级、经验、商店、玩家血量 / 排名、羁绊、装备栏、棋盘占位；
2. 优先复用 `full-state` 的棋盘检测框；战斗阶段或 HUD 不可用时才回退到 `friendly-unit.onnx` 的 board-pilot；
3. 默认用 `S19/review/heroes.onnx` 分类，血条补出的候选单独标记；
4. `S19/equipment.onnx` 对左侧装备栏 10 格做装备分类；
5. 输出 JSON 和叠框图。

```powershell
python -X utf8 native/vision/board/test_frame.py D:\path\frame.png --threshold 0.35 --topk 3
# 或
npm run board:test-frame -- D:\path\frame.png --topk 3
```

常驻模式供 Electron 使用：Python、OCR 模型、分类器和两个原生 exe 只初始化一次，
每次识别通过一行 JSON 请求 / 回复复用同一批进程：

```powershell
python -X utf8 native/vision/board/test_frame.py --serve
# stdin:  {"id":1,"imagePath":"...","out":"...","topk":5}
# stdout: {"id":1,"result":{...}} 或 {"id":1,"error":"..."}
```

OCR 会按 ROI 的内容宽度分组推理（短数字用 96/128 宽，文本最多 192 宽），
只有回合和堆叠数量等对单个数字敏感的区域保留完整 320 宽；低置信结果会用
完整宽度重跑一次。

输出：

- `fullState`：回合 / 阶段 / 金币 / 等级 / 经验 / 商店 / 玩家 / 羁绊 / 装备栏；
- `board` / `bench`：28 / 9 格占位；
- `detections[]`：YOLO 框、落格、`heroes[]` 分类候选；
- `equipment[]`：装备栏非空槽位的分类候选；
- 同目录下 `runs/test-frame/*-annotated.jpg` 或 `--out` 指定的叠框图；
- `timings`：占位检测和全字段识别耗时。

当前测试页英雄模型 67 类（原版 56 类）、装备模型 14 类；训练集里没有的英雄 / 装备会被猜成其他类别，低置信度只能说明“不确定”，不能当成正确身份。

## 评估

```powershell
$env:PYTHONUTF8 = '1'
python native/vision/board/evaluate.py
python native/vision/board/evaluate.py --image D:/path/frame.png
```

- 阈值只在 val 上按格子 F1 选择，再在 test 上报告；
- 指标是格子命中 / 漏检 / 误报，不是框 IoU mAP；
- 测试集是同一留出对局的三个画面，不代表跨对局、跨皮肤或战斗移动准确率。

合并前的参考结果见 `eval/reference-summary.json`：阈值 0.35，测试 3 帧，棋盘 17 命中 / 5 漏检、备战席 12 命中 / 1 漏检、误报 0。

## 限制

- 只支持 1280×720 参考布局的 S19/S18 标准模式；
- 不验证是否在己方棋盘、是否战斗中、是否被遮挡；
- 单位朝向、装备特效、战斗移动和不同棋盘皮肤仍需更多对局样本；
- 不要把模型预测直接当作人工标注再训练，会形成确认偏差；
- 主工程「数据采集」模式会把整帧、ROI、槽位裁图和弱标签写到 `collected/`，用于持续补数据。


## 棋盘纠错与复测

在开发版「原生识别测试」页点击「重新训练」，可查看本地标注统计并打开纠错目录。点「开始训练」后，后台 Python 进程用当前标注重新训练英雄分类层、星级分类器，使用同一批留出英雄裁图比较当前版本和候选版本。运行期间可以关闭弹窗，退出应用会中止训练。若缺少 onnx，使用与识别进程相同的 Python 安装训练依赖，项目内的 native/vision/.local/review-deps 也会加入训练进程的模块搜索路径。

候选版本保存到 `dataset-export/review-model/runs/<时间戳>/`。点「启用新模型」才会切换测试页权重并重新识别当前图片。「切回上一版」可以撤销切换。版本选择记录在 `runs/versions.json`，只影响测试页的 Python 进程，不改动自动对局逻辑。若标注在训练后更改，需要重新训练再启用。

开发版「原生识别测试」中点击棋子再点「纠错」，或点击暗格补录漏检。空白字段不参与对应分类器训练。装备未确认与确认无装备分别保存为 null 和空数组。错误落格可把原格标空，再在正确位置补录。原始预测保留在「截图与数据」里。

「保存并导出」把原始截图和 1280×720 坐标系的裁图写入本机 `dataset-export/board-review/<截图 SHA-256>/`，整个批次的当前标签写入 `index.jsonl`。同图同格再次保存会更新记录，撤销会移除索引记录并保留图片。此目录已被 Git 忽略。只有定位到血条且明确填写星级的样本才生成训练用星标。新标注默认用于训练，请勿用留出对局做纠错训练。装备和空格标签保留备查，以下命令只重训英雄分类层与星级分类器。

英雄分类层基于冻结的 YOLO 特征，用原训练集、已确认录像与人工纠错重新拟合。星级分类器在血条左侧比对 14×15 像素徽标，基础样本为一星 4、二星 4、三星 1、非徽标 27。无法判断时保留原生颜色规则的结果。三帧识别仅对同回合、同阶段、同格且前两帧高分一致的英雄做辅助判断，要求末帧前三名仍有该英雄。仅在末帧星级缺失时补星。羁绊匹配供人工核对。

在项目根目录使用装有 `onnx`、`onnxruntime`、`numpy`、`pillow` 的 Python。需有原 `dataset-export/native-recognition` 切分和已确认录像清单。新权重输出到 `dataset-export/review-model`，不会覆盖已启用的模型。

```powershell
python -X utf8 -B native/vision/board/train_review.py
python -X utf8 -B native/vision/board/star_model.py
$env:TFT_REVIEW_MODEL = (Resolve-Path dataset-export/review-model).Path
python -X utf8 -B native/vision/board/evaluate_review.py
# 如果另有实验仓库的留出参考图，可以加下列参数
python -X utf8 -B native/vision/board/evaluate_review.py --reference ../TFT-Vision-Screenshot-Lab/full-state/unit-s19/blind/reference.json
```

同一终端启动开发版可试用该目录。取消 `TFT_REVIEW_MODEL` 后重启使用随项目发布的测试权重。设置 `TFT_BASELINE=1` 后重启可恢复原版测试流程。

本次复测的 813 张留出英雄裁图命中由 549 提升到 554，验证集均为 291/319。测试标签包含弱标注。另一个留出对局的两张整帧里，英雄均为 21/25，星级从 22/29 提升到 29/29。两帧来自同一回合，不能推断跨局准确率。新增类别的训练图不充当测试集。

### 备战席锻造器

原生测试页在无血条的备战席格子先做锻造器外观匹配。匹配成功保留占位、跳过英雄分类。纠错中支持基础装备、成装、神器装备、辅助装以及类型未确认。标注保存为 `forgeType`，不带英雄、星级和装备标签。其他截图识别时会读取已确认的锻造器裁图作为参考，撤销后下次识别即失效。相似度是外观匹配分数，不是分类准确率。

`forge_model.py` 的内置参考来自三张基础装备锻造器裁图和一张仅确认有锻造器的原图。后三个具体种类需要补充人工确认样本。外观相同或近似时保留类型未确认。截图 `tft_20261211_132635_536.png` 是参考图，不计入独立验证。
