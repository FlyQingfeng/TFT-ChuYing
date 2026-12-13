"""在单张 1280×720 截图上测试原生识别模型。

流程：
1. full-state 识别 HUD / 商店 / 玩家 / 羁绊 / 装备栏，并复用它的棋盘检测结果；
2. 没有 full-state 检测结果时（战斗阶段、HUD 不可用）才回退到 board-pilot；
3. 对每个检测框裁图，跑 heroes.onnx 做英雄身份分类；
4. 对左侧装备栏 10 格裁图，跑 equipment.onnx 做装备分类；
5. 输出 JSON 和叠框图。

单帧模式：
    python -X utf8 native/vision/board/test_frame.py path/to/frame.png
    python -X utf8 native/vision/board/test_frame.py path/to/frame.png --threshold 0.35 --topk 5

常驻模式（供 Electron 调用，进程和模型只加载一次）：
    python -X utf8 native/vision/board/test_frame.py --serve
    每行一个请求：{"id":1,"imagePath":"...","out":"...","threshold":0.35,"topk":5}
    每行一个回复：{"id":1,"result":{...}} 或 {"id":1,"error":"..."}
"""
from __future__ import annotations

import argparse
import ast
import os
import board_review
from forge_model import ForgeMatcher, bench_box
from star_model import StarModel, MODEL as STAR_MODEL
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent
LOCAL = NATIVE / '.local'
MODEL_DIR = HERE / 'model' / 'S19'
OCCUPANCY_MODEL = HERE / 'model' / 'friendly-unit.onnx'
GEOMETRY = HERE / 'geometry.json'
HERO_MODEL = MODEL_DIR / 'heroes.onnx'
HERO_LABELS = MODEL_DIR / 'heroes.labels.json'
EQUIPMENT_MODEL = MODEL_DIR / 'equipment.onnx'
EQUIPMENT_LABELS = MODEL_DIR / 'equipment.labels.json'
FULL_STATE_DIR = HERE.parent / 'full-state'
FULL_STATE_CATALOG = FULL_STATE_DIR / 'catalog.json'
OCR_MODELS = LOCAL / 'models'

# 和 TFTProtocolS18.equipmentRegion 一致：左侧装备栏 10 格，宽 25、高 24、间距 36
EQUIPMENT_SLOTS = [(9, 176 + 36 * index, 34, 200 + 36 * index) for index in range(10)]


class NativeError(RuntimeError):
    """原生识别进程返回错误、超时或退出。"""


class NativeClient:
    """以 NDJSON 与长驻原生 exe 通信；进程在多次请求之间复用。"""

    def __init__(self, name: str, argv: list[str], cwd: Path | None = None):
        self.name = name
        self.argv = argv
        self.cwd = str(cwd) if cwd else None
        self.proc: subprocess.Popen[str] | None = None
        self.lock = threading.Lock()

    def start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        self.proc = subprocess.Popen(
            self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', cwd=self.cwd, bufsize=1,
        )

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def request(self, payload: dict, timeout: float = 120.0) -> dict:
        with self.lock:
            try:
                self.start()
            except Exception as error:
                raise NativeError(f'无法启动 {self.name}: {error}') from error
            proc = self.proc
            assert proc is not None and proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + '\n')
                proc.stdin.flush()
            except Exception as error:
                self.close()
                raise NativeError(f'{self.name} 写入失败: {error}') from error

            reply: list[str] = []
            reader = threading.Thread(target=lambda: reply.append(proc.stdout.readline()), daemon=True)
            reader.start()
            reader.join(timeout)
            if reader.is_alive():
                self.close()
                raise NativeError(f'{self.name} 响应超时（{timeout:.0f} 秒）')
            line = reply[0] if reply else ''
            if not line:
                detail = ''
                try:
                    detail = (proc.stderr.read() or '').strip()
                except Exception:
                    pass
                self.close()
                suffix = f': {detail[:500]}' if detail else ''
                raise NativeError(f'{self.name} 已退出{suffix}')
            try:
                message = json.loads(line)
            except json.JSONDecodeError as error:
                self.close()
                raise NativeError(f'{self.name} 返回了无效 JSON: {error}') from error
            if 'error' in message:
                error = message['error']
                raise NativeError(str(error.get('message', error)) if isinstance(error, dict) else str(error))
            return message['result']


def find_board_pilot(explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise SystemExit(f'找不到 board-pilot.exe: {path}')
        return path
    candidates = [LOCAL / 'board' / 'board-pilot.exe']
    selected = LOCAL / 'selected-runtime.txt'
    if selected.is_file():
        runtime = selected.read_text(encoding='ascii').strip()
        candidates.insert(0, LOCAL / f'bin-{runtime}' / 'board-pilot.exe')
    candidates.extend(sorted(LOCAL.glob('bin-*/board-pilot.exe')))
    return next((path for path in candidates if path.is_file()), None)


def find_full_state(explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise SystemExit(f'找不到 full-state.exe: {path}')
        return path
    candidates = [LOCAL / 'board' / 'full-state.exe']
    selected = LOCAL / 'selected-runtime.txt'
    if selected.is_file():
        runtime = selected.read_text(encoding='ascii').strip()
        candidates.insert(0, LOCAL / f'bin-{runtime}' / 'full-state.exe')
    candidates.extend(sorted(LOCAL.glob('bin-*/full-state.exe')))
    return next((path for path in candidates if path.is_file()), None)


def run_full_state(client: NativeClient | None, image_path: Path) -> tuple[dict | None, str | None]:
    """运行 full-state，读取 HUD / 商店 / 玩家 / 羁绊 / 装备 / 占位。"""
    if client is None:
        return None, '找不到 full-state.exe'
    if not OCR_MODELS.is_dir():
        return None, f'找不到 OCR 模型目录: {OCR_MODELS}'
    if not FULL_STATE_CATALOG.is_file():
        return None, f'找不到 full-state catalog: {FULL_STATE_CATALOG}'
    try:
        result = client.request({
            'version': 1, 'id': 'frame', 'method': 'observe',
            'params': {'imagePath': str(image_path.resolve())},
        })
        player = result.get('player')
        if isinstance(player, dict) and not player.get('rank'):
            for row in player.get('leaderboard', []):
                self_field = row.get('self') or {}
                if self_field.get('status') == 'known' and self_field.get('value') is True:
                    player['rank'] = {
                        'status': 'known', 'value': row.get('row'),
                        'source': 'leaderboard_self_row', 'confidence': 1.0,
                    }
                    break
        return result, None
    except Exception as error:
        return None, str(error)


def run_occupancy(client: NativeClient | None, image_path: Path, threshold: float) -> dict:
    if client is None:
        raise NativeError('找不到 board-pilot.exe，请先运行 native/vision/setup-board-detector.ps1')
    return client.request({
        'version': 1, 'id': 'frame', 'method': 'observe',
        'params': {'imagePath': str(image_path), 'threshold': threshold},
    })


def classifier_size(session: ort.InferenceSession) -> int:
    inputs = session.get_inputs()
    if len(inputs) != 1 or inputs[0].type != 'tensor(float)' or len(inputs[0].shape) != 4:
        raise ValueError('分类模型需要单个 float32 NCHW 输入')
    batch, channels, height, width = inputs[0].shape
    if (isinstance(batch, int) and batch != 1) or channels != 3 or not isinstance(height, int) or height <= 0 or width != height:
        raise ValueError(f'不支持的分类模型输入尺寸: {inputs[0].shape}')
    return height


def preprocess(image: Image.Image, size: int, *, legacy: bool = False) -> np.ndarray:
    """短边缩放、中心裁剪、RGB 0–1。旧版 96/64 权重保留原始取整方式。"""
    image = image.convert('RGB')
    width, height = image.size
    short = min(width, height)
    if legacy:
        scale = size / short
        dims = (max(size, round(width * scale)), max(size, round(height * scale)))
        left, top = ((v - size) // 2 for v in dims)
    else:
        dims = (width * size // short, height * size // short)
        left, top = (round((v - size) / 2) for v in dims)
    resized = image.resize(dims, Image.Resampling.BILINEAR)
    cropped = resized.crop((left, top, left + size, top + size))
    array = np.asarray(cropped, dtype=np.float32) / 255.0
    return array.transpose(2, 0, 1)[None]


class Classifier:
    def __init__(self, model: Path, labels: Path, size: int | None = None):
        if not model.is_file():
            raise SystemExit(f'找不到分类模型: {model}')
        # 分类模型很小；限制线程并关闭自旋，避免常驻模式下和 full-state 的
        # OCR 线程池抢 CPU（实测会把 0.65s 的 OCR 拖到 1.0s）。
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        try:
            options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        except Exception:
            pass
        self.session = ort.InferenceSession(str(model), options, providers=['CPUExecutionProvider'])
        self.size = classifier_size(self.session)
        if size is not None and size != self.size:
            raise ValueError(f'指定尺寸 {size} 与模型输入 {self.size} 不一致')
        self.input_name = self.session.get_inputs()[0].name
        self.labels = json.loads(labels.read_text(encoding='utf-8'))
        outputs = self.session.get_outputs()
        if not self.labels or len(outputs) != 1 or len(outputs[0].shape) != 2 or outputs[0].shape[1] != len(self.labels):
            raise ValueError(f'分类模型输出与标签数量不一致: {model}')
        keys = [row['key'] for row in self.labels]
        if len(set(keys)) != len(keys) or any(row['id'] != i for i, row in enumerate(self.labels)):
            raise ValueError(f'标签 key 重复或 id 顺序错误: {labels}')
        meta = self.session.get_modelmeta().custom_metadata_map
        self.legacy = self.size in (64, 96) and 'preprocessing' not in meta
        if 'names' in meta:
            names = ast.literal_eval(meta['names'])
            # 已发布的 67 类纠错模型只保留了前 56 类的元数据。
            count = 56 if self.legacy and self.size == 96 and len(keys) == 67 and len(names) == 56 else len(keys)
            if names != dict(enumerate(keys[:count])):
                raise ValueError(f'分类模型类别与标签顺序不一致: {labels}')

    def topk(self, image: Image.Image, k: int = 3) -> list[dict]:
        output = self.session.run(None, {self.input_name: preprocess(image, self.size, legacy=self.legacy)})[0][0]
        output = np.asarray(output, dtype=np.float64)
        if output.min() < 0 or abs(float(output.sum()) - 1.0) > 1e-3:
            output = np.exp(output - output.max())
            output /= output.sum()
        order = np.argsort(output)[::-1][:k]
        return [
            {
                'id': int(index),
                'key': self.labels[index]['key'],
                'name': self.labels[index]['name'],
                'score': round(float(output[index]), 4),
            }
            for index in order
        ]


def clamp_box(box: list[float], width: int, height: int, padding: int = 6) -> tuple[int, int, int, int]:
    left = max(0, int(box[0]) - padding)
    top = max(0, int(box[1]) - padding)
    right = min(width, int(box[2]) + padding)
    bottom = min(height, int(box[3]) + padding)
    return left, top, max(left + 1, right), max(top + 1, bottom)


def font(size: int) -> ImageFont.ImageFont:
    for name in ('msyh.ttc', 'simhei.ttf', 'arial.ttf'):
        path = Path('C:/Windows/Fonts') / name
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def annotate(image: Image.Image, detections: list[dict], equipment: list[dict]) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    label_font = font(14)
    for detection in detections:
        left, top, right, bottom = detection['xyxy']
        mapped = detection.get('slot') is not None
        color = (88, 245, 204) if mapped else (255, 186, 110)
        draw.rectangle((left, top, right, bottom), outline=color, width=2)
        top_prediction = detection.get('heroes', [{}])[0] if detection.get('heroes') else {}
        text = detection.get('slot') or '?'
        if detection.get('forge'):
            text += ' ' + detection['forge']['name']
        elif top_prediction:
            text += f" {top_prediction.get('name', '?')} {top_prediction.get('score', 0):.2f}"
        x = max(2, min(left, canvas.width - 180))
        y = max(2, top - 18)
        draw.rectangle((x, y, x + 178, y + 16), fill=(12, 20, 32))
        draw.text((x + 3, y + 1), text, fill=color, font=label_font)
    for item in equipment:
        left, top, right, bottom = item['box']
        draw.rectangle((left, top, right, bottom), outline=(88, 245, 204), width=1)
        prediction = item.get('predictions', [{}])[0] if item.get('predictions') else {}
        if prediction:
            draw.text((right + 3, top), f"{prediction.get('name')} {prediction.get('score'):.2f}",
                      fill=(232, 240, 247), font=label_font)
    return canvas


class Pipeline:
    """模型和原生进程只初始化一次，可在常驻模式下处理多帧。"""

    def __init__(self, board_pilot: Path | None, full_state_exe: Path | None):
        self.recovery = None
        self.multiview = False
        if os.environ.get('TFT_S19_RECOVERY') == '1':
            import candidate_recovery
            if not board_pilot or not os.getenv('TFT_REVIEW_MODEL') or os.getenv('TFT_BASELINE') == '1':
                raise ValueError('S19 recovery requires board-pilot and an explicit candidate model')
            candidate_recovery.check_pair(Path(os.environ['TFT_REVIEW_MODEL']))
            self.recovery = candidate_recovery
            self.multiview = os.environ.get('TFT_S19_MULTIVIEW') == '1'
        self.full_state = NativeClient(
            'full-state',
            [str(full_state_exe), str(OCR_MODELS), str(OCCUPANCY_MODEL), str(GEOMETRY), str(FULL_STATE_CATALOG)],
            cwd=FULL_STATE_DIR,
        ) if full_state_exe else None
        if self.full_state is not None:
            try:
                self.full_state.start()  # 先加载 OCR 模型和模板，和分类器初始化并行
            except Exception:
                pass
        self.occupancy = NativeClient(
            'board-pilot',
            [str(board_pilot), str(OCCUPANCY_MODEL), str(GEOMETRY)],
        ) if board_pilot else None
        review = Path(os.environ.get('TFT_REVIEW_MODEL') or MODEL_DIR / 'review')
        self.upgraded = os.environ.get('TFT_BASELINE') != '1'
        if self.upgraded and (review/'heroes.onnx').is_file():
            self.hero_classifier = Classifier(review/'heroes.onnx', review/'heroes.labels.json')
        else:
            self.hero_classifier = Classifier(HERO_MODEL, HERO_LABELS)
        star_path = review/'stars.npz' if (review/'stars.npz').exists() else STAR_MODEL
        self.stars = StarModel(star_path) if self.upgraded and star_path.exists() else None
        self.forges = ForgeMatcher() if self.upgraded else None
        self.equipment_classifier = Classifier(EQUIPMENT_MODEL, EQUIPMENT_LABELS)

    def close(self) -> None:
        if self.full_state is not None:
            self.full_state.close()
        if self.occupancy is not None:
            self.occupancy.close()

    def _zoom_scores(self, source, proposal):
        # Scale about the box centre, so the same slot must be recovered.
        left, top, right, bottom = proposal['xyxy']
        cx, cy = (left + right) / 2, (top + bottom) / 2
        scores = []
        with tempfile.TemporaryDirectory() as folder:
            for i, scale in enumerate(self.recovery.ZOOMS):
                path = Path(folder) / f'zoom-{i}.png'
                inv = 1 / scale
                source.transform(source.size, Image.Transform.AFFINE,
                                 (inv, 0, cx*(1-inv), 0, inv, cy*(1-inv)),
                                 Image.Resampling.BILINEAR).save(path, compress_level=1)
                raw = run_occupancy(self.occupancy, path, self.recovery.LOW)
                scores.append(self.recovery.zoom_match(proposal, raw.get('detections', []), scale))
        return scores

    def analyze(self, image_path: Path, out_path: Path, threshold: float, topk: int) -> dict:
        started = time.perf_counter()
        source = Image.open(image_path).convert('RGB')
        decode_ms = (time.perf_counter() - started) * 1000
        temp_path: Path | None = None
        if source.size != (1280, 720):
            # 原生检测固定要求 1280×720；检测和分类都使用缩放后的同一张图
            source = source.resize((1280, 720), Image.LANCZOS)
            temp_file = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
            temp_path = Path(temp_file.name)
            temp_file.close()
            source.save(temp_path)
            detection_image = temp_path
        else:
            detection_image = image_path

        recovery = self.recovery if self.recovery and threshold == self.recovery.HIGH else None
        weak = []
        recovery_error = None
        occupancy_result: dict | None = None
        try:
            full_state, full_state_error = run_full_state(self.full_state, detection_image)
            detections = [dict(d) for d in (full_state or {}).get('boardDetections') or []]
            if not detections:
                # 战斗阶段或 HUD 不可用时 full-state 不检测棋盘，再回退到 board-pilot。
                try:
                    occupancy_result = run_occupancy(self.occupancy, detection_image, threshold)
                    detections = occupancy_result.get('detections', [])
                except Exception as error:
                    if full_state is None:
                        full_state_error = full_state_error or str(error)
            if recovery:
                try:
                    weak = run_occupancy(self.occupancy, detection_image, recovery.LOW).get('detections', [])
                except NativeError as error:
                    recovery_error = str(error)
        finally:
            if temp_path:
                temp_path.unlink(missing_ok=True)

        def merged(zone):
            cells = {k:dict(v) for k,v in (full_state or {}).get(zone,{}).items()}
            for k,v in (occupancy_result or {}).get(zone,{}).items():
                if k not in cells or (cells[k]['status'] != 'occupied' and v['status'] == 'occupied'):
                    cells[k] = dict(v)
            return cells

        board, bench = merged('board'), merged('bench')

        classify_started = time.perf_counter()
        visible_traits = {t['name'] for t in ((full_state or {}).get('traits') or {}).get('observedActive', [])}
        frame = board_review.digest(image_path)
        mapped = {d.get('slot') for d in detections}
        if self.forges:
            self.forges.load_reviews(board_review.STORE, board_review.read_index().values(), frame)
            for slot, pos in board_review.layout['bench'].items():
                cell = bench.get(slot,{})
                if cell.get('healthBar'):
                    continue
                hit = next((d for d in detections if d.get('slot') == slot),None)
                box = clamp_box(hit['xyxy'],source.width,source.height) if hit else bench_box(slot,pos)
                forge = self.forges.match(source.crop(box))
                if not forge:
                    continue
                if not hit:
                    hit = dict(slot=slot,xyxy=box,source='forge',score=0)
                    detections.append(hit)
                hit.update(forge=forge, heroes=[], cropBox=list(box))
                bench[slot] = dict(status='occupied', source='forge', forge=forge)
        for slot, cell in {**board, **bench}.items():
            bar = cell.get('healthBar')
            if not bar or cell.get('status') != 'occupied':
                continue
            if self.stars:
                tier = self.stars.predict(source,bar)
                if tier:
                    cell['star'] = tier
            if self.upgraded and slot not in mapped:
                # Health-only slots are separate from actual YOLO confidence.
                detections.append(dict(slot=slot,xyxy=board_review.fallback_box(slot,bar),
                                       source='healthBar',score=0))
        extra = []
        if recovery:
            extra = list(recovery.proposals(weak, detections, {**board, **bench}))
        if recovery and self.multiview:
            from collections import Counter
            counts = Counter(d.get('slot') for d in detections)
            cells = {**board, **bench}
        for detection in detections + extra:
            if detection.get('forge'):
                continue
            left, top, right, bottom = clamp_box(detection['xyxy'], source.width, source.height)
            detection['cropBox'] = [left,top,right,bottom]
            ranked = self.hero_classifier.topk(source.crop((left,top,right,bottom)), max(2,topk))
            if (detection.get('slot') or '').startswith('R'):
                for hero in ranked:
                    hero['matchingTraits'] = sorted(visible_traits.intersection(board_review.traits.get(hero['key'],[])))
            detection['heroes'] = ranked[:topk]
            detection['uncertain'] = (ranked[0]['score'] < .65 or ranked[0]['score'] - ranked[1]['score'] < .40
                                      or detection.get('source') == 'healthBar')

            if not recovery:
                continue
            slot = detection.get('slot') or ''
            cell = (board if slot.startswith('R') else bench).get(slot, {})
            if detection.get('source') == 'lowScoreRecovery':
                if not recovery.confident(ranked):
                    continue
                try:
                    scores = self._zoom_scores(source, detection)
                except (NativeError, OSError) as error:
                    recovery_error = str(error)
                    continue
                if not recovery.confirm_occupancy(detection, scores):
                    continue
                detection['occupancyChecks'] = scores
                cell.update(status='occupied', source='lowScoreRecovery', reason='lowScoreRecovery')
                detections.append(detection)
                continue
            if detection.get('source') == 'healthBar':
                detection['uncertain'] = not recovery.accept_bar(cell, ranked)
            if self.multiview and (recovery.eligible(detection, cells, counts) or
                                   recovery.check_bar_view(detection, cells, counts)):
                view_boxes = recovery.view_boxes(detection['cropBox'], source.width, source.height)
                views = [self.hero_classifier.topk(source.crop(box), 2) for box in view_boxes]
                detection['multiView'] = [
                    {'box': list(view_box), 'predictions': view_ranked}
                    for view_box, view_ranked in zip(view_boxes, views)
                ]
                dual = cell.get('healthBar') and recovery.eligible(detection, cells, counts)
                detection['multiViewAccepted'] = recovery.accept_multiview(ranked, views) or bool(
                    dual and recovery.corroborated(ranked, views))
                if detection['multiViewAccepted']:
                    detection['uncertain'] = False

        equipment = []
        for index, box in enumerate(EQUIPMENT_SLOTS):
            crop = source.crop(box)
            # 装备栏是暗底方格；和采集器一样，亮度不超过 23 视为空槽
            if int(np.asarray(crop).max()) <= 23:
                continue
            equipment.append({
                'slot': f'SLOT_{index + 1}', 'box': list(box),
                'predictions': self.equipment_classifier.topk(crop, topk),
            })
        classify_ms = (time.perf_counter() - classify_started) * 1000

        annotate_started = time.perf_counter()
        annotated = annotate(source, detections, equipment)
        output = out_path
        output.parent.mkdir(parents=True, exist_ok=True)
        annotated.save(output, quality=92)
        annotate_ms = (time.perf_counter() - annotate_started) * 1000

        return {
            'frame': frame, 'labels': board_review.current(frame),
            'models': {'heroClasses':len(self.hero_classifier.labels), 'starClassifier':bool(self.stars)},
            'image': str(image_path.resolve()),
            'width': source.width, 'height': source.height,
            'board': board,
            'bench': bench,
            'detections': detections,
            'equipment': equipment,
            'fullState': full_state,
            'fullStateError': full_state_error,
            **({'recoveryError': recovery_error} if recovery else {}),
            'annotated': str(output.resolve()),
            'timings': {
                'occupancy': (occupancy_result or {}).get('timings', {}),
                'fullState': (full_state or {}).get('timings', {}),
                'python': {
                    'decodeMs': round(decode_ms, 1),
                    'classifyMs': round(classify_ms, 1),
                    'annotateMs': round(annotate_ms, 1),
                    'totalMs': round((time.perf_counter() - started) * 1000, 1),
                },
            },
        }


def serve(pipeline: Pipeline) -> None:
    """常驻模式：stdin 逐行请求，stdout 逐行回复。"""
    latest = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get('id')
            if 'review' in request:
                result = board_review.review(latest, request['review'])
            else:
                out = request.get('out')
                if not out:
                    raise ValueError('缺少 out 输出路径')
                result = pipeline.analyze(
                    Path(request['imagePath']), Path(out),
                    float(request.get('threshold', 0.35)), int(request.get('topk', 5)),
                )
                latest = result
            reply = {'id': request_id, 'result': result}
        except Exception as error:
            reply = {'id': request_id, 'error': str(error)}
        sys.stdout.write(json.dumps(reply, ensure_ascii=False, separators=(',', ':')) + '\n')
        sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', nargs='?', type=Path)
    parser.add_argument('--threshold', type=float, default=0.35)
    parser.add_argument('--topk', type=int, default=3)
    parser.add_argument('--exe', help='board-pilot.exe 路径')
    parser.add_argument('--full-state-exe', help='full-state.exe 路径')
    parser.add_argument('--out', type=Path, help='叠框图输出路径')
    parser.add_argument('--serve', action='store_true', help='常驻模式：逐行读取 JSON 请求')
    args = parser.parse_args()
    if not args.serve and args.image is None:
        parser.error('单帧模式需要图片路径')

    pipeline = Pipeline(find_board_pilot(args.exe), find_full_state(args.full_state_exe))
    if pipeline.full_state is None and pipeline.occupancy is None:
        pipeline.close()
        raise SystemExit('找不到 full-state.exe / board-pilot.exe，请先运行 native/vision/setup-board-detector.ps1')
    try:
        if args.serve:
            serve(pipeline)
            return
        output = args.out or HERE / 'runs' / 'test-frame' / f'{args.image.stem}-annotated.jpg'
        result = pipeline.analyze(args.image, output, args.threshold, args.topk)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        pipeline.close()


if __name__ == '__main__':
    main()
