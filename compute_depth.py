import argparse
import json
import os
import pickle
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Optional

import attrs
import click
import cv2
import numpy as np
import pandas as pd
import torch
from loguru import logger
from tqdm import tqdm

from benchmark_pipelines.scores.transfer_bench.utils import (
    numpy_array_to_video_bytes,
    read_video,
    safe_resize,
    should_compute,
    write_video,
)
from models import dover, grounded_sam_v2
from schemas import eff_segmentation

# ==================== MoGe 依赖 ====================
from models.MoGe.moge.model.v2 import MoGeModel

MOGE_MODEL_PATH = "/mnt/nvme0n1p1/Stephen_GONG/physical-ai-bench/transfer/checkpoint/moge2/moge2.pt"


# ------------------- MoGe 包装器 -------------------
class MoGeDepthWrapper:
    """
    封装 MoGeModel 以适配原本的 VideoDepthAnything 接口。
    
    修改说明:
    使用【线性归一化反转】替代倒数，解决远处细节丢失问题。
    Output = 1.0 - (Depth - min) / (max - min)
    
    效果:
    - 近处 (Min Depth) => 1.0 (白色/大数值)
    - 远处 (Max Depth) => 0.0 (黑色/小数值)
    - 中间区域线性过渡，保留远景细节。
    """
    def __init__(self, max_depth=150.0, min_depth=0.5):
        self.model = None
        self.device = None
        # 设定截断范围 (米)
        # 自动驾驶场景通常关注 0.5m 到 80m/100m 范围
        self.max_depth = max_depth 
        self.min_depth = min_depth

    def setup(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading MoGe model from {MOGE_MODEL_PATH} to {self.device}...")
        self.model = MoGeModel.from_pretrained(MOGE_MODEL_PATH).to(self.device)
        self.model.eval()

    def generate(self, video_array: np.ndarray) -> np.ndarray:
        """
        Input: video_array (T, H, W, 3) RGB uint8
        Output: depth_array (T, H, W) normalized [0.0, 1.0]
        """
        T, H, W, C = video_array.shape
        depth_frames = []

        # 预先计算 Log 的边界，避免循环中重复计算
        log_min = np.log(self.min_depth)
        log_max = np.log(self.max_depth)
        log_range = log_max - log_min

        with torch.no_grad():
            for t in range(T):
                frame = video_array[t]
                
                img_tensor = torch.from_numpy(frame.astype(np.float32) / 255.0)
                img_tensor = img_tensor.permute(2, 0, 1).to(self.device)

                output = self.model.infer(img_tensor)
                
                if "depth" in output:
                    metric_depth = output["depth"]
                    
                    # 1. 处理 NaN/Inf，并截断范围 [min, max]
                    metric_depth = torch.nan_to_num(metric_depth, posinf=self.max_depth, nan=self.max_depth)
                    metric_depth = torch.clamp(metric_depth, min=self.min_depth, max=self.max_depth)
                    
                    # 2. 对数变换 (Log Transform)
                    # log_depth 范围: [log_min, log_max]
                    log_depth = torch.log(metric_depth)
                    
                    # 3. 归一化 (Normalize)
                    # depth_norm 范围: [0.0, 1.0] (0=近, 1=远)
                    depth_norm = (log_depth - log_min) / log_range
                    
                    # 4. 反转 (Invert)
                    # inv_depth 范围: [1.0, 0.0] (1=近, 0=远)
                    # 此时近处的差异被Log放大，细节会更清晰，不会死白
                    inv_depth = 1.0 - depth_norm

                    inv_depth = torch.clamp(inv_depth, 0.0, 1.0)
                    depth_np = inv_depth.detach().cpu().numpy()
                    
                    if depth_np.ndim == 3:
                        depth_np = depth_np.squeeze(0)
                        
                    depth_frames.append(depth_np)
                else:
                    logger.warning(f"Frame {t}: No depth key in MoGe output.")
                    depth_frames.append(np.zeros((H, W)))

        return np.array(depth_frames)
# ------------------- 单机工具函数 -------------------
def get_world_size() -> int:
    return 1


def get_rank() -> int:
    return 0


def print0(*args, **kwargs):
    """仅在 rank 0（唯一进程）打印"""
    print(*args, **kwargs)


def dist_init() -> None:
    """单机环境下不需要初始化分布式，只关闭 tokenizer 并行警告"""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def distribute_list_to_rank(tasks):
    """单机直接返回完整列表"""
    return tasks


def gather_list_of_dict(data):
    """单机直接返回原始数据"""
    return data


# ------------------- 常量 -------------------
METRICS = [
    "dover_tech_score",
    "blur_ssim",
    "blur_mse",
    "canny_f1_score",
    "canny_precision",
    "canny_recall",
    "depth_si_rmse",
    "seg_m_iou",
    "seg_recall",
]


# ------------------- 辅助函数 -------------------
def extract_video_id_from_pred_filename(pred_filename: str) -> str:
    if "__" in pred_filename:
        return pred_filename.split("__")[0]
    return pred_filename.replace(".mp4", "")


def get_seg_pkl_path_from_video_id(gt_directory: str, video_id: str) -> str:
    return os.path.join(gt_directory, "sam2_pkls", f"{video_id}.pkl")


def get_depth_npy_path_from_video_id(gt_directory: str, video_id: str) -> str:
    return os.path.join(gt_directory, "depth_npzs", f"{video_id}.npz")

# new test
def get_depth_mp4_path_from_video_id(gt_directory: str, video_id: str) -> str:
    return os.path.join(gt_directory, "my_depth_mp4s", f"{video_id}.mp4")

@attrs.define
class Task:
    pred_video_uuid: str
    pred_video_file: str
    gt_video_file: str
    video_caption_file: str
    pred_resized_video_file: str = ""
    force_recompute_gt_seg: bool = False
    force_recompute_gt_depth: bool = False

    fps: int = 0
    pred_fps: int = 0
    video_shape: tuple[int, int, int] | None = None
    gt_video_array: np.ndarray | None = None
    pred_video_array: np.ndarray | None = None
    pred_resized_video_array: np.ndarray | None = None
    gt_seg_dicts: list | None = None
    pred_seg_dicts: list | None = None

    gt_segmentation_pkl_file: str = ""
    gt_depth_npy_file: str = ""
    gt_depth_mp4_file: str = "" # new test

    pred_segmentation_pkl_file: str = ""
    pred_segmentation_mp4_file: str = ""
    pred_depth_mp4_file: str = ""
    pred_blur_mp4_file: str = ""
    pred_canny_mp4_file: str = ""

    max_frames: int | None = 121
    caption: str | None = None

    # metric fields
    dover_tech_score: float | None = None
    dover_tech_score_gt: float | None = None
    canny_f1_score: float | None = None
    canny_precision: float | None = None
    canny_recall: float | None = None
    blur_ssim: float | None = None
    blur_mse: float | None = None
    depth_si_rmse: float | None = None
    seg_m_iou: float | None = None
    seg_recall: float | None = None


# ------------------- 视频加载 -------------------
def load_video_single_task(task: Task) -> Task:
    gt_frames, gt_fps = read_video(task.gt_video_file, task.max_frames)
    pred_frames, pred_fps = read_video(task.pred_video_file, task.max_frames)

    task.video_shape = gt_frames.shape[:3]
    task.max_frames = gt_frames.shape[0]
    task.fps = int(gt_fps)
    task.pred_fps = int(pred_fps)
    task.gt_video_array = gt_frames
    task.pred_video_array = pred_frames
    return task


def load_videos(tasks: list[Task]) -> list[Task]:
    """顺序加载所有视频（单线程）"""
    loaded = []
    for t in tqdm(tasks, desc="加载视频"):
        loaded.append(load_video_single_task(t))
    return loaded


# ------------------- 视频尺寸对齐 -------------------
def resize_video_single_task(task: Task) -> Task:
    T_gt = task.max_frames
    T_pred = task.pred_video_array.shape[0]

    gt_frames = task.gt_video_array
    pred_frames = task.pred_video_array
    task.pred_video_array = None  # 释放原始数据

    if T_pred > T_gt:
        pred_frames = pred_frames[:T_gt]

    if gt_frames.shape[:3] != pred_frames.shape[:3]:
        interpolation = (
            cv2.INTER_LINEAR if gt_frames.shape[1] > pred_frames.shape[1] else cv2.INTER_AREA
        )
        pred_frames = safe_resize(
            pred_frames,
            gt_frames.shape[2],
            gt_frames.shape[1],
            interpolation=interpolation,
        )
        task.pred_resized_video_array = pred_frames
        write_resized_video(task)
    else:
        task.pred_resized_video_file = task.pred_video_file
        task.pred_resized_video_array = pred_frames

    del pred_frames
    return task


def write_resized_video(task: Task) -> None:
    if not task.pred_resized_video_file:
        logger.warning("Saving pred_resized_video skipped, no path specified.")
    else:
        write_video(task.pred_resized_video_array, task.pred_resized_video_file, fps=task.pred_fps)


def resize_videos(tasks: list[Task]) -> list[Task]:
    resized = []
    for t in tqdm(tasks, desc="视频尺寸对齐"):
        resized.append(resize_video_single_task(t))
    return resized


# ------------------- DOVER -------------------
def dover_single_task(task: Task, dover_model) -> Task:
    video_buffer_pred = numpy_array_to_video_bytes(task.pred_resized_video_array, fps=task.fps)
    video_buffer_gt = numpy_array_to_video_bytes(task.gt_video_array, fps=task.fps)

    task.dover_tech_score = float(dover_model([video_buffer_pred])[0])
    task.dover_tech_score_gt = float(dover_model([video_buffer_gt])[0])
    return task


# ------------------- Caption -------------------
def caption_single_task(task: Task) -> Task:
    if task.caption is None:
        if task.video_caption_file and Path(task.video_caption_file).exists():
            with open(task.video_caption_file, "r") as fp:
                caption_json = json.load(fp)
        else:
            raise ValueError(f"No caption file found {task.video_caption_file}")
        assert len(caption_json) == 1
        task.caption = next(iter(caption_json.values()))
    return task


def load_captions(tasks: list[Task]) -> list[Task]:
    loaded = []
    for t in tqdm(tasks, desc="加载 Caption"):
        loaded.append(caption_single_task(t))
    return loaded


# ------------------- Canny -------------------
def canny_single_task(task: Task) -> Task:
    from benchmark_pipelines.scores.transfer_bench.metrics_canny_blur_depth import (
        compute_canny_error_video_f1,
    )
    from benchmark_pipelines.scores.transfer_bench.video_to_canny_and_blur import (
        convert_rgb_mp4_to_canny_mp4,
    )

    try:
        gt_canny = convert_rgb_mp4_to_canny_mp4(
            task.gt_video_array,
            task.fps,
            out_fn_canny_mp4=None,
            out_fn_canny_npy=None,
            preset_strength="medium",
        )
        pred_canny = convert_rgb_mp4_to_canny_mp4(
            task.pred_resized_video_array,
            task.pred_fps,
            out_fn_canny_mp4=task.pred_canny_mp4_file,
            out_fn_canny_npy=None,
            preset_strength="medium",
            force_overwrite=True,
        )
    except Exception as e:
        logger.exception(f"Canny 计算异常: {e}")
        return task

    try:
        f1, prec, rec = compute_canny_error_video_f1(pred_canny, gt_canny)
        task.canny_f1_score = f1
        task.canny_precision = prec
        task.canny_recall = rec
    except Exception as e:
        logger.error(f"Canny 指标计算异常: {e}")
    return task


# ------------------- Blur -------------------
def blur_single_task(task: Task) -> Task:
    from benchmark_pipelines.scores.transfer_bench.metrics_canny_blur_depth import (
        compute_blur_error_blur_video,
    )
    from benchmark_pipelines.scores.transfer_bench.video_to_canny_and_blur import (
        convert_rgb_mp4_to_blur_mp4,
    )

    try:
        gt_blur = convert_rgb_mp4_to_blur_mp4(
            task.gt_video_array,
            task.fps,
            out_fn_blur_mp4=None,
            out_fn_blur_npy=None,
            blur_type="bilateral",
        )
        pred_blur = convert_rgb_mp4_to_blur_mp4(
            task.pred_resized_video_array,
            task.pred_fps,
            out_fn_blur_mp4=task.pred_blur_mp4_file,
            out_fn_blur_npy=None,
            blur_type="bilateral",
            force_overwrite=True,
        )
    except Exception as e:
        logger.exception(f"Blur 计算异常: {e}")
        return task

    try:
        task.blur_ssim = compute_blur_error_blur_video(pred_blur, gt_blur, metric_name="ssim")
        task.blur_mse = compute_blur_error_blur_video(pred_blur, gt_blur, metric_name="mse")
    except Exception as e:
        logger.error(f"Blur 指标计算异常: {e}")
    return task


# ------------------- SAM 分割 -------------------
def compute_and_save_segments(
    caption: str,
    frames: np.ndarray,
    fps: int,
    pkl_fn: Optional[str],
    sam_model,
) -> list:
    buffer = numpy_array_to_video_bytes(frames, fps=fps)
    seg_list = sam_model.generate_single(buffer, caption)
    if pkl_fn:
        Path(pkl_fn).parent.mkdir(parents=True, exist_ok=True)
        with open(pkl_fn, "wb") as fp:
            pickle.dump([seg.to_dict() for seg in seg_list], fp)
    return seg_list


def sam_single_task(task: Task, sam_model) -> Task:
    assert task.caption

    # 预测视频
    task.pred_seg_dicts = compute_and_save_segments(
        task.caption,
        task.pred_resized_video_array,
        task.pred_fps,
        task.pred_segmentation_pkl_file,
        sam_model,
    )

    # GT 视频
    need_compute_gt = should_compute(task.gt_segmentation_pkl_file, task.force_recompute_gt_seg) or not task.gt_segmentation_pkl_file
    if need_compute_gt:
        task.gt_seg_dicts = compute_and_save_segments(
            task.caption,
            task.gt_video_array,
            task.fps,
            task.gt_segmentation_pkl_file,
            sam_model,
        )
    else:
        try:
            with open(task.gt_segmentation_pkl_file, "rb") as fp:
                seg_list = pickle.load(fp)
            task.gt_seg_dicts = [eff_segmentation.SAMV2Detection.from_dict(s) for s in seg_list]
        except Exception:
            task.gt_seg_dicts = compute_and_save_segments(
                task.caption,
                task.gt_video_array,
                task.fps,
                task.gt_segmentation_pkl_file,
                sam_model,
            )
    return task


# ------------------- Mask IoU -------------------
def mask_iou_single_task(task: Task, matching: str = "hungarian") -> Task:
    from benchmark_pipelines.scores.transfer_bench.segmentation_metrics import (
        calculate_mask_iou_and_recall,
    )

    if not task.gt_seg_dicts or not task.pred_seg_dicts or not task.video_shape:
        logger.error("Mask IoU 计算缺少必要数据")
        task.seg_m_iou, task.seg_recall = 0.0, 0.0
    else:
        task.seg_m_iou, task.seg_recall = calculate_mask_iou_and_recall(
            task.gt_seg_dicts,
            task.pred_seg_dicts,
            matching=matching,
            max_frames=task.max_frames,
        )
    return task


# ------------------- Segmentation MP4 -------------------
def segmentation_mp4_single_task(task: Task) -> Task:
    from benchmark_pipelines.scores.transfer_bench.sam_pickle_to_mp4 import (
        sam_pkl_dict_to_mp4,
    )

    if not task.pred_segmentation_mp4_file:
        return task

    assert task.pred_seg_dicts
    tmp_file = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}.mp4")
    try:
        Path(task.pred_segmentation_mp4_file).parent.mkdir(parents=True, exist_ok=True)
        sam_pkl_dict_to_mp4(
            task.pred_seg_dicts,
            T=task.video_shape[0],
            H=task.video_shape[1],
            W=task.video_shape[2],
            fps=task.pred_fps,
            mp4_pth=tmp_file,
            max_frames=task.max_frames,
        )
        shutil.move(tmp_file, task.pred_segmentation_mp4_file)
    except Exception as e:
        logger.exception(e)
    finally:
        Path(tmp_file).unlink(missing_ok=True)
    return task


# ------------------- 数据卸载 -------------------
def unload_task_data_single_task(task: Task) -> Task:
    task.gt_video_array = None
    task.pred_video_array = None
    task.pred_resized_video_array = None
    task.gt_seg_dicts = None
    task.pred_seg_dicts = None
    return task


def unload_task_data(tasks: list[Task]) -> list[Task]:
    return [unload_task_data_single_task(t) for t in tasks]


# ------------------- Depth -------------------
def depth_single_task(task: Task, depth_model) -> Task:
    from benchmark_pipelines.scores.transfer_bench.depth_to_mp4 import (
        convert_abs_depth_npy_to_mp4,
    )
    from benchmark_pipelines.scores.transfer_bench.metrics_canny_blur_depth import (
        compute_depth_error_video_sirmse,
    )

    try:
        assert task.pred_resized_video_array is not None and task.gt_video_array is not None

        pred_depth = depth_model.generate(task.pred_resized_video_array).astype(np.float64)

        need_compute_gt = should_compute(task.gt_depth_npy_file, task.force_recompute_gt_depth)
        if need_compute_gt or not task.gt_depth_npy_file:
            gt_depth = depth_model.generate(task.gt_video_array).astype(np.float64)
            if task.gt_depth_npy_file:
                Path(task.gt_depth_npy_file).parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(task.gt_depth_npy_file, data=gt_depth)
        else:
            with np.load(task.gt_depth_npy_file) as npz:
                gt_depth = npz["data"]
        if task.gt_depth_mp4_file: # new test
            # 如果是重新计算的，或者文件不存在，则保存视频
            if need_compute_gt or not os.path.exists(task.gt_depth_mp4_file):
                convert_abs_depth_npy_to_mp4(gt_depth, out_pth=task.gt_depth_mp4_file, fps=task.fps)
        if task.pred_depth_mp4_file:
            convert_abs_depth_npy_to_mp4(pred_depth, out_pth=task.pred_depth_mp4_file, fps=task.fps)

    except Exception as e:
        logger.exception(f"Depth 计算异常: {e}")
        return task

    try:
        task.depth_si_rmse = compute_depth_error_video_sirmse(pred_depth, gt_depth, compute_in_log_space=True)
    except Exception as e:
        logger.error(f"Depth 指标计算异常: {e}")
    return task


# ------------------- 主流程 -------------------
def process_tasks_with_model(tasks: list[Task]) -> list[Task]:
    rank = get_rank()
    world_size = get_world_size()
    print0(f"共 {len(tasks)} 条任务，使用单进程（world_size={world_size}）")

    # 1️⃣ 加载视频
    tasks = load_videos(tasks)

    # 2️⃣ 加载 Caption
    tasks = load_captions(tasks)

    # 3️⃣ 视频尺寸对齐
    tasks = resize_videos(tasks)

    # # 4️⃣ SAM 分割（一次性加载模型）
    # print0("加载 SAM 模型并进行分割...")
    # sam_model = grounded_sam_v2.GroundedSAMV2()
    # sam_model.setup()
    # for i, t in enumerate(tqdm(tasks, desc="SAM 分割", disable=(rank != 0))):
    #     tasks[i] = sam_single_task(t, sam_model)
    # del sam_model
    # torch.cuda.empty_cache()

    # # 5️⃣ DOVER 评分
    # print0("加载 DOVER 模型并计算评分...")
    # dover_model = dover.DOVERVideoTechnicalScorer()
    # dover_model.setup()
    # for i, t in enumerate(tqdm(tasks, desc="DOVER 评分", disable=(rank != 0))):
    #     tasks[i] = dover_single_task(t, dover_model)
    # del dover_model
    # torch.cuda.empty_cache()

    # 6️⃣ 深度估计（MoGe）
    print0("加载 MoGe 深度模型并计算深度图...")
    depth_model = MoGeDepthWrapper()
    depth_model.setup()
    for i, t in enumerate(tqdm(tasks, desc="Depth 估计", disable=(rank != 0))):
        tasks[i] = depth_single_task(t, depth_model)
    del depth_model
    torch.cuda.empty_cache()

    # # 7️⃣ Canny 边缘
    # print0("计算 Canny 边缘指标...")
    # for i, t in enumerate(tqdm(tasks, desc="Canny", disable=(rank != 0))):
    #     tasks[i] = canny_single_task(t)

    # # 8️⃣ Blur 指标
    # print0("计算 Blur 指标...")
    # for i, t in enumerate(tqdm(tasks, desc="Blur", disable=(rank != 0))):
    #     tasks[i] = blur_single_task(t)

    # # 9️⃣ Mask IoU
    # print0("计算 Mask IoU...")
    # for i, t in enumerate(tqdm(tasks, desc="Mask IoU", disable=(rank != 0))):
    #     tasks[i] = mask_iou_single_task(t)

    # # 1️⃣0️⃣ 生成 Segmentation MP4（可视化）
    # print0("生成 Segmentation MP4...")
    # for i, t in enumerate(tqdm(tasks, desc="Seg MP4", disable=(rank != 0))):
    #     tasks[i] = segmentation_mp4_single_task(t)

    # 1️⃣1️⃣ 卸载大块数据
    print0("卸载中间数据...")
    tasks = unload_task_data(tasks)
    return tasks


def launch_pipeline(tasks: list[Task]) -> dict:
    print0(f"启动流水线，任务数：{len(tasks)}")
    outputs = process_tasks_with_model(tasks)

    # 单机无需 gather
    if get_world_size() > 1:
        outputs = gather_list_of_dict(outputs)

    if get_rank() == 0:
        assert outputs, "处理未产生任何结果"
        return process_outputs(outputs)
    return {}


def process_outputs(outputs: list) -> dict:
    keys_to_remove = [
        "gt_video_array",
        "pred_video_array",
        "pred_resized_video_array",
        "gt_seg_dicts",
        "pred_seg_dicts",
        "gt_foreground",
    ]
    per_video = [
        {k: v for k, v in attrs.asdict(res).items() if k not in keys_to_remove and not isinstance(v, np.ndarray)}
        for res in outputs
    ]
    df = pd.DataFrame(per_video)
    return {
        "global": df[METRICS].mean().to_dict(),
        "per_video": per_video,
    }


def prepare_tasks_from_filesystem(
    videos_path: str,
    gt_path: str,
    force_recompute_gt_seg: bool,
    force_recompute_gt_depth: bool,
) -> list[Task]:
    dataset_path = Path(videos_path)
    assert dataset_path.exists(), f"找不到 {dataset_path}"
    gt_dir = Path(gt_path)
    assert gt_dir.exists(), f"找不到 GT 目录 {gt_dir}"

    tasks = []
    video_dir = dataset_path / "videos"
    assert video_dir.exists(), f"视频目录不存在 {video_dir}"
    resized_video_dir = dataset_path / "videos_orig_size"
    os.makedirs(resized_video_dir, exist_ok=True)

    videos = sorted(video_dir.glob("*.mp4"))
    assert videos, f"{video_dir} 中未找到视频文件"

    for video in videos:
        video_id = extract_video_id_from_pred_filename(video.name)
        gt_video_file = gt_dir / "videos" / f"{video_id}.mp4"
        video_caption_file = gt_dir / "captions" / f"{video_id}.json"

        if not gt_video_file.exists() or not video_caption_file.exists():
            logger.error(f"缺失 GT 文件或 Caption，跳过 {video.name}")
            continue

        task = Task(
            pred_video_uuid=video.stem,
            pred_video_file=video.as_posix(),
            gt_video_file=gt_video_file.as_posix(),
            video_caption_file=video_caption_file.as_posix(),
            pred_resized_video_file=(resized_video_dir / video.name).as_posix(),
            force_recompute_gt_seg=force_recompute_gt_seg,
            force_recompute_gt_depth=force_recompute_gt_depth,
        )

        # ---------- 路径准备 ----------
        pred_video_file = Path(task.pred_video_file)
        seg_name = pred_video_file.name.replace(".mp4", ".pkl")
        pred_pkl_seg = pred_video_file.parent.parent / "segmentation" / seg_name
        task.pred_segmentation_pkl_file = pred_pkl_seg.as_posix()
        task.pred_segmentation_mp4_file = pred_pkl_seg.as_posix().replace(".pkl", ".mp4")
        task.gt_segmentation_pkl_file = get_seg_pkl_path_from_video_id(gt_path, video_id)
        task.gt_depth_npy_file = get_depth_npy_path_from_video_id(gt_path, video_id)
        task.gt_depth_mp4_file = get_depth_mp4_path_from_video_id(gt_path, video_id) # new test

        # 创建必要的父目录
        for p in [
            task.pred_segmentation_pkl_file,
            task.pred_segmentation_mp4_file,
            task.gt_segmentation_pkl_file,
            task.gt_depth_npy_file,
            task.gt_depth_mp4_file, # new test
            task.pred_canny_mp4_file,
            task.pred_blur_mp4_file,
            task.pred_depth_mp4_file,
            task.pred_resized_video_file,
        ]:
            Path(p).parent.mkdir(parents=True, exist_ok=True)

        # 其它输出路径
        task.pred_canny_mp4_file = (pred_video_file.parent.parent / "canny" / pred_video_file.name).as_posix()
        task.pred_blur_mp4_file = (pred_video_file.parent.parent / "blur" / pred_video_file.name).as_posix()
        task.pred_depth_mp4_file = (pred_video_file.parent.parent / "depth" / pred_video_file.name).as_posix()

        tasks.append(task)

    return tasks



def calculate_metrics(
    videos_path: str,
    gt_path: str,
    output_path: Optional[str],
    force_recompute_gt_seg: bool,
    force_recompute_gt_depth: bool,
) -> None:
    # 初始化（单机不做分布式）
    dist_init()
    print0(f"Running on rank {get_rank()}, world size {get_world_size()}")

    if force_recompute_gt_seg:
        print0("\n\n=================\nWill recompute GT segs!")
    if force_recompute_gt_depth:
        print0("\n\n=================\nWill recompute GT depth!")

    dataset_path = Path(videos_path)
    assert dataset_path.exists(), f"Could not find {dataset_path}"
    if output_path is None:
        output_path = (dataset_path / "metrics.json").as_posix()

    tasks = prepare_tasks_from_filesystem(
        videos_path,
        gt_path,
        force_recompute_gt_seg,
        force_recompute_gt_depth,
    )

    try:
        results = launch_pipeline(tasks)
        print0("end launch pipeline")
        if get_rank() == 0 and results:
            with open(output_path, "w") as fp:
                json.dump(results, fp, indent=4)
            print0(f"Evaluation run completed. See results at {output_path}")
    except Exception as e:
        print0("Evaluation run failed")
        raise e


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate metrics for video datasets.")
    parser.add_argument(
        "--videos_path",
        type=str,
        default="data/sample/generated",
        help="Folder where files are located (default: %(default)s)",
    )
    parser.add_argument(
        "--gt_path",
        type=str,
        default="data/sample",
        help="Ground truth directory (default: %(default)s)",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="output_sample_d",
        help="Optional output json path. If none, will write in directory (default: %(default)s)",
    )
    parser.add_argument(
        "--force_recompute_gt_seg",
        default=True,
        help="If true, will run SAMv2 on GT videos and save the pkl to the GT data folder (default: %(default)s)",
    )
    parser.add_argument(
        "--force_recompute_gt_depth",
        default=True,
        help="If true, will run DepthAnything on GT videos and save the npy to the GT data folder (default: %(default)s)",
    )

    args = parser.parse_args()

    calculate_metrics(
        videos_path=args.videos_path,
        gt_path=args.gt_path,
        output_path=args.output_path,
        force_recompute_gt_seg=args.force_recompute_gt_seg,
        force_recompute_gt_depth=args.force_recompute_gt_depth,
    )


if __name__ == "__main__":
    main()
