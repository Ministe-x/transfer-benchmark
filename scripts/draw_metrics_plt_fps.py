import json
import os
import numpy as np
import matplotlib.pyplot as plt
import re
from collections import defaultdict
import glob

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def extract_fps_from_filename(filename):
    """
    从文件名中提取帧率信息
    例如：从 "data_10_1220__1" 中提取 10
    """
    match = re.search(r'data_(\d+)_', filename)
    if match:
        return int(match.group(1))
    return None

def load_per_video_metrics(metrics_file_path):
    """
    从metrics文件加载每个视频的指标数据
    """
    try:
        with open(metrics_file_path, 'r') as f:
            data = json.load(f)
        return data.get('per_video', [])
    except Exception as e:
        print(f"Error loading {metrics_file_path}: {e}")
        return []

def collect_fps_metrics(metrics_file):
    """
    收集所有帧率分组的数据
    """
    fps_metrics = defaultdict(list)
    
    per_video_data = load_per_video_metrics(metrics_file)
    
    for video_data in per_video_data:
        video_uuid = video_data.get('pred_video_uuid', '')
        fps = extract_fps_from_filename(video_uuid)
        
        if fps is not None:
            # 提取需要的指标
            metrics = {
                'dover_tech_score': video_data.get('dover_tech_score', 0),
                'blur_ssim': video_data.get('blur_ssim', 0),
                'blur_mse': video_data.get('blur_mse', 0),
                'canny_f1_score': video_data.get('canny_f1_score', 0),
                'canny_precision': video_data.get('canny_precision', 0),
                'canny_recall': video_data.get('canny_recall', 0),
                'depth_si_rmse': video_data.get('depth_si_rmse', 0),
                'seg_m_iou': video_data.get('seg_m_iou', 0),
                'seg_recall': video_data.get('seg_recall', 0),
                'video_uuid': video_uuid
            }
            fps_metrics[fps].append(metrics)
    
    return fps_metrics

def calculate_fps_averages(fps_metrics):
    """
    计算每个帧率组的平均指标
    """
    fps_averages = {}
    
    for fps, videos in fps_metrics.items():
        if not videos:
            continue
            
        avg_metrics = {}
        metric_keys = [key for key in videos[0].keys() if key != 'video_uuid']
        
        for metric in metric_keys:
            values = [video[metric] for video in videos if video[metric] is not None]
            if values:
                avg_metrics[metric] = np.mean(values)
            else:
                avg_metrics[metric] = 0
        
        # 添加视频数量信息
        avg_metrics['video_count'] = len(videos)
        fps_averages[fps] = avg_metrics
    
    return fps_averages

def create_fps_comparison_plot(fps_averages,baseline_values):
    """
    创建帧率对比的多子图折线图
    """
    # 指标配置：名称、显示名称、是否越小越好
    metrics_config = {
        'dover_tech_score': {'display': 'Dover Tech Score', 'invert': False, 'ylim': None},
        'blur_ssim': {'display': 'Blur SSIM', 'invert': False, 'ylim': (0, 1)},
        'blur_mse': {'display': 'Blur MSE', 'invert': True, 'ylim': None},
        'canny_f1_score': {'display': 'Canny F1 Score', 'invert': False, 'ylim': (0, 1)},
        'canny_precision': {'display': 'Canny Precision', 'invert': False, 'ylim': (0, 1)},
        'canny_recall': {'display': 'Canny Recall', 'invert': False, 'ylim': (0, 1)},
        'depth_si_rmse': {'display': 'Depth SI RMSE', 'invert': True, 'ylim': None},
        'seg_m_iou': {'display': 'Seg mIoU', 'invert': False, 'ylim': (0, 1)},
        'seg_recall': {'display': 'Seg Recall', 'invert': False, 'ylim': (0, 1)}
    }
    
    metrics_list = list(metrics_config.keys())
    
    # 创建3x3的子图布局
    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # 排序帧率
    fps_list = sorted(fps_averages.keys())
    x_positions = range(len(fps_list))
    
    # 为每个指标绘制子图
    for i, metric in enumerate(metrics_list):
        if i >= len(axes):
            break
            
        ax = axes[i]
        values = [fps_averages[fps].get(metric, 0) for fps in fps_list]
        
        # 绘制折线图
        line = ax.plot(x_positions, values, 'o-', linewidth=2, markersize=8, 
                      color='steelblue', markerfacecolor='lightblue')
        
        # 标记最佳值
        config = metrics_config[metric]
        if config['invert']:
            best_idx = np.argmin(values)  # 越小越好
        else:
            best_idx = np.argmax(values)  # 越大越好
        
        ax.plot(x_positions[best_idx], values[best_idx], 'o', 
                markersize=12, markerfacecolor='red', markeredgecolor='darkred',
                label='Best' if i == 0 else "")
        
        # 设置标题和标签
        ax.set_title(metrics_config[metric]['display'], fontsize=12, fontweight='bold')
        ax.set_xlabel('Frame Rate (FPS)', fontsize=10)
        ax.set_ylabel(metrics_config[metric]['display'], fontsize=10)

        baseline_value = baseline_values.get(metric, 0)
        if baseline_value != 0:
            ax.axhline(y=baseline_value, color='red', linestyle='--', linewidth=2, 
                label=f'Baseline')
            ax.annotate(f'Baseline: {baseline_value:.3f}', 
                xy=(0.02, 0.98), xycoords='axes fraction',
                fontsize=9, ha='left', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        # 设置x轴刻度
        ax.set_xticks(x_positions)
        ax.set_xticklabels([str(fps) for fps in fps_list])
        
        # 设置y轴范围
        if config['ylim']:
            ax.set_ylim(config['ylim'])
        
        # 添加网格
        ax.grid(True, alpha=0.3)
        
        # 添加数值标签
        for j, (fps, v) in enumerate(zip(fps_list, values)):
            ax.annotate(f'{v:.3f}', (x_positions[j], v), 
                       textcoords="offset points", xytext=(0,8), 
                       ha='center', fontsize=8, fontweight='bold')
    
    # 隐藏多余的子图
    for i in range(len(metrics_list), len(axes)):
        axes[i].set_visible(False)
    
    # 添加图例（只在第一个子图）
    if len(axes) > 0:
        axes[0].legend()
    
    plt.suptitle('Metrics for various fps videos ', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    return fig

def main():
    # 设置数据路径
    base_path = "data/carla_multifps_benchmark/output_sample"  # 根据实际情况调整路径
    
    print("正在收集帧率分组数据...")
    fps_metrics = collect_fps_metrics(base_path)
    
    if not fps_metrics:
        print("未找到任何帧率分组数据，请检查路径和文件名格式")
        return
    
    print(f"找到 {len(fps_metrics)} 个不同的帧率组")
    for fps, videos in fps_metrics.items():
        print(f"帧率 {fps}FPS: {len(videos)} 个视频")
    
    # 计算每个帧率组的平均指标
    print("计算各帧率组的平均指标...")
    fps_averages = calculate_fps_averages(fps_metrics)
    
    # 创建多子图折线图
    print("生成多子图折线图...")
    baseline_values = {
    'dover_tech_score': 5.48,
    'blur_ssim': 0.77,
    'canny_f1_score': 0.28,
    'depth_si_rmse': 0.53,
    'seg_m_iou': 0.71,
    }
    subplot_fig = create_fps_comparison_plot(fps_averages,baseline_values)
    subplot_fig.savefig(base_path.replace('output_sample','fps_comparison_subplots.png'), dpi=300, bbox_inches='tight')
    print("多子图折线图已保存为: fps_comparison_subplots.png")
    
    # 显示图表
    plt.show()
    
    # 打印详细统计信息
    print("\n=== 详细统计信息 ===")
    fps_list_sorted = sorted(fps_averages.keys())
    for fps in fps_list_sorted:
        avg_data = fps_averages[fps]
        print(f"\n帧率 {fps}FPS (样本数: {avg_data['video_count']}):")
        for metric in ['dover_tech_score', 'canny_f1_score', 'seg_m_iou', 'blur_ssim']:
            value = avg_data.get(metric, 0)
            print(f"  {metric:15}: {value:.4f}")

if __name__ == "__main__":
    main()