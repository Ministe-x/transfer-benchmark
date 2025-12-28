import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
import re

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_metrics_data(base_path):
    """
    加载所有metrics文件的数据
    """
    metrics_data = {}
    
    # 获取所有迭代文件夹
    items = list(Path(base_path).iterdir())
    
    for item in items:
        if item.is_dir():
            metrics_file = item / 'metrics' 
            if metrics_file.exists():
                try:
                    with open(metrics_file, 'r') as f:
                        data = json.load(f)
                        metrics_data[item.name] = data['global']
                except Exception as e:
                    print(f"Error loading {metrics_file}: {e}")
    
    return metrics_data

def extract_iteration_number(name):
    """
    从文件夹名称中提取迭代次数
    """
    if name == 'vanilla':
        return 0
    match = re.search(r'iter_(\d+)', name)
    if match:
        return int(match.group(1))
    return float('inf')  # 对于无法解析的放在最后

def create_radar_chart(metrics_data):
    """
    创建雷达图对比各版本的指标表现
    """
    # 指标名称和显示名称映射
    metric_names = {
        'dover_tech_score': 'Dover Tech\nScore',
        'blur_ssim': 'Blur SSIM',
        'blur_mse': 'Blur MSE',
        'canny_f1_score': 'Canny F1',
        'canny_precision': 'Canny\nPrecision', 
        'canny_recall': 'Canny Recall',
        'depth_si_rmse': 'Depth RMSE',
        'seg_m_iou': 'Seg mIoU',
        'seg_recall': 'Seg Recall'
    }
    
    metrics_list = list(metric_names.keys())
    num_metrics = len(metrics_list)
    
    # 设置雷达图角度
    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False).tolist()
    angles += angles[:1]  # 闭合图形
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 10), subplot_kw=dict(projection='polar'))
    
    # 颜色映射
    versions = sorted(metrics_data.keys(), key=extract_iteration_number)
    colors = plt.cm.viridis(np.linspace(0, 1, len(versions)))
    
    # 为每个版本绘制雷达图
    for i, version in enumerate(versions):
        values = []
        for metric in metrics_list:
            # 对指标进行归一化处理，因为量纲不同
            raw_value = metrics_data[version].get(metric, 0)
            
            # 对于MSE和RMSE这类越小越好的指标，进行反向处理
            if metric in ['blur_mse', 'depth_si_rmse']:
                # 找到该指标在所有版本中的最大值和最小值
                all_values = [metrics_data[v].get(metric, 0) for v in versions]
                max_val = max(all_values) if all_values else 1
                min_val = min(all_values) if all_values else 0
                if max_val > min_val:
                    # 反向归一化：值越小，归一化后越大
                    normalized = 1 - (raw_value - min_val) / (max_val - min_val)
                else:
                    normalized = 0.5
            else:
                # 对于其他指标（越大越好），正常归一化
                all_values = [metrics_data[v].get(metric, 0) for v in versions]
                max_val = max(all_values) if all_values else 1
                min_val = min(all_values) if all_values else 0
                if max_val > min_val:
                    normalized = (raw_value - min_val) / (max_val - min_val)
                else:
                    normalized = 0.5
            
            values.append(normalized)
        
        # 闭合图形
        values += values[:1]
        
        # 绘制雷达图
        ax.plot(angles, values, 'o-', linewidth=2, label=version, color=colors[i])
        ax.fill(angles, values, alpha=0.1, color=colors[i])
    
    # 设置角度标签
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([metric_names[metric] for metric in metrics_list])
    
    # 设置雷达图范围
    ax.set_ylim(0, 1)
    
    # 添加网格
    ax.grid(True)
    
    # 添加图例
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    plt.title('模型版本指标对比雷达图', size=16, fontweight='bold', pad=20)
    plt.tight_layout()
    
    return fig

def create_multi_subplot(metrics_data,baseline_values):
    """
    创建多子图折线图展示各指标随迭代的变化
    """
    # 指标配置：名称、显示名称、是否越小越好
    metrics_config = {
        'dover_tech_score': {'display': 'Dover Tech Score', 'invert': False},
        'blur_ssim': {'display': 'Blur SSIM', 'invert': False},
        'blur_mse': {'display': 'Blur MSE', 'invert': True},
        'canny_f1_score': {'display': 'Canny F1 Score', 'invert': False},
        'canny_precision': {'display': 'Canny Precision', 'invert': False},
        'canny_recall': {'display': 'Canny Recall', 'invert': False},
        'depth_si_rmse': {'display': 'Depth SI RMSE', 'invert': True},
        'seg_m_iou': {'display': 'Seg mIoU', 'invert': False},
        'seg_recall': {'display': 'Seg Recall', 'invert': False}
    }
    
    metrics_list = list(metrics_config.keys())
    
    # 创建3x3的子图布局
    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # 排序版本（按迭代次数）
    versions = sorted(metrics_data.keys(), key=extract_iteration_number)
    x_positions = range(len(versions))
    
    # 为每个指标绘制子图
    for i, metric in enumerate(metrics_list):
        if i >= len(axes):
            break
            
        ax = axes[i]
        values = [metrics_data[version].get(metric, 0) for version in versions]
        
        # 绘制折线图
        line = ax.plot(x_positions, values, 'o-', linewidth=2, markersize=6)
        
        # 标记最佳值
        config = metrics_config[metric]
        if config['invert']:
            best_idx = np.argmin(values)  # 越小越好
        else:
            best_idx = np.argmax(values)  # 越大越好
        
        ax.plot(x_positions[best_idx], values[best_idx], 'o', 
                markersize=10, markerfacecolor='red', markeredgecolor='darkred')
        
        # 设置标题和标签
        ax.set_title(metrics_config[metric]['display'], fontsize=12, fontweight='bold')
        ax.set_xticks(x_positions)
        ax.set_xticklabels([v.replace('iter_', '') for v in versions], rotation=45)

        baseline_value = baseline_values.get(metric, 0)
        if baseline_value != 0:
            ax.axhline(y=baseline_value, color='red', linestyle='--', linewidth=2, 
                label=f'Baseline')
            ax.annotate(f'Baseline: {baseline_value:.3f}', 
                xy=(0.02, 0.98), xycoords='axes fraction',
                fontsize=9, ha='left', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 添加网格
        ax.grid(True, alpha=0.3)
        
        # 添加数值标签
        for j, v in enumerate(values):
            ax.annotate(f'{v:.3f}', (x_positions[j], v), 
                       textcoords="offset points", xytext=(0,5), 
                       ha='center', fontsize=8)
    
    # 隐藏多余的子图
    for i in range(len(metrics_list), len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('Metrics Through Iterations', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    return fig

def main():
    # 设置数据路径
    base_path = "data/real_test_benchmark"
    
    # 加载数据
    print("正在加载metrics数据...")
    metrics_data = load_metrics_data(base_path)
    
    if not metrics_data:
        print("未找到metrics数据，请检查路径是否正确")
        return
    
    print(f"成功加载 {len(metrics_data)} 个版本的metrics数据")
    print("版本列表:", list(metrics_data.keys()))
    
    # # 创建雷达图
    # print("生成雷达图...")
    # radar_fig = create_radar_chart(metrics_data)
    # radar_fig.savefig(f'{base_path}/metrics_radar_chart.png', dpi=300, bbox_inches='tight')
    # print("雷达图已保存为: metrics_radar_chart.png")
    
    # 创建多子图
    print("生成多子图折线图...")
    baseline_values = {
    'dover_tech_score': 5.48,
    'blur_ssim': 0.77,
    'canny_f1_score': 0.28,
    'depth_si_rmse': 0.53,
    'seg_m_iou': 0.71,
    }
    subplot_fig = create_multi_subplot(metrics_data,baseline_values)
    subplot_fig.savefig(f'{base_path}/metrics_multi_subplot.png', dpi=300, bbox_inches='tight')
    print("多子图折线图已保存为: metrics_multi_subplot.png")
    
    # 显示图表
    plt.show()
    
    # 打印简要分析
    print("\n=== 简要分析 ===")
    versions_sorted = sorted(metrics_data.keys(), key=extract_iteration_number)
    for version in versions_sorted:
        dover_score = metrics_data[version].get('dover_tech_score', 0)
        print(f"{version:15}: Dover Tech Score = {dover_score:.3f}")


main()