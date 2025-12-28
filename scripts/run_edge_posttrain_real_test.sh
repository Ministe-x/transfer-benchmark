#!/bin/bash

# 设置变量
CUDA_VISIBLE_DEVICES=4,5,6,7
BASE_DIR="data/real_test_benchmark"  # 修改为您的基准文件夹路径
NUM_GPUS=1  # 使用的GPU数量

# 检查基准目录是否存在
if [ ! -d "$BASE_DIR" ]; then
    echo "错误: 基准目录 $BASE_DIR 不存在"
    exit 1
fi

# 遍历所有iteration文件夹
for iter_dir in "$BASE_DIR"/iter_*; do
    if [ -d "$iter_dir" ]; then
        iter_name=$(basename "$iter_dir")
        echo "================================================"
        echo "处理 iteration: $iter_name"
        echo "================================================"
        
        # 检查必要的目录是否存在
        if [ ! -d "$iter_dir/gt" ] || [ ! -d "$iter_dir/generated" ]; then
            echo "警告: $iter_name 缺少 gt 或 generated 目录，跳过"
            continue
        fi
        
        # 执行计算指标的命令
        echo "执行计算指标..."
        uv run python -m torch.distributed.run \
            --standalone \
            --nproc_per_node 1 \
            compute_metrics.py \
            calculate-metrics \
            --gt_path "/data/zhihai_jiang/model/physical-ai-bench/transfer/data/real_test_benchmark/gt" \
            --videos_path "/data/zhihai_jiang/model/physical-ai-bench/transfer/data/real_test_benchmark/generated" \
            --output_path "/data/zhihai_jiang/model/physical-ai-bench/transfer/data/real_test_benchmark/metrics"
        
        # 检查命令执行状态
        if [ $? -eq 0 ]; then
            echo "✓ $iter_name 计算完成"
        else
            echo "✗ $iter_name 计算失败"
        fi
        
        echo
    fi
done

echo "所有iteration处理完成!"