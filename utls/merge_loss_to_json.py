#!/usr/bin/env python3
from datetime import datetime
import json
import os
import glob
from pathlib import Path
from typing import Dict, List

def find_part_files(data_dir: str, start_part: int = 0, end_part: int = 500) -> Dict[int, Dict[str, str]]:
    """
    查找指定范围内的 part 文件对
    
    Args:
        data_dir: 数据目录路径
        start_part: 起始 part 编号
        end_part: 结束 part 编号
        
    Returns:
        Dict[part_id, {'json': json_file_path, 'mbpp': mbpp_loss_file, 'bigcode': bigcode_loss_file, 'openai': openai_loss_file}]
    """
    part_files = {}
    
    for part_id in range(start_part, end_part + 1):
        # 查找 JSON 文件
        json_pattern = f"part_{part_id:04d}.jsonl"
        json_files = glob.glob(os.path.join(data_dir, json_pattern))
        
        if not json_files:
            continue
            
        # 查找三种 loss 文件
        mbpp_pattern = f"loss_{part_id:04d}_mbpp*"
        bigcode_pattern = f"loss_{part_id:04d}_bigcode/bigcodebench*"
        openai_pattern = f"loss_{part_id:04d}_openai/openai_humaneval*"
        
        mbpp_files = glob.glob(os.path.join(data_dir, mbpp_pattern))
        bigcode_files = glob.glob(os.path.join(data_dir, bigcode_pattern))
        openai_files = glob.glob(os.path.join(data_dir, openai_pattern))
        
        # 只有当至少有一个 loss 文件时才添加
        if mbpp_files or bigcode_files or openai_files:
            part_info = {'json': json_files[0]}
            
            if mbpp_files:
                part_info['mbpp'] = max(mbpp_files, key=os.path.getmtime)
            if bigcode_files:
                part_info['bigcode'] = max(bigcode_files, key=os.path.getmtime)
            if openai_files:
                part_info['openai'] = max(openai_files, key=os.path.getmtime)
                
            part_files[part_id] = part_info
            print(f"找到 Part {part_id}: JSON={json_files[0]}")
            if 'mbpp' in part_info:
                print(f"  - MBPP: {part_info['mbpp']}")
            if 'bigcode' in part_info:
                print(f"  - BigCode: {part_info['bigcode']}")
            if 'openai' in part_info:
                print(f"  - OpenAI: {part_info['openai']}")
    
    return part_files

def read_loss_values(loss_file_path: str) -> List[float]:
    """读取 loss 文件中的所有值"""
    loss_values = []
    try:
        with open(loss_file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    loss_values.append(float(line))
        return loss_values
    except Exception as e:
        print(f"读取 loss 文件 {loss_file_path} 时出错: {e}")
        return []

def merge_loss_to_json(json_file_path: str, loss_data: Dict[str, List[float]], output_file_path: str):
    """
    将多个数据集的 loss 值添加到 JSON 文件的每一行
    
    Args:
        json_file_path: 原始 JSON 文件路径
        loss_data: 包含各个数据集 loss 值的字典 {'mbpp': [loss1, loss2, ...], 'bigcode': [...], 'openai': [...]}
        output_file_path: 输出文件路径
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # 检查所有 loss 数据的长度是否与 JSON 行数匹配
        num_lines = len(lines)
        for dataset_name, loss_values in loss_data.items():
            if len(loss_values) != num_lines:
                print(f"警告: JSON 文件行数 ({num_lines}) 与 {dataset_name} loss 值数量 ({len(loss_values)}) 不匹配")
                # 调整到最小长度
                min_len = min(num_lines, len(loss_values))
                lines = lines[:min_len]
                loss_data[dataset_name] = loss_values[:min_len]
                num_lines = min_len
        
        # 创建输出目录
        os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
        
        with open(output_file_path, 'w', encoding='utf-8') as f:
            for i, line in enumerate(lines):
                try:
                    # 解析 JSON
                    data = json.loads(line.strip())
                    
                    # 添加所有可用的 loss 值
                    for dataset_name, loss_values in loss_data.items():
                        if i < len(loss_values):
                            data[dataset_name] = loss_values[i]
                        else:
                            data[dataset_name] = None
                    
                    # 写入新的 JSON 行
                    f.write(json.dumps(data, ensure_ascii=False) + '\n')
                except json.JSONDecodeError as e:
                    print(f"解析第 {i+1} 行 JSON 时出错: {e}")
                    continue
        
        print(f"成功合并 {num_lines} 行数据到 {output_file_path}")
        print(f"包含的数据集: {list(loss_data.keys())}")
        
    except Exception as e:
        print(f"处理文件 {json_file_path} 时出错: {e}")

def main():
    # 配置路径
    data_dir = "/mnt/lustre/data/OpenCodeInstruct"
    output_dir = "/mnt/lustre/data/OpenCodeInstruct/merged_results"
    
    print("开始查找 part 0-500 的文件...")
    part_files = find_part_files(data_dir, 0, 500)
    
    if not part_files:
        print("未找到任何匹配的文件对")
        return
    
    print(f"找到 {len(part_files)} 个 part 文件对")
    
    # 处理每个 part
    for part_id, files in part_files.items():
        print(f"\n处理 Part {part_id}...")
        
        # 读取所有可用的 loss 值
        loss_data = {}
        
        for dataset_name in ['mbpp', 'bigcode', 'openai']:
            if dataset_name in files:
                loss_values = read_loss_values(files[dataset_name])
                if loss_values:
                    if dataset_name == 'bigcode':
                        loss_data['bigcode/bigcodebench'] = loss_values
                    elif dataset_name == 'openai':
                        loss_data['openai/openai_humaneval'] = loss_values
                    else:
                        loss_data[dataset_name] = loss_values
                    print(f"  - 成功读取 {dataset_name} loss 值: {len(loss_values)} 个")
                else:
                    print(f"  - {dataset_name} loss 文件为空或读取失败")
        
        if not loss_data:
            print(f"Part {part_id} 没有有效的 loss 数据，跳过")
            continue
        
        # 设置输出文件路径
        output_file = os.path.join(output_dir, f"part_{part_id:04d}_results_{datetime.now().strftime('%Y-%m-%d')}.jsonl")
        
        # 合并数据
        merge_loss_to_json(files['json'], loss_data, output_file)
    
    print(f"\n所有处理完成！结果保存在 {output_dir}")

if __name__ == "__main__":
    main() 