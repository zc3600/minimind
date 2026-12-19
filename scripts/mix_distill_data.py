#!/usr/bin/env python3
import json, os, random

random.seed(42)
ds = "/data/LLM-Research/02_datasets"

def reservoir_sample(path, k):
    sample, n = [], 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            n += 1
            if len(sample) < k:
                sample.append(line)
            else:
                j = random.randint(0, n - 1)
                if j < k:
                    sample[j] = line
    return sample, n

def mix(fix_path, orig_path, out_path, orig_k):
    assert os.path.exists(fix_path), f"缺少合成集: {fix_path}"
    assert os.path.exists(orig_path), f"缺少原数据集: {orig_path}"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(fix_path, "r", encoding="utf-8") as f:
        fix_lines = [l.strip() for l in f if l.strip()]
    orig_lines, total_orig = reservoir_sample(orig_path, orig_k)
    assert fix_lines, f"empty: {fix_path}"
    merged = fix_lines + orig_lines
    for x in merged: json.loads(x)
    random.shuffle(merged)
    with open(out_path, "w", encoding="utf-8") as f:
        for l in merged:
            f.write(l + "\n")
    print(f"已生成 {out_path}: 纠偏 {len(fix_lines)} + 原数据抽样 {len(orig_lines)}/{total_orig} = {len(merged)} 条")

mix(f"{ds}/distillation/raw/e04_fix_sft_1500.jsonl", f"{ds}/sft/raw/sft_t2t_mini.jsonl", f"{ds}/distillation/snapshots/e04_sft_mix.jsonl", 4500)
mix(f"{ds}/distillation/raw/e04_fix_dpo_800.jsonl",  f"{ds}/dpo/raw/dpo.jsonl",          f"{ds}/distillation/snapshots/e04_dpo_mix.jsonl", 2400)
