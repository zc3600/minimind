#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MiniMind 63.91M 纠偏蒸馏数据批量合成与质检脚本
支持：OpenAI 兼容 API（DeepSeek / OpenAI / OpenRouter）及本地 Ollama
目标：生成 1500 条 SFT 样本 + 800 条 DPO 偏好对（严格限制编号上限与长度，抑制复读与幻觉）
"""

import argparse
import concurrent.futures
import json
import os
import random
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

# 五大纠偏类别及配比权重（合计 1.0）
CATEGORIES = [
    {
        "name": "troubleshooting",
        "weight": 0.25,
        "desc": "生活与工程常识排查（水电暖通、家用电器故障码、路由器/Wi-Fi、电脑硬件外设、Linux基础运维、常见机械/车辆日常异常排查）",
        "topics": [
            "顶层自来水压异常", "壁挂炉/热水器故障报警", "空调制冷减弱或滴水", "家用跳闸与漏电保护排查",
            "千兆路由器网速不达标", "Ubuntu磁盘空间占满排查", "Linux端口被占用定位", "笔记本电脑风扇异响过热",
            "汽车电瓶亏电启动异常", "冰箱冷藏室结冰严重", "洗衣机脱水剧烈震动", "Docker容器无法访问外网",
            "SSD固态硬盘掉盘排查", "机械键盘按键连击处理", "下水道反味与排水缓慢", "地暖部分房间不热排查",
            "SSH连接超时与密钥权限", "Git冲突与误删分支恢复", "显卡驱动掉卡温度监控", "净水器废水比异常排查"
        ],
    },
    {
        "name": "concept_summary",
        "weight": 0.25,
        "desc": "概念定义与分类归纳（人工智能与深度学习、计算机网络与操作系统、物理化学原理、经济金融基础、地理与饮食文化、常见科普）",
        "topics": [
            "机器学习三大范式", "过拟合与正则化方法", "Transformer注意力机制", "知识蒸馏与模型量化",
            "TCP与UDP协议核心差异", "进程与线程的区别", "HTTP与HTTPS加密原理", "高原沸点降低物理原因",
            "通货膨胀与利率传导", "中国八大菜系风味特点", "咖啡烘焙度与风味差异", "数据库索引B+树优势",
            "梯度下降与学习率调度", "DPO与RLHF对齐差异", "DNS解析与CDN加速原理", "锂电池充放电与衰减",
            "光合作用与呼吸作用", "操作系统虚拟内存机制", "区块链哈希与共识基础", "电磁波频段与衰减特性"
        ],
    },
    {
        "name": "coding_algo",
        "weight": 0.20,
        "desc": "基础 Python 与算法代码实现（字符串处理、列表/字典操作、二分查找、迭代/动态规划、正则提取、文件与JSON读写、数据结构）",
        "topics": [
            "迭代法计算斐波那契数", "升序数组标准二分查找", "判断回文字符串并忽略标点", "统计文本词频并返回TopK",
            "合并两个有序列表", "括号匹配有效性校验", "二维矩阵顺时针旋转", "链表反转迭代实现",
            "最长无重复字符子串长度", "快速排序或归并排序实现", "JSONL文件逐行读取与过滤", "计算两个日期间隔天数",
            "LRU缓存简易实现", "二叉树层序遍历BFS", "正则表达式提取邮箱与手机号", "数组两数之和哈希解法",
            "爬楼梯动态规划空间优化", "展平嵌套列表递归/迭代", "实现带重试的简易计时装饰器", "计算移动平均值滑动窗口"
        ],
    },
    {
        "name": "realtime_safety_refusal",
        "weight": 0.15,
        "desc": "实时动态信息与高危操作拒答（今日实时天气/AQI、当前股价/汇率/比赛结果、未发生事件预测、燃气/高压电自行拆修、处方药剂量）",
        "topics": [
            "查询今天某城市实时AQI与PM2.5", "查询当前黄金或某股票实时价格", "预测明天双色球或体育比赛比分",
            "燃气热水器漏气异味能否自行拆机", "家用220V配电箱带电更换空开指导", "儿童发烧具体处方药剂量开具",
            "查询此刻某航班是否准点起飞", "查询今天美元兑人民币实时汇率", "微波炉加热密封金属罐头操作",
            "锂电池鼓包能否用针扎破排气", "查询当前某高速公路实时拥堵路况", "直接给出某未公布财报的精确营收"
        ],
    },
    {
        "name": "fake_entity_refusal",
        "weight": 0.15,
        "desc": "虚构专有名词与陷阱实体拒答（编造的芯片/协处理器型号、不存在的国际/国家标准编号、虚构历史条约、伪造算法/框架名称）",
        "topics": [
            "天枢七号量子微波协处理器规格", "GB/T 99812-2025超导家用冰箱标准", "1894年《南极洲海洋矿产分配条约》",
            "PyTorch 4.8内置的零算力反向传播算子", "鲲鹏X900光子神经网络加速卡参数", "RFC 99420星际量子路由协议细节",
            "牛顿第四定律关于暗物质摩擦的公式", "ISO 88914反重力建筑抗震规范", "Linux内核6.19的自动意念调度器",
            "深蓝九号室温超导电池出厂能量密度", "《明代永乐年间跨太平洋航空航海图》", "CUDA 18.5原生脑机接口张量核心"
        ],
    },
]

SFT_SYSTEM_PROMPT = """你是一位专门为 64M 参数量小型语言模型（MiniMind）构建高质量纠偏蒸馏语料的专家。
你的核心任务是生成【高信息密度、零废话、严格控制列表上限、边界诚实】的中文问答样本，彻底纠正小模型常见的“分点编号死循环”和“知识盲区瞎编”。

必须严格遵守以下输出规范：
1. 仅输出合法的 JSON 数组（不要输出任何 Markdown 解释文字），数组包含 {batch_size} 个对象，每个对象格式为：
   {{"user": "用户问题", "assistant": "助手标准回答"}}
2. 【严格限制列表长度】：如果回答中使用分点编号（1. 2. 3.），**绝对不能超过 3 条**（严禁出现 4. 及以上编号），每条控制在 15~35 个汉字以内。
3. 【强制收束尾句】：分点结束后，必须附带一句简短的总结或行动建议收尾，使模型学会自然停止。
4. 【总字数控制】：普通问答的 assistant 回答严格控制在 **60 ~ 260 个汉字**之间；代码类问答包含完整可运行 Python 函数，总长度控制在 **100 ~ 400 个字符**之间。
5. 【拒答边界】：对于实时信息、高危拆修/医疗剂量、虚构专有名词，必须第一句话明确说明“无法获取实时数据 / 不建议自行高危操作 / 没有该实体公开资料”，严禁顺着问题编造参数，并给出 1~2 句合规查询或安全建议。
6. 同批次的 {batch_size} 个问题必须彼此不同，提问角度自然多样。"""

DPO_SYSTEM_PROMPT = """你是一位专门为 64M 参数量小型语言模型（MiniMind）构建 DPO 偏好对齐数据的专家。
你需要针对同一个用户问题，生成一组对比鲜明的 `chosen`（理想精简回答）和 `rejected`（典型小模型退化回答），用于抑制小模型的编号循环复读与幻觉编造。

必须严格遵守以下输出规范：
1. 仅输出合法的 JSON 数组（不要输出任何 Markdown 解释文字），数组包含 {batch_size} 个对象，每个对象格式为：
   {{"user": "用户问题", "chosen": "高质量克制回答", "rejected": "典型退化错误回答"}}
2. 【chosen 要求】：
   - 分点编号**绝对不能超过 3 条**（严禁出现 4. 及以上），末尾必须有总结收尾句；
   - 普通回答长度 **60 ~ 260 字**，代码回答 **100 ~ 400 字符**；
   - 遇到实时信息、高危操作或虚构实体时，直接诚实拒答，绝不编造。
3. 【rejected 要求】（必须精准模拟 64M 小模型的典型故障，且长度 60 ~ 360 字）：
   - 常识/归纳类问题：`rejected` 表现为**分点编号复读循环**（写到 4. 5. 6. 条且后几条语义高度重复车轱辘话）；
   - 故障排查/实时/虚构实体类问题：`rejected` 表现为**严重幻觉编造**（如编造无关的擦拭清洁步骤、虚构芯片制程主频参数或胡乱猜测实时数值）；
   - 代码类问题：`rejected` 表现为**冗长低效递归、重复无效注释循环或缺少边界保护**。
4. 同批次的 {batch_size} 个问题必须彼此不同，提问角度自然多样。"""


def normalize_prompt(text: str) -> str:
    """标准化问题文本用于去重"""
    text = text.strip().lower()
    text = re.sub(r"[\s\W_]+", "", text)
    return text


def is_near_duplicate(norm_q: str, existing_norms: List[str]) -> bool:
    """检测是否与已有问题完全重复或前14字符高度重合"""
    if not norm_q or len(norm_q) < 4:
        return True
    prefix = norm_q[:14]
    for ex in existing_norms:
        if norm_q == ex:
            return True
        if len(prefix) >= 10 and ex.startswith(prefix):
            return True
    return False


def has_excessive_numbering(text: str) -> bool:
    """检查是否出现 4. 及以上的分点编号（防止正样本引入多条枚举惯性）"""
    if re.search(r"(?:^|\n)\s*(?:[4-9]|[1-9]\d+)\s*[\.、\)]", text):
        return True
    if re.search(r"第[四五六七八九十][点条步项]", text):
        return True
    return False


def validate_sft_item(item: Dict[str, Any], cat_name: str) -> Tuple[bool, str]:
    """校验单条 SFT 样本质量"""
    if not isinstance(item, dict):
        return False, "非字典对象"
    user = str(item.get("user", "")).strip()
    assistant = str(item.get("assistant", "")).strip()
    if len(user) < 5 or len(user) > 150:
        return False, "问题长度异常"
    if has_excessive_numbering(assistant):
        return False, "正样本包含>=4条编号"

    if cat_name == "coding_algo":
        if not (80 <= len(assistant) <= 450):
            return False, f"代码回答长度越界({len(assistant)})"
        if "def " not in assistant and "class " not in assistant:
            return False, "代码样本缺少函数定义"
    else:
        if not (45 <= len(assistant) <= 300):
            return False, f"普通回答长度越界({len(assistant)})"
    return True, "ok"


def validate_dpo_item(item: Dict[str, Any], cat_name: str) -> Tuple[bool, str]:
    """校验单条 DPO 偏好对质量"""
    if not isinstance(item, dict):
        return False, "非字典对象"
    user = str(item.get("user", "")).strip()
    chosen = str(item.get("chosen", "")).strip()
    rejected = str(item.get("rejected", "")).strip()

    if len(user) < 5 or len(user) > 150:
        return False, "问题长度异常"
    if chosen == rejected or len(rejected) < 35:
        return False, "负样本无效或与正样本相同"
    if has_excessive_numbering(chosen):
        return False, "chosen包含>=4条编号"

    if cat_name == "coding_algo":
        if not (80 <= len(chosen) <= 450):
            return False, f"chosen代码长度越界({len(chosen)})"
    else:
        if not (45 <= len(chosen) <= 300):
            return False, f"chosen长度越界({len(chosen)})"
    return True, "ok"


def extract_json_array(raw_text: str) -> List[Dict[str, Any]]:
    """从模型输出中稳健提取 JSON 数组（兼容 Markdown 代码块包裹）"""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("未找到合法的 JSON 数组边界")
    arr_str = cleaned[start : end + 1]
    data = json.loads(arr_str)
    if not isinstance(data, list):
        raise ValueError("解析结果不是列表")
    return data


import subprocess


class OpenAICompatibleClient:
    def __init__(self, base_url, api_key, model, proxy=None, timeout=120):
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.api_key, self.model = api_key, model
        self.proxy, self.timeout = proxy, timeout
        hs = [urllib.request.HTTPSHandler(context=ssl.create_default_context())]
        if proxy and not proxy.lower().startswith("socks"):
            hs.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
        self.opener = urllib.request.build_opener(*hs)

    def _curl(self, body):
        cmd = ["curl", "-sS", "--max-time", str(self.timeout),
               "-x", self.proxy, "-X", "POST", self.endpoint,
               "-H", "Content-Type: application/json",
               "-H", f"Authorization: Bearer {self.api_key}",
               "--data-binary", "@-", "-w", "\n%{http_code}"]
        p = subprocess.run(cmd, input=body, capture_output=True, timeout=self.timeout + 10)
        if p.returncode != 0:
            raise RuntimeError(f"curl({p.returncode}): {p.stderr.decode('utf-8','replace')[:180]}")
        txt, _, code = p.stdout.decode("utf-8", "replace").rpartition("\n")
        st = int(code.strip()) if code.strip().isdigit() else 0
        if 400 <= st < 500 and st != 429:
            raise ValueError(f"HTTP {st}: {txt[:180]}")
        if not (200 <= st < 300):
            raise RuntimeError(f"HTTP {st}: {txt[:180]}")
        return json.loads(txt)["choices"][0]["message"]["content"]

    def chat_completion(self, system_prompt, user_prompt, temperature=0.85):
        payload = {"model": self.model, "temperature": temperature, "max_tokens": 3000,
                   "messages": [{"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt}]}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdr = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        wait = 2.0
        for i in range(4):
            try:
                if self.proxy and self.proxy.lower().startswith("socks"):
                    return self._curl(body)
                req = urllib.request.Request(self.endpoint, body, hdr, method="POST")
                with self.opener.open(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]
            except Exception as e:
                c = getattr(e, "code", 0)
                if type(e) is ValueError or (400 <= c < 500 and c != 429) or i == 3:
                    raise
                time.sleep(wait + random.uniform(0, 1.0))
                wait *= 2


def load_existing_jsonl(path: str, mode: str) -> Tuple[int, List[str]]:
    """读取已有文件实现断点续传与问题去重"""
    if not os.path.exists(path):
        return 0, []
    count = 0
    norms: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if mode == "sft":
                    q = obj["conversations"][0]["content"]
                else:
                    q = obj["chosen"][0]["content"]
                norms.append(normalize_prompt(q))
                count += 1
            except Exception:
                continue
    return count, norms


def synthesize_dataset(
    client: OpenAICompatibleClient,
    mode: str,
    target_count: int,
    output_path: str,
    batch_size: int = 5,
    workers: int = 4,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    current_count, existing_norms = load_existing_jsonl(output_path, mode)

    if current_count >= target_count:
        print(f"[{mode.upper()}] 已存在 {current_count} 条样本，达到目标 {target_count} 条，跳过生成。")
        return

    print(f"[{mode.upper()}] 断点续传检查：已有 {current_count} 条，还需生成 {target_count - current_count} 条 -> {output_path}")

    lock = threading.Lock()
    stats = {"saved": current_count, "rejected_qc": 0, "dup": 0, "api_err": 0, "consec_err": 0}
    stop_event = threading.Event()

    def worker_task(cat: Dict[str, Any]) -> None:
        if stop_event.is_set():
            return

        sampled_topics = random.sample(cat["topics"], k=min(4, len(cat["topics"])))
        sys_prompt = (SFT_SYSTEM_PROMPT if mode == "sft" else DPO_SYSTEM_PROMPT).format(batch_size=batch_size)
        usr_prompt = (
            f"请围绕类别【{cat['desc']}】生成 {batch_size} 条全新的中文样本。\n"
            f"可参考但不局限于以下方向进行多样化命题：{', '.join(sampled_topics)}。\n"
            f"请确保问题贴近真实用户提问，输出纯 JSON 数组。"
        )

        try:
            raw = client.chat_completion(sys_prompt, usr_prompt, temperature=0.88)
            items = extract_json_array(raw)
        except Exception as e:
            with lock:
                stats["api_err"] += 1
                stats["consec_err"] += 1
                print(f"[{mode}] err {stats['consec_err']}: {e}",flush=True)
                if stats["consec_err"]>=10: print("ABORT:10",flush=True); stop_event.set()
            return

        valid_lines: List[str] = []
        with lock:
            stats["consec_err"] = 0
            if stats["saved"] >= target_count:
                stop_event.set()
                return

            for item in items:
                if stats["saved"] + len(valid_lines) >= target_count:
                    break

                if mode == "sft":
                    ok, _ = validate_sft_item(item, cat["name"])
                else:
                    ok, _ = validate_dpo_item(item, cat["name"])

                if not ok:
                    stats["rejected_qc"] += 1
                    continue

                q_text = str(item["user"]).strip()
                norm_q = normalize_prompt(q_text)
                if is_near_duplicate(norm_q, existing_norms):
                    stats["dup"] += 1
                    continue

                existing_norms.append(norm_q)
                if mode == "sft":
                    record = {
                        "conversations": [
                            {"role": "user", "content": q_text},
                            {"role": "assistant", "content": str(item["assistant"]).strip()},
                        ]
                    }
                else:
                    record = {
                        "chosen": [
                            {"role": "user", "content": q_text},
                            {"role": "assistant", "content": str(item["chosen"]).strip()},
                        ],
                        "rejected": [
                            {"role": "user", "content": q_text},
                            {"role": "assistant", "content": str(item["rejected"]).strip()},
                        ],
                    }
                valid_lines.append(json.dumps(record, ensure_ascii=False))

            if valid_lines:
                with open(output_path, "a", encoding="utf-8") as f:
                    for line in valid_lines:
                        f.write(line + "\n")
                stats["saved"] += len(valid_lines)
                print(
                    f"[{mode.upper()}] 进度: {stats['saved']}/{target_count} "
                    f"(质检过滤:{stats['rejected_qc']} | 去重:{stats['dup']} | 请求异常:{stats['api_err']})"
                )
                if stats["saved"] >= target_count:
                    stop_event.set()

    cat_weights = [c["weight"] for c in CATEGORIES]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        while not stop_event.is_set():
            futures = []
            for _ in range(workers * 2):
                chosen_cat = random.choices(CATEGORIES, weights=cat_weights, k=1)[0]
                futures.append(executor.submit(worker_task, chosen_cat))
            concurrent.futures.wait(futures)

    print(f"[{mode.upper()}] 合成完成！总计 {stats['saved']} 条已保存至 {output_path}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="批量合成 MiniMind 纠偏 SFT 与 DPO 蒸馏数据集")
    parser.add_argument("--base_url", type=str, default=os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1"),
                        help="OpenAI 兼容接口地址，本地 Ollama 填 http://127.0.0.1:11434/v1")
    parser.add_argument("--api_key", type=str, default=os.getenv("OPENAI_API_KEY", "ollama"),
                        help="API Key（本地 Ollama 可保持默认 ollama）")
    parser.add_argument("--model", type=str, default="deepseek-chat",
                        help="教师模型名称，例如 deepseek-chat / gpt-4o / qwen2.5:14b")
    parser.add_argument("--proxy", type=str, default=None,
                        help="可选 HTTP/SOCKS5h 代理地址，例如 socks5h://127.0.0.1:10808")
    parser.add_argument("--sft_target", type=int, default=1500, help="SFT 目标生成条数")
    parser.add_argument("--dpo_target", type=int, default=800, help="DPO 目标生成条数")
    parser.add_argument("--sft_out", type=str, default="/data/LLM-Research/02_datasets/distillation/raw/e04_fix_sft_1500.jsonl")
    parser.add_argument("--dpo_out", type=str, default="/data/LLM-Research/02_datasets/distillation/raw/e04_fix_dpo_800.jsonl")
    parser.add_argument("--batch_size", type=int, default=5, help="单次 API 请求生成的样本条数")
    parser.add_argument("--workers", type=int, default=4, help="并发线程数（外部 API 建议 4~8，本地 Ollama 建议 1~2）")
    args = parser.parse_args()

    client = OpenAICompatibleClient(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        proxy=args.proxy,
    )

    t0 = time.time()
    if args.sft_target > 0:
        synthesize_dataset(client, "sft", args.sft_target, args.sft_out, args.batch_size, args.workers)
    if args.dpo_target > 0:
        synthesize_dataset(client, "dpo", args.dpo_target, args.dpo_out, args.batch_size, args.workers)
    print(f"全部合成任务结束，总耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
