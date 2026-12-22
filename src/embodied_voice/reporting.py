"""Readable evidence export; synthetic replay labels stay visible everywhere."""

from __future__ import annotations

from html import escape
import json
from pathlib import Path


POLICY_LABELS = {"top1": "直接采用最高候选", "fixed": "固定复述对照", "ideal_channel": "理想回答规划消融", "consequence": "回答通道积分决策", "semantic_gain": "语义收益分组＋回答通道积分", "semantic_exact": "精确潜在收益分组＋回答通道积分", "bounded": "理想信息风险下界剪枝"}


def write_json(path: str | Path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return path


def _percent(value) -> str:
    return "—" if value is None else f"{100*value:.1f}%"


def export_evaluation(report: dict, output: str | Path) -> list[Path]:
    json_path = write_json(output, report)
    markdown = [
        "# 本地机制回放结果", "",
        "本报告为符号状态和声明的回答通道回放。内置数据全部合成，不代表真实ASR、真人交互或KUAVO性能，也不是论文排名。", "",
        "问答时间为案例指定的模拟秒数；计算时间单独记录。案例和重复抽样不构成独立真实说话人证据。", "",
        "| 策略 | 问答预算 秒 | 明确可执行任务 | 成功 | 错误执行 | 未执行 | 平均提问 | 模拟问答秒数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    body = []
    for row in report["summary"]:
        label = POLICY_LABELS[row["policy"]]
        markdown.append(f"| {label} | {row['budget_seconds']:g} | {row['actionable_count']} | {row['actionable_success_count']} ({_percent(row['actionable_success_rate'])}) | {row['actionable_wrong_execution_count']} ({_percent(row['wrong_execution_rate'])}) | {row['actionable_defer_count']} | {row['mean_questions']:.2f} | {row['mean_interaction_seconds']:.2f} |")
        success = row["actionable_success_rate"] or 0
        wrong = row["wrong_execution_rate"] or 0
        body.append(
            "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in
            (label, row["budget_seconds"], row["actionable_count"], row["actionable_success_count"], row["actionable_wrong_execution_count"], row["actionable_defer_count"]))
            + f"<td><div class='bar'><span style='width:{success*100:.2f}%'></span></div>{_percent(success)}</td>"
            + f"<td><div class='bar error'><span style='width:{wrong*100:.2f}%'></span></div>{_percent(wrong)}</td></tr>"
        )
    markdown.extend(["", "不可执行任务与未知任务的正确拒绝计数、完整轨迹和真值使用位置见同名JSON。场景过期时输出需要新观测，不伪造相机刷新。", "", "## 证据范围", ""])
    markdown.extend(f"- {caveat}" for caveat in report["caveats"])
    md_path = json_path.with_suffix(".md")
    md_path.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>具身语音交互 本地机制回放</title><style>
body{max-width:1160px;margin:40px auto;padding:0 24px;font:16px/1.7 'Microsoft YaHei',sans-serif;color:#142533;background:#f7f9fc}
h1{font-size:29px;line-height:1.35}p{max-width:1000px}table{border-collapse:collapse;background:white;width:100%;font-size:14px}
td,th{padding:12px;border:1px solid #d9e1e8;text-align:left}th{background:#e8eef6}.bar{height:8px;width:100px;background:#edf1f5}.bar span{display:block;height:100%;background:#2668af}.error span{background:#c75546}li{margin:8px 0}code{background:#edf1f5;padding:2px 5px}
</style><h1>具身语音交互 本地机制回放</h1><p><strong>合成数据 · 符号执行 · 无真机连接</strong></p>
<p>这些结果用于检查决策积分、预算约束和实验记录。它们不代表真实语音效果、机器人性能或对近期论文的超越。问答时间来自合成案例声明，计算耗时另存JSON。</p>
<table><thead><tr><th>工程策略</th><th>预算秒数</th><th>可执行任务</th><th>成功数</th><th>错误数</th><th>未执行数</th><th>成功率</th><th>错误执行率</th></tr></thead><tbody>""" + "".join(body) + "</tbody></table><h2>解释范围</h2><ul>" + "".join(f"<li>{escape(c)}</li>" for c in report["caveats"]) + "</ul><p>原始轨迹：<code>" + escape(json_path.name) + "</code>。本文件不加载任何远程资源。</p></html>"
    html_path = json_path.with_suffix(".html")
    html_path.write_text(html, encoding="utf-8")
    return [json_path, md_path, html_path]
