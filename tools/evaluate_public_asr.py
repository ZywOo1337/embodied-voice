"""Evaluate all frozen public jobs with one local reference-free Vosk worker."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from html import escape
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embodied_voice.public_asr import load_public_jobs, score_public_corpus


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/public_aishell_hotwords_235")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/public_aishell_hotwords235_20261027")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/vosk-model-small-cn-0.22")
    parser.add_argument("--asr-python", type=Path, default=ROOT / (".venv-asr/Scripts/python.exe" if os.name == "nt" else ".venv-asr/bin/python"))
    args = parser.parse_args(argv)
    prepared, output = args.prepared.resolve(), args.output_dir.resolve()
    jobs_path = prepared / "public_jobs.jsonl"
    jobs = load_public_jobs(jobs_path)
    # Freeze selection/provenance before decoding; private reference text is
    # deliberately not read until the worker has exited.
    provenance = json.loads((prepared / "provenance.json").read_text(encoding="utf-8"))
    if (provenance.get("original_dataset") != "AISHELL-1" or len(jobs) != 235
            or provenance.get("recording_count") != len(jobs)
            or len({row["speaker_id"] for row in jobs}) != 20):
        raise ValueError("This report protocol is specific to the named AISHELL-1 235-recording/20-speaker subset")
    if not args.asr_python.is_file() or not (args.model_dir / "am/final.mdl").is_file():
        raise ValueError("Prepared local Vosk runtime/model is required")
    output.mkdir(parents=True, exist_ok=False)
    frozen = {"recording_ids": [row["recording_id"] for row in jobs],
              "jobs_sha256": hashlib.sha256(jobs_path.read_bytes()).hexdigest(),
              "reference_file_sha256": hashlib.sha256((prepared / "references.private.jsonl").read_bytes()).hexdigest(),
              "actual_model_directory": str(args.model_dir.resolve()),
              "model_asset_sha256": {path.relative_to(args.model_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                                     for path in sorted(args.model_dir.rglob("*")) if path.is_file()},
              "corpus": provenance, "hotwords_provided": False,
              "decoding_parameters": f"Vosk {args.model_dir.name} default unconstrained decoding; new recognizer per WAV, one shared model",
              "frozen_before_decode_utc": datetime.now(timezone.utc).isoformat()}
    write_json(output / "frozen_protocol.json", frozen)
    environment = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8")
    arguments = [str(args.asr_python.resolve()), "-m", "embodied_voice.public_asr", "--worker",
                 "--model-dir", str(args.model_dir.resolve()), "--public-jobs", str(jobs_path)]
    results, worker_info = [], None
    started = perf_counter()
    with (output / "worker.stderr.txt").open("x", encoding="utf-8") as errors, (output / "transcripts.jsonl").open("x", encoding="utf-8") as stream:
        process = subprocess.Popen(arguments, stdout=subprocess.PIPE, stderr=errors, env=environment,
                                   text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        timer = threading.Timer(1800, process.kill)
        timer.start()
        try:
            for line in process.stdout:
                row = json.loads(line)
                if row.get("kind") == "worker_ready":
                    worker_info = row
                    print(f"模型已加载：{row['model_load_seconds']:.2f}秒；开始{len(jobs)}条公开语音。", flush=True)
                elif row.get("kind") == "transcript":
                    results.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    if len(results) % 20 == 0 or len(results) == len(jobs):
                        print(f"公开语音进度：{len(results)}/{len(jobs)}；累计{perf_counter()-started:.1f}秒", flush=True)
                else:
                    raise ValueError("Unexpected local worker record")
            return_code = process.wait(timeout=10)
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)
            process.stdout.close()
    worker_wall_seconds = perf_counter() - started
    # Raw annotation bytes were hashed only; parsed transcripts enter scoring here.
    if hashlib.sha256((prepared / "references.private.jsonl").read_bytes()).hexdigest() != frozen["reference_file_sha256"]:
        raise ValueError("Reference annotations changed during evaluation")
    references = read_jsonl(prepared / "references.private.jsonl")
    scores = score_public_corpus(jobs, references, results)
    report = {"schema_version": 1, "date": "2026-10-27", "dataset": "AISHELL-1",
              "subset": "ModelScope hotword-targeted test subset, all 235 supplied recordings",
              "selection_scope": "Not random, not the complete AISHELL-1 test split",
              "source": "public_human_corpus_declared_by_provider", "synthetic": False,
              "source_authenticity_independently_verified": False,
              "pretrained_model_training_overlap": "unknown; benchmark is not certified unseen-data generalization",
              "model": args.model_dir.name, "worker": worker_info,
              "worker_return_code": return_code, "worker_wall_seconds": worker_wall_seconds,
              "pipeline_wall_seconds": perf_counter()-started,
              "model_asset_sha256": frozen["model_asset_sha256"],
              "reference_file_sha256": frozen["reference_file_sha256"],
              "decode_seconds_total": sum(row.get("decode_seconds", 0) for row in results),
              "audio_duration_seconds": sum(row["duration_seconds"] for row in jobs),
              "hotwords_or_references_passed_to_decoder": False, "parameters_tuned_on_test": False,
              "corpus_provenance": provenance, "scores": scores,
              "robot_connected": False, "own_microphone_used": False,
              "claim": "General Mandarin ASR baseline on a named public subset, not an embodied-method or paper-superiority result"}
    write_json(output / "evaluation.json", report)
    overall = scores["overall_failure_as_empty"]
    interval = scores["speaker_cluster_bootstrap_95_percent"]
    interval_text = f"{interval['lower']:.2%}–{interval['upper']:.2%}" if interval else "不适用"
    summary = f"{len(jobs)}条／{scores['speaker_count']}位说话人，CER {overall['cer']:.2%}（{overall['edits']}/{overall['reference_characters']}），解码错误{scores['decode_errors']}条。"
    caveat = "公开真人语料的热词定向子集，非随机抽样、非AISHELL-1全量测试；预训练重叠未知。未向识别器提供热词或参考答案，未据此调参。"
    markdown = ["# 公开真人语音ASR基准", "", "2026-10-27；Vosk small-cn-0.22。", "", summary, "", caveat, "",
                f"全失败按空转写计分；仅完成解码CER另存JSON。按说话人整组bootstrap的条件95%区间：{interval_text}，不代表其他语料或总体人群。", "",
                "## 每位说话人", "", "| 说话人 | 条数 | 编辑/参考字符 | CER |", "|---|---:|---:|---:|"]
    cells = []
    for speaker, stats in scores["by_speaker"].items():
        markdown.append(f"| {speaker} | {stats['recordings']} | {stats['edits']}/{stats['reference_characters']} | {stats['cer']:.2%} |")
        cells.append(f"<tr><td>{escape(speaker)}</td><td>{stats['recordings']}</td><td>{stats['edits']}/{stats['reference_characters']}</td><td>{stats['cer']:.2%}</td></tr>")
    markdown.extend(["", "该基准不含场景、动作目标或交互问答，不能给出具身任务成功率。完整原始转写、失败、来源、冻结ID与参考评分分别保存。"])
    (output / "report.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>公开真人语音ASR基准</title><style>body{max-width:1040px;margin:40px auto;padding:0 20px;font:16px/1.8 'Microsoft YaHei',sans-serif;background:#f4f6f3;color:#173d39}.scope{background:#fff1d9;border-left:4px solid #b5813d;padding:16px}table{border-collapse:collapse;background:white;width:100%}td,th{padding:8px 14px;border:1px solid #c7d9d0;text-align:left}th{background:#e1ebe5}a{color:#176359}</style><h1>公开真人语音ASR基准</h1><p>2026-10-27 · Vosk small-cn-0.22 · AISHELL-1热词定向子集</p><p><strong>""" + escape(summary) + "</strong></p><p class='scope'>" + escape(caveat) + "</p><p>按说话人整组bootstrap的条件95%区间：" + interval_text + "。只描述当前定向子集的条件不确定性，不代表总体或机器人性能。解码错误按空转写保留在主CER分母中。</p><table><tr><th>说话人</th><th>条数</th><th>编辑/参考字符</th><th>CER</th></tr>" + "".join(cells) + "</table><p>未提供场景、动作目标或澄清问答，因此没有具身任务成功率或论文优势结论。</p><p><a href='evaluation.json'>逐条评分与来源</a> · <a href='transcripts.jsonl'>原始转写</a> · <a href='frozen_protocol.json'>冻结测试协议</a> · <a href='report.md'>文字报告</a></p></html>"
    (output / "report.html").write_text(html, encoding="utf-8")
    print(summary, flush=True)
    print(output / "report.html", flush=True)
    return 0 if return_code == 0 and not scores["decode_errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
