"""Actual-ASR diagnostic over clean and artificial Gaussian-noise derivatives."""
from __future__ import annotations

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embodied_voice.audio_noise import create_variant, inherited_provenance
from embodied_voice.grounding import ground_text
from embodied_voice.policy import choose
from embodied_voice.recordings import character_error_rate, critical_word_errors
from embodied_voice.scenarios import board_scene, sorting_scene
from embodied_voice.vosk_speech import VoskLocalRecognizer

CONDITIONS = (("clean", None), ("snr20", 20.0), ("snr10", 10.0), ("snr0", 0.0))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, ensure_ascii=False, indent=2, allow_nan=False)


def aggregate(rows):
    successful = [row for row in rows if row["status"] == "ok"]
    count = sum(row["characters"]["reference_units"] for row in successful)
    edits = sum(row["characters"]["edits"] for row in successful)
    critical = {}
    for kind in ("position", "negation"):
        units = sum(row["critical"][kind]["reference_units"] for row in successful)
        mistakes = sum(row["critical"][kind]["edits"] for row in successful)
        critical[kind] = {"reference_tokens": units, "edits": mistakes,
                          "error_rate": mistakes / units if units else None}
    return {"recordings": len(rows), "asr_successes": len(successful),
            "asr_errors": len(rows) - len(successful), "reference_characters_scored": count,
            "character_edits": edits, "cer": edits / count if count else None,
            "critical": critical, "grammar_routes": dict(Counter(row["grammar_route"] for row in successful)),
            "metric_scope": "transcription plus lexical tokens; grammar route is not semantic correctness",
            "semantic_task_success_rate": None, "physical_success_rate": None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/speech_fixtures.synthetic/manifest.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/noise_benchmark_20261027.synthetic")
    parser.add_argument("--model-dir")
    parser.add_argument("--asr-python")
    parser.add_argument("--seed", type=int, default=20261027)
    args = parser.parse_args(argv)
    source_manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    originals = source_manifest["records"]
    if not originals or len({record["id"] for record in originals}) != len(originals):
        raise ValueError("Original records must be nonempty and have unique IDs")
    # Validate sources, paths and references before reserving the new directory.
    for record in originals:
        inherited_provenance(record)
        if not isinstance(record.get("reference_text"), str) or not record["reference_text"].strip():
            raise ValueError("Each original needs an explicitly supplied evaluation reference")
        if not Path(record["wav_path"]).is_file():
            raise ValueError("An original waveform is missing")
        if record.get("domain") not in ("board", "sorting"):
            raise ValueError("Domain must be board or sorting")
        if not record["id"].isascii() or not record["id"].isalnum():
            raise ValueError("Fixture IDs must be ASCII alphanumeric")
    recognizer = VoskLocalRecognizer(args.model_dir, python_executable=args.asr_python)
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    audio_dir = root / "wav"
    audio_dir.mkdir()
    references = {record["id"]: record["reference_text"] for record in originals}
    jobs = []
    for condition, snr_db in CONDITIONS:
        for record in originals:
            variant = create_variant(record["wav_path"], audio_dir / f"{record['id']}.{condition}.wav",
                                     condition=condition, snr_db=snr_db, seed=args.seed)
            jobs.append({"recording_id": f"{record['id']}_{condition}", "domain": record["domain"],
                         **inherited_provenance(record), **variant})
    # Public jobs explicitly omit all reference text and independent targets.
    with (root / "public_jobs.jsonl").open("x", encoding="utf-8") as stream:
        for job in jobs:
            stream.write(json.dumps(job, ensure_ascii=False, allow_nan=False) + "\n")
    details = []
    with (root / "transcripts.jsonl").open("x", encoding="utf-8") as stream:
        for index, job in enumerate(jobs, 1):
            began = perf_counter()
            result = {"recording_id": job["recording_id"], "condition": job["condition"],
                      "source": job["source"], "source_group_id": job["source_group_id"], "split": job["split"]}
            try:
                # This recognizer receives just the actual WAV path, never the
                # task reference or desired semantic target.
                transcript = recognizer.transcribe(job["audio_path"])
                result.update(status="ok", transcript=transcript.to_dict())
            except (ValueError, OSError, RuntimeError) as exc:
                result.update(status="error", error=str(exc))
            result["cold_worker_seconds"] = perf_counter() - began
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            # Evaluation begins after transcription. It never changes the
            # transcript or retry-selects outputs using a desired reference.
            scored = {"recording_id": job["recording_id"], "condition": job["condition"],
                      "source": job["source"], "source_group_id": job["source_group_id"], "split": job["split"],
                      "status": result["status"]}
            if result["status"] == "ok":
                text = result["transcript"]["text"]
                reference = references[job["original_recording_id"]]
                public = ground_text(text, board_scene() if job["domain"] == "board" else sorting_scene())
                decision = choose(public.candidates, public.scene, public.questions, public.channels)
                scored.update(text=text, reference_text=reference,
                              characters=character_error_rate(reference, text),
                              critical=critical_word_errors(reference, text),
                              grammar_route=decision.kind,
                              unknown_reason=public.candidates[0].intent.description if public.candidates[0].intent.unknown else None)
            else:
                scored["error"] = result["error"]
            details.append(scored)
            print(f"[{index}/{len(jobs)}] {job['recording_id']} {result['status']} {result['cold_worker_seconds']:.2f}s", flush=True)
    scope = "合成语音与人工Gaussian噪声压力测试；不代表真人语音、真实房间噪声、语义任务准确率或真机效果。"
    report = {"schema_version": 1, "date": "2026-10-27", "seed": args.seed,
              "scope": scope, "original_recording_count": len(originals), "variant_count": len(jobs),
              "source_counts": dict(Counter(job["source"] for job in jobs)),
              "snr_definition": "full_waveform_RMS_including_silence",
              "source_authenticity_verified": False, "human_recordings_tested": any(job["source"] == "human" for job in jobs),
              "microphone_used": False, "robot_connected": False,
              "independence": "32 variants retain 8 original source groups and one TTS voice; derivatives are not independent speakers",
              "references": "Original manifest TTS script references, not human listening annotations",
              "model_tuned_on_results": False, "grammar_tuned_on_results": False,
              "latency_scope": "cold worker including model load; not steady-state service latency",
              "normalization": "CER: NFKC/lowercase/remove whitespace and Unicode punctuation",
              "conditions": {condition: aggregate([row for row in details if row["condition"] == condition])
                             for condition, _ in CONDITIONS}, "details": details}
    write_json(root / "noise_manifest.json", {"records": jobs, "source_manifest": str(args.manifest.resolve()),
                                                "reference_text_in_public_jobs": False})
    write_json(root / "evaluation.json", report)
    rows = ["| 条件 | 识别成功/总数 | CER | 位置词编辑/参考词 | 否定词编辑/参考词 | 语法规程 |", "|---|---:|---:|---:|---:|---|"]
    cells = []
    for condition, values in report["conditions"].items():
        position, negation = values["critical"]["position"], values["critical"]["negation"]
        row = [condition, f"{values['asr_successes']}/{values['recordings']}",
               f"{values['cer']:.2%}" if values["cer"] is not None else "无可评分结果",
               f"{position['edits']}/{position['reference_tokens']}", f"{negation['edits']}/{negation['reference_tokens']}",
               json.dumps(values["grammar_routes"], ensure_ascii=False)]
        rows.append("| " + " | ".join(row) + " |")
        cells.append("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>")
    markdown = ["# 本地语音抗噪压力测试", "", scope, "", "2026-10-27；8条原始TTS，4个条件，32个实际Vosk解码。", "", *rows, "",
                "SNR使用包括静音的完整波形RMS；噪声为按原始SHA256/条件固定种子的Gaussian人工噪声。信号和噪声共同缩放避免削波，实测量见noise_manifest.json。", "",
                "所有条件保留相同原始录音组及split，没有生成新独立说话人。原始音频、模型及语法未按本次结果修改。错误完整保留；grammar_route只表示规则路由，不表示语义准确。", "",
                "识别错误与关键位置/否定词必须逐条检查；小样本合成词面结果不能支撑近期论文优势。"]
    with (root / "report.md").open("x", encoding="utf-8") as output:
        output.write("\n".join(markdown) + "\n")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>本地语音抗噪压力测试</title><style>body{font:16px/1.8 'Microsoft YaHei',sans-serif;max-width:1120px;margin:36px auto;padding:0 20px;background:#f4f6f3;color:#173b39}table{border-collapse:collapse;background:white;width:100%}td,th{padding:10px;border:1px solid #c8d8d0;text-align:left}th{background:#e1ebe5}.scope{padding:16px;background:#fff0d8;border-left:4px solid #ba7f36}.wrap{overflow:auto}code{overflow-wrap:anywhere}</style><h1>本地语音抗噪压力测试</h1><p class="scope">""" + escape(scope) + "</p><p>2026-10-27 · 8条原始TTS · 32条实际解码 · clean/20dB/10dB/0dB</p><div class='wrap'><table><tr><th>条件</th><th>识别成功/总数</th><th>CER</th><th>位置词编辑/参考词</th><th>否定词编辑/参考词</th><th>语法规程</th></tr>" + "".join(cells) + "</table></div><p>SNR按包含静音的全波形RMS定义；Gaussian噪声由固定种子生成。信号与噪声共同缩放以防削波，实测SNR、缩放、源哈希和分组见noise_manifest.json。</p><p>派生音频仍属于原始8个组、同一TTS声音，不能当作32名说话人。模型、语法和阈值未按本次结果调整。规程execute/ask/defer是规则路由，未核验语义目标或物理效果。</p><p><a href='evaluation.json'>逐条评分</a> · <a href='transcripts.jsonl'>全部原始转写</a> · <a href='noise_manifest.json'>噪声及来源元数据</a> · <a href='report.md'>文字说明</a></p></html>"
    with (root / "report.html").open("x", encoding="utf-8") as output:
        output.write(html)
    print(json.dumps(report["conditions"], ensure_ascii=False, indent=2), flush=True)
    return 1 if any(row["status"] != "ok" for row in details) else 0


if __name__ == "__main__":
    raise SystemExit(main())
