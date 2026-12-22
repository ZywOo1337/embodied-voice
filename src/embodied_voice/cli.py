"""Reproducible local commands. No command binds a physical robot transport."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import sys
import unittest

from .channel import ResponseChannel
from .execution import SymbolicExecutor, export_robot_contract
from .experiment import POLICIES, evaluate_cases, run_episode
from .gain import GainModel, evaluate as evaluate_gain, load_jsonl, split_by_group, train
from .grounding import ground_text, normalize_transcript
from .policy import ImpossibleObservationError, choose, posterior
from .reporting import export_evaluation, write_json
from .scenarios import board_scene, builtin_cases, load_cases, save_cases, sorting_scene


ROOT = Path(__file__).resolve().parents[2]


def _model(path: str | None) -> GainModel | None:
    return GainModel.load(path) if path else None


def _semantic_model(path):
    from .gain_v2 import SemanticGainModel
    return SemanticGainModel.load(path) if path else None


def _semantic_options(parser):
    parser.add_argument("--semantic-gain-model", help="v2语义潜在收益模型，保留同语义分区全部问法")
    parser.add_argument("--partition-limit", type=int, default=1)
    parser.add_argument("--ood-mode", choices=("full_scan", "defer"), default="full_scan")


def _episode_summary(episode: dict) -> None:
    print(f"案例：{episode['case_id']}  结果：{episode['outcome']}")
    for event in episode["trace"]:
        print(f"  {event['kind']} | {event['reason']}")
        if "question_id" in event:
            print(f"  问题：{event['prompt']}  合成回答：{event['observed_response']}")
        if "plan" in event:
            print("  目标：" + "; ".join(f"{e['subject']} → {e['value']}" for e in event["plan"]["effects"]))
    print(f"  提问{episode['questions_asked']}次，声明的模拟问答时间{episode['elapsed_interaction_seconds']:.2f}秒")


def _demo(args) -> int:
    ids = {"board": "board_noisy_answer_right", "sorting": "sorting_preserve_yellow"}
    selected = [case for case in builtin_cases() if case.id in (ids.values() if args.scene == "all" else [ids[args.scene]])]
    print("模式：合成语义候选与回答通道 + 本地符号执行；不代表ASR/真机性能。")
    episodes = [run_episode(case, seed=args.seed, budget_seconds=args.budget,
                            policy="semantic_gain" if args.semantic_gain_model else "consequence",
                            gain_model=_model(args.gain_model), question_limit=args.question_limit,
                            semantic_gain_model=_semantic_model(args.semantic_gain_model),
                            partition_limit=args.partition_limit, ood_mode=args.ood_mode) for case in selected]
    for episode in episodes:
        _episode_summary(episode)
    output = write_json(args.output, {"synthetic": True, "robot_connected": False, "episodes": episodes})
    print(f"轨迹已保存：{output.resolve()}")
    return 0


def _evaluate(args) -> int:
    cases = load_cases(args.cases) if args.cases else builtin_cases()
    report = evaluate_cases(cases, repeats=args.repeats, seed=args.seed, budgets=args.budgets,
                            gain_model=_model(args.gain_model), question_limit=args.question_limit,
                            semantic_gain_model=_semantic_model(args.semantic_gain_model),
                            partition_limit=args.partition_limit, ood_mode=args.ood_mode,
                            policies=args.policies)
    paths = export_evaluation(report, args.output)
    print(f"已完成{len(report['episodes'])}次符号回放；合成证据标记：{report['all_synthetic']}。")
    print("工程对照不等于论文完整复现；未调用麦克风、ASR或机器人。")
    for path in paths:
        print(path.resolve())
    return 0


def _train(args) -> int:
    rows = load_jsonl(args.input)
    development, held_out = split_by_group(rows, test_fraction=args.test_fraction, seed=args.seed,
                                          group_fields=tuple(args.group_fields))
    model = train(development, regularization=args.regularization, seed=args.seed)
    model.save(args.output)
    report = {"model": model.to_dict(), "train": evaluate_gain(model, development),
              "held_out": evaluate_gain(model, held_out),
              "split": {"group_fields": args.group_fields,
                        "train_groups": sorted({r['group_id'] for r in development}),
                        "held_out_groups": sorted({r['group_id'] for r in held_out})},
              "claim": "潜在收益回归校验，未验证真实重听、语音或真机提升"}
    write_json(args.report, report)
    print(f"模型：{Path(args.output).resolve()}")
    print(f"训练{len(development)}条，留组验证{len(held_out)}条；全部合成：{model.metadata['all_synthetic']}")
    print(f"训练记录：{Path(args.report).resolve()}")
    return 0


def _fit_channels(args) -> int:
    counts: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    sources = set()
    all_synthetic = True
    count = 0
    for line in Path(args.input).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") not in ("train", "calibration"):
            raise ValueError("回答通道只能使用train/calibration记录，不接受test标签")
        metadata = row.get("metadata", {})
        if not isinstance(metadata.get("synthetic"), bool) or not metadata.get("source"):
            raise ValueError("每条回答需要明确synthetic和source元数据")
        family, truth, observed = row["question_family"], row["true_answer"], row["observed_answer"]
        if not all(isinstance(value, str) and value for value in (family, truth, observed)):
            raise ValueError("回答类别和问题族必须是非空字符串")
        counts[family][truth][observed] += 1
        all_synthetic = all_synthetic and metadata["synthetic"]
        sources.add(metadata["source"])
        count += 1
    if not count:
        raise ValueError("没有可拟合的回答记录")
    provenance = "synthetic_counts_for_validation" if all_synthetic else "user_supplied_calibration_counts_recording_provenance_not_independently_verified"
    channels = {family: ResponseChannel.from_counts(rows, alpha=args.alpha, provenance=provenance).to_dict()
                for family, rows in counts.items()}
    output = write_json(args.output, {"schema_version": 1, "channels_by_family": channels,
                                      "sample_count": count, "all_synthetic": all_synthetic, "sources": sorted(sources),
                                      "scope": "回答通道计数拟合，不自动证明校准质量或真实语音性能"})
    print(f"已拟合{len(channels)}个问题族、{count}条记录：{output.resolve()}")
    return 0


def _train_v2(args) -> int:
    from .gain_v2 import load_jsonl, split_by_group, train, evaluate
    rows = load_jsonl(args.input)
    predefined = any("split" in row for row in rows)
    if predefined:
        from .research_data import split_dataset
        splits = split_dataset(rows)
        development, held_out = splits["train"], splits["test"]
        calibration = splits["calibration"]
    else:
        development, held_out = split_by_group(rows, test_fraction=args.test_fraction, seed=args.seed)
        calibration = []
    model = train(development, regularization=args.regularization, seed=args.seed)
    model.save(args.output)
    write_json(args.report, {
        "model": model.to_dict(), "train": evaluate(model, development),
        "held_out": evaluate(model, held_out),
        "calibration": evaluate(model, calibration) if calibration else None,
        "split": {"predefined_respected": predefined,
                  "train_groups": sorted({r['group_id'] for r in development}),
                  "calibration_groups": sorted({r['group_id'] for r in calibration}),
                  "held_out_groups": sorted({r['group_id'] for r in held_out})},
        "scope": "合成符号契约标签回归；测试为未见场景包，不代表未见语言结构、真实语音或论文性能"})
    print(f"第二版训练{len(development)}条、留组验证{len(held_out)}条：{Path(args.output).resolve()}")
    return 0


def _make_research_data(args) -> int:
    from .research_data import write_dataset
    manifest = write_dataset(args.output_dir, seed=args.seed, families_per_domain=args.families_per_domain)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _build_labels(args) -> int:
    from .counterfactual import build_records
    raw_rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    rows = build_records(raw_rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(json.dumps(row, ensure_ascii=False, allow_nan=False) for row in rows) + "\n", encoding="utf-8")
    print(f"已按独立任务标注生成{len(rows)}条理想修复潜在收益标签：{output.resolve()}")
    print("标签不是实际重听收益；真实来源需另行核验。")
    return 0


def _transcribe(args) -> int:
    transcript = _recognizer(args).transcribe(args.wav)
    path = write_json(args.output, transcript.to_dict())
    print(f"转写：{transcript.text}\n记录：{path.resolve()}")
    return 0


def _recognizer(args):
    if args.backend == "vosk":
        from .vosk_speech import VoskLocalRecognizer
        return VoskLocalRecognizer(args.model_dir, python_executable=args.asr_python)
    if not args.model_dir:
        raise ValueError("FunASR需要显式提供--model-dir")
    from .speech import FunASRLocalRecognizer
    return FunASRLocalRecognizer(args.model_dir, device=args.device)


def _speech_options(parser):
    parser.add_argument("--backend", choices=("vosk", "funasr"), default="vosk")
    parser.add_argument("--model-dir")
    parser.add_argument("--asr-python", help="Vosk独立环境Python路径；默认.venv-asr")
    parser.add_argument("--device", default="cpu", help="仅FunASR使用")


def _interact(args) -> int:
    scene = board_scene() if args.scene == "board" else sorting_scene()
    executor = SymbolicExecutor(scene)
    version = 1
    events = []
    semantic_model = _semantic_model(args.semantic_gain_model)
    initial = args.text
    if args.wav:
        transcript = _recognizer(args).transcribe(args.wav)
        initial = transcript.text
        events.append({"speech": transcript.to_dict()})
    print("本地符号交互，无真机连接。输入q退出。多轮回答当前从键盘读取，不是录音。")
    print("棋盘示例：按机器人视角把蓝色棋子放到右上角")
    print("分拣示例：把蓝色物体都放左区，黄色保持原位")
    answers = iter(args.answer or [])
    while True:
        try:
            text = initial if initial is not None else input("指令> ").strip()
        except EOFError:
            break
        if text.lower() in ("q", "quit", "exit"):
            break
        executor.command_version = version
        public = ground_text(text, executor.scene)
        candidates = public.candidates
        event = {"text": text, "normalized_text": normalize_transcript(text),
                 "text_normalization": "join_CJK_token_whitespace_only_no_word_repair",
                 "evidence_source": public.evidence_source,
                 "scene_before": asdict(executor.scene), "steps": []}
        for _ in range(4):
            audit = None
            if semantic_model is not None:
                from .semantic_policy import choose_semantic
                decision, audit = choose_semantic(candidates, executor.scene, public.questions,
                                                  public.channels, semantic_model,
                                                  partition_limit=args.partition_limit,
                                                  ood_mode=args.ood_mode, command_version=version)
            else:
                decision = choose(candidates, executor.scene, public.questions, public.channels, command_version=version)
            event["steps"].append({"decision": asdict(decision), "weights": {c.intent.id: c.weight for c in candidates}})
            if audit is not None:
                event["steps"][-1]["semantic_selection"] = audit
            if decision.kind == "ask":
                print(decision.question.prompt)
                try:
                    reply = next(answers) if args.answer else input("回答> ").strip()
                except (StopIteration, EOFError):
                    print("没有收到有效回答，暂缓执行。")
                    break
                label = f"选项{reply}" if reply.isdigit() else reply
                try:
                    candidates = posterior(candidates, decision.question, label, public.channels[decision.question.id])
                except ImpossibleObservationError:
                    print("回答未对应任何已注册选项，保持原候选并暂缓执行。")
                    break
                event["steps"][-1]["typed_reply"] = label
                continue
            if decision.kind == "execute":
                result = executor.execute(decision.plan, f"interactive:{version}")
                event["execution"] = asdict(result)
                print("符号状态核验完成。" if result.verified else f"未确认完成：{result.error}")
                print(json.dumps(executor.scene.locations, ensure_ascii=False))
            else:
                detail = candidates[0].intent.description if candidates[0].intent.unknown else decision.reason
                print(f"暂不执行：{detail}")
            break
        event["scene_after"] = asdict(executor.scene)
        events.append(event)
        version += 1
        if initial is not None:
            break
    path = write_json(args.output, {"mode": "symbolic_interactive", "robot_connected": False, "events": events})
    print(f"交互记录：{path.resolve()}")
    return 0


def _robot_dry_run(args) -> int:
    from .legacy_chess import build_legacy_dry_run
    scene = board_scene() if args.scene == "board" else sorting_scene()
    public = ground_text(args.text, scene)
    decision = choose(public.candidates, scene, public.questions, public.channels)
    report = {
        "schema": "robot_dry_run_cli_v1", "mode": "local_fixture_review_only",
        "text": args.text, "scene_source": "builtin_symbolic_fixture_not_camera",
        "scene": asdict(scene), "decision": asdict(decision),
        "robot_command_sent": False, "physical_verified": False,
        "ready_for_physical_execution": False, "protocol_draft": None,
    }
    if decision.kind != "execute":
        report["status"] = "blocked_by_semantic_decision"
    else:
        try:
            report["protocol_draft"] = build_legacy_dry_run(
                decision.plan, scene, wire_piece_id=args.wire_piece_id)
            report["status"] = "protocol_draft_created_physical_binding_pending"
        except ValueError as error:
            report["status"] = "blocked_by_legacy_capabilities"
            report["error"] = str(error)
    output = write_json(args.output, report)
    print(f"无动作协议审阅：{report['status']}")
    print("场景来自本地样例；物理棋子、标定和动作完成反馈均未绑定。")
    if report["protocol_draft"]:
        print(f"协议草稿：{report['protocol_draft']['wire_tuple']}")
    print(f"记录：{output.resolve()}")
    return 0 if report["protocol_draft"] else 2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="动作后果感知语音交互：本地研究原型")
    sub = parser.add_subparsers(dest="command", required=True)
    from .recording_cli import register_commands
    register_commands(sub, ROOT)
    local_web = sub.add_parser("serve", help="启动本机文字/WAV交互演示页面")
    local_web.add_argument("--port", type=int, default=8765)
    def do_serve(args):
        from .webapp import serve
        return serve(args.port)
    local_web.set_defaults(func=do_serve)
    demo = sub.add_parser("demo", help="运行棋盘与规则分拣合成闭环")
    demo.add_argument("--scene", choices=("board", "sorting", "all"), default="all")
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument("--budget", type=float, default=7.0)
    demo.add_argument("--gain-model")
    demo.add_argument("--question-limit", type=int)
    _semantic_options(demo)
    demo.add_argument("--output", default=str(ROOT / "outputs/demo.json"))
    demo.set_defaults(func=_demo)
    evaluate = sub.add_parser("evaluate", help="运行四个工程对照并导出报告")
    evaluate.add_argument("--cases")
    evaluate.add_argument("--repeats", type=int, default=20)
    evaluate.add_argument("--seed", type=int, default=7)
    evaluate.add_argument("--budgets", type=float, nargs="+", default=(0, 3, 6))
    evaluate.add_argument("--gain-model")
    evaluate.add_argument("--question-limit", type=int)
    evaluate.add_argument("--policies", nargs="+", choices=(*POLICIES, "semantic_gain", "semantic_exact", "bounded"),
                          help="指定工程对照；bounded复用已查看数据时仅作诊断回归")
    _semantic_options(evaluate)
    evaluate.add_argument("--output", default=str(ROOT / "outputs/evaluation.json"))
    evaluate.set_defaults(func=_evaluate)
    training = sub.add_parser("train-gain", help="训练潜在收益估计器，按group_id留组验证")
    training.add_argument("--input", default=str(ROOT / "data/gain_examples.synthetic.jsonl"))
    training.add_argument("--output", default=str(ROOT / "artifacts/gain_model.synthetic.json"))
    training.add_argument("--report", default=str(ROOT / "outputs/gain_training.synthetic.json"))
    training.add_argument("--test-fraction", type=float, default=0.25)
    training.add_argument("--seed", type=int, default=7)
    training.add_argument("--regularization", type=float, default=0.001)
    training.add_argument("--group-fields", nargs="+", default=["group_id"])
    training.set_defaults(func=_train)
    training2 = sub.add_parser("train-gain-v2", help="训练只使用公开语义特征与任务损失标签的第二版模型")
    training2.add_argument("--input", default=str(ROOT / "data/research_v2.synthetic/gain_records.synthetic.jsonl"))
    training2.add_argument("--output", default=str(ROOT / "artifacts/gain_model.v2.synthetic.json"))
    training2.add_argument("--report", default=str(ROOT / "outputs/gain_training.v2.synthetic.json"))
    training2.add_argument("--test-fraction", type=float, default=.25)
    training2.add_argument("--seed", type=int, default=7)
    training2.add_argument("--regularization", type=float, default=.001)
    training2.set_defaults(func=_train_v2)
    research_data = sub.add_parser("make-research-data", help="生成可复算plan_loss标签与冻结场景包；不覆盖已有文件")
    research_data.add_argument("--output-dir", default=str(ROOT / "data/research_v2.synthetic"))
    research_data.add_argument("--seed", type=int, default=23)
    research_data.add_argument("--families-per-domain", type=int, default=6)
    research_data.set_defaults(func=_make_research_data)
    labels = sub.add_parser("build-labels", help="从独立任务标注和固定解析器前后契约计算反事实标签")
    labels.add_argument("--input", default=str(ROOT / "data/counterfactual_examples.synthetic.jsonl"))
    labels.add_argument("--output", default=str(ROOT / "data/gain_from_contracts.synthetic.jsonl"))
    labels.set_defaults(func=_build_labels)
    fit = sub.add_parser("fit-channel", help="只用开发/校准回答记录拟合通道")
    fit.add_argument("--input", required=True)
    fit.add_argument("--output", default=str(ROOT / "artifacts/response_channels.json"))
    fit.add_argument("--alpha", type=float, default=1.0)
    fit.set_defaults(func=_fit_channels)
    speech = sub.add_parser("transcribe", help="使用本地Vosk或FunASR识别实际WAV文件")
    speech.add_argument("--wav", required=True)
    _speech_options(speech)
    speech.add_argument("--output", default=str(ROOT / "outputs/transcript.json"))
    speech.set_defaults(func=_transcribe)
    interactive = sub.add_parser("interact", help="输入中文指令，测试语义候选与符号执行")
    interactive.add_argument("--scene", choices=("board", "sorting"), default="board")
    interactive.add_argument("--text")
    interactive.add_argument("--wav")
    _speech_options(interactive)
    _semantic_options(interactive)
    interactive.add_argument("--answer", action="append")
    interactive.add_argument("--output", default=str(ROOT / "outputs/interaction.json"))
    interactive.set_defaults(func=_interact)
    examples = sub.add_parser("export-examples", help="导出公开输入与私有评测标签分离的案例")
    examples.add_argument("--output", default=str(ROOT / "data/episodes.synthetic.jsonl"))
    examples.set_defaults(func=lambda args: print(save_cases(builtin_cases(), args.output).resolve()) or 0)
    contract = sub.add_parser("export-contract", help="导出抽象任务契约，不发送机器人命令")
    contract.add_argument("--scene", choices=("board", "sorting"), default="board")
    contract.add_argument("--text", required=True)
    contract.add_argument("--output", default=str(ROOT / "outputs/robot_contract.json"))
    def do_contract(args):
        scene = board_scene() if args.scene == "board" else sorting_scene()
        public = ground_text(args.text, scene)
        decision = choose(public.candidates, scene, [], {})
        if decision.kind != "execute":
            raise ValueError("目标尚未明确且可执行，请补全对象、目标与视角")
        print(export_robot_contract(decision.plan, scene, args.output).resolve())
        return 0
    contract.set_defaults(func=do_contract)
    robot_dry_run = sub.add_parser("robot-dry-run", help="按已核验真实协议生成草稿，不连接或发送机器人命令")
    robot_dry_run.add_argument("--scene", choices=("board", "sorting"), default="board")
    robot_dry_run.add_argument("--text", required=True)
    robot_dry_run.add_argument("--wire-piece-id", type=int, default=1,
                               help="旧协议兼容字段1..4，下位机实际忽略此编号")
    robot_dry_run.add_argument("--output", default=str(ROOT / "outputs/robot_dry_run.real_protocol.json"))
    robot_dry_run.set_defaults(func=_robot_dry_run)
    check = sub.add_parser("check", help="运行本地逻辑与回归测试")
    def do_check(args):
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(ROOT / "tests")))
        return 0 if result.wasSuccessful() else 1
    check.set_defaults(func=do_check)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        print(f"操作失败：{error}", file=sys.stderr)
        return 2
