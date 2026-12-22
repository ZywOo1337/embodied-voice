"""Small transparent Chinese grammar for local demonstrations.

This is NOT a trained LLM or ASR N-best decoder. It retains task/frame
ambiguity and rejects unsupported syntax instead of silently filling slots.
"""

from __future__ import annotations

import itertools
import re

from .channel import ResponseChannel
from .models import Candidate, Effect, Intent, Question, Scene
from .scenarios import PublicInput


def _unknown(text: str, scene: Scene, reason: str) -> PublicInput:
    return PublicInput(scene.copy(), [Candidate(Intent("unknown", unknown=True, description=reason), 1.0)],
                       [], {}, text, "rule_grounder_explicit_unknown_not_ASR_confidence")


def _region(text: str, scene: Scene) -> str | None:
    for region in scene.regions:
        if re.search(r"(?<![A-Za-z0-9_])" + re.escape(region) + r"(?![A-Za-z0-9_])", text):
            return region
    if scene.id == "board":
        names = {
            "左上": "r1c1", "上中": "r1c2", "右上": "r1c3",
            "左中": "r2c1", "中间": "r2c2", "正中": "r2c2", "右中": "r2c3",
            "左下": "r3c1", "下中": "r3c2", "右下": "r3c3",
        }
        matches = {region for name, region in names.items() if name in text}
        digits = {"一": "1", "二": "2", "三": "3", "1": "1", "2": "2", "3": "3"}
        for row, col in re.findall(r"第?([一二三123])行第?([一二三123])列", text):
            matches.add(f"r{digits[row]}c{digits[col]}")
        return matches.pop() if len(matches) == 1 else None
    matches = set()
    if "左区" in text or "左侧区域" in text or "左边" in text:
        matches.add("left_zone")
    if "右区" in text or "右侧区域" in text or "右边" in text:
        matches.add("right_zone")
    return matches.pop() if len(matches) == 1 else None


def _opposite(region: str, scene: Scene) -> str:
    if scene.id == "board" and re.fullmatch(r"r[123]c[123]", region):
        return f"r{4-int(region[1])}c{4-int(region[3])}"
    return {"left_zone": "right_zone", "right_zone": "left_zone"}.get(region, region)


def _object_names(text: str, scene: Scene) -> list[str]:
    explicit = [obj for obj in scene.locations if re.search(r"(?<![A-Za-z0-9_])" + re.escape(obj) + r"(?![A-Za-z0-9_])", text)]
    if explicit:
        return explicit
    colors = []
    if "蓝" in text:
        colors.append("blue")
    if "黄" in text:
        colors.append("yellow")
    if len(colors) != 1:
        return []
    return sorted(obj for obj, attrs in scene.attributes.items() if attrs.get("color") == colors[0])


def normalize_transcript(text: str) -> str:
    """Join ASR token spaces between Chinese characters, without word repair.

    Raw ASR output is retained separately by the interaction recorder. Spaces
    in registered ASCII object/region IDs are not removed or guessed.
    """
    return re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text).strip()


def ground_text(text: str, scene: Scene) -> PublicInput:
    text = normalize_transcript(text)
    if not text:
        return _unknown(text, scene, "empty_utterance")
    if re.search(r"不是|改成|改为|撤销|取消|停止", text):
        return _unknown(text, scene, "revision_requires_new_complete_instruction")
    if re.search(r"左边的|右边的|旁边的|最近的|最远的", text):
        return _unknown(text, scene, "source_spatial_relation_not_supported_by_this_rule_grammar")
    robot_frame = any(word in text for word in ("机器人视角", "机器人方向", "你的视角", "按你"))
    human_frame = any(word in text for word in ("用户视角", "人类视角", "我的视角", "按我"))
    if robot_frame and human_frame:
        return _unknown(text, scene, "conflicting_reference_frames")
    # Region IDs/names are registered world labels; relative words need a frame.
    explicit_world = bool(re.search(r"r[123]c[123]|left_zone|right_zone|左区|右区|左侧区域|右侧区域", text))
    frames = ["robot"] if robot_frame else ["human"] if human_frame else ["world"] if explicit_world else ["robot", "human"]

    clauses = [part.strip() for part in re.split(r"[，,；;。]", text) if part.strip()]
    alternatives: list[list[tuple[Effect, ...]]] = []
    preserve: set[str] = set()
    relative_subjects: set[str] = set()
    for clause in clauses:
        objects = _object_names(clause, scene)
        if re.search(r"(?:不要|别)(?:移)?动|不动|保持原位", clause):
            if not objects or _region(clause, scene) is not None:
                return _unknown(text, scene, "ambiguous_preserve_clause")
            preserve.update(objects)
            continue
        if re.search(r"不要|不能|禁止|不许|不准|别|不放", clause):
            return _unknown(text, scene, "negative_destination_constraint_not_supported_by_demo_grammar")
        if not re.search(r"放|摆|移", clause):
            return _unknown(text, scene, "unsupported_clause")
        target = _region(clause, scene)
        if not objects or target is None:
            return _unknown(text, scene, "missing_object_or_unique_destination")
        absolute_target = bool(re.search(r"r[123]c[123]|left_zone|right_zone|左区|右区|左侧区域|右侧区域", clause))
        if not absolute_target:
            relative_subjects.update(objects)
        all_objects = bool(re.search(r"都|全部|所有", clause))
        choices = [tuple(Effect(obj, target) for obj in objects)] if all_objects else [(Effect(obj, target),) for obj in objects]
        alternatives.append(choices)
    if not alternatives:
        return _unknown(text, scene, "no_registered_manipulation_goal")
    if relative_subjects and not robot_frame and not human_frame:
        frames = ["robot", "human"]
    if any(len(choices) > 8 for choices in alternatives):
        return _unknown(text, scene, "candidate_space_exceeds_demo_limit")
    intents: list[Intent] = []
    seen = set()
    for choices in itertools.product(*alternatives):
        effects = tuple(effect for group in choices for effect in group)
        if len({effect.subject for effect in effects}) != len(effects) or preserve.intersection(e.subject for e in effects):
            return _unknown(text, scene, "conflicting_object_goals")
        for frame in frames:
            transformed = tuple(Effect(effect.subject, _opposite(effect.value, scene)
                                       if frame == "human" and effect.subject in relative_subjects else effect.value)
                                for effect in effects)
            key = (tuple((e.subject, e.value) for e in transformed), tuple(sorted(preserve)))
            if key in seen:
                continue
            seen.add(key)
            description = "，".join(f"{e.subject} → {e.value}" for e in transformed)
            if preserve:
                description += "；保持原位：" + ",".join(sorted(preserve))
            intents.append(Intent(f"option_{len(intents)+1}", transformed, tuple(sorted(preserve)), frame, description=description))
    if len(intents) > 8:
        return _unknown(text, scene, "candidate_space_exceeds_demo_limit")
    candidates = [Candidate(intent, 1.0 / len(intents)) for intent in intents]
    questions: list[Question] = []
    channels: dict[str, ResponseChannel] = {}
    seconds: dict[str, float] = {}
    if len(intents) > 1:
        answers = {intent.id: f"选项{index}" for index, intent in enumerate(intents, 1)}
        labels = list(answers.values())
        prompt = "请明确选择一个目标（输入选项编号）：\n" + "\n".join(
            f"{index}. {intent.description}" for index, intent in enumerate(intents, 1))
        question = Question("select_goal", prompt, "typed_goal_selection", answers, 0.05)
        questions.append(question)
        channels[question.id] = ResponseChannel({label: {label: 1.0} for label in labels}, "typed_exact_label_protocol_not_an_acoustic_channel")
        seconds[question.id] = 2.5
    return PublicInput(scene.copy(), candidates, questions, channels, text,
                       "uniform_rule_semantic_ambiguity_not_ASR_confidence", seconds)
