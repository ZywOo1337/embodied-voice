"""Loopback-only demo for explicit text/WAV input and symbolic interaction."""
from __future__ import annotations

import base64
import copy
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import tempfile
import threading
from urllib.parse import urlsplit

from .execution import SymbolicExecutor
from .grounding import ground_text, normalize_transcript
from .policy import choose, posterior
from .reporting import write_json
from .reply import parse_registered_answer
from .scenarios import board_scene, sorting_scene

ROOT = Path(__file__).resolve().parents[2]


class DemoSession:
    def __init__(self, domain="board", *, output_dir=None):
        if domain not in ("board", "sorting"):
            raise ValueError("Unknown scene")
        self.id = secrets.token_hex(16)
        self.executor = SymbolicExecutor(board_scene() if domain == "board" else sorting_scene())
        self.domain, self.version = domain, 1
        self.public = self.candidates = self.pending = None
        self.events = []
        self.output_dir = Path(output_dir) if output_dir else None
        self.lock = threading.RLock()
        self.generation = 0
        self.active = True
        self.speech_preview = None
        self._decode_ticket = None

    def _ensure_active(self):
        if not self.active:
            raise ValueError("会话已重置，请使用新的场景会话")

    def _invalidate_speech(self):
        self.generation += 1
        self.speech_preview = None
        self._decode_ticket = None

    def close(self):
        with self.lock:
            self._invalidate_speech()
            self.active = False

    def begin_decode(self, purpose="command", source="unknown"):
        """Capture a revision before potentially slow ASR, without holding lock."""
        with self.lock:
            self._ensure_active()
            if purpose not in ("command", "answer"):
                raise ValueError("语音用途必须为command或answer")
            if source not in ("human", "synthetic", "unknown"):
                raise ValueError("无效的音频来源声明")
            if purpose == "answer" and self.pending is None:
                raise ValueError("当前没有待回答的问题")
            self._invalidate_speech()
            ticket = {"id": secrets.token_hex(16), "generation": self.generation,
                      "purpose": purpose, "source": source,
                      "command_version": self.version,
                      "scene_version": self.executor.scene.version,
                      "question_id": self.pending.id if self.pending else None}
            self._decode_ticket = ticket
            return copy.deepcopy(ticket)

    def finish_decode(self, ticket, transcript):
        """Publish a preview only if the captured public state still matches."""
        with self.lock:
            self._ensure_active()
            if (self._decode_ticket != ticket or ticket["generation"] != self.generation
                    or ticket["command_version"] != self.version
                    or ticket["scene_version"] != self.executor.scene.version
                    or ticket["question_id"] != (self.pending.id if self.pending else None)):
                raise ValueError("识别期间任务已改变，请重新录音或上传")
            if not isinstance(transcript.text, str) or not transcript.text.strip() or len(transcript.text) > 2000:
                raise ValueError("识别未返回有效的完整文本")
            speech = copy.deepcopy(transcript.to_dict())
            speech["audio"]["path"] = "temporary_uploaded_wav_removed_after_decode"
            proposed = (parse_registered_answer(transcript.text, self.pending.answers.values())
                        if ticket["purpose"] == "answer" else None)
            self.speech_preview = {
                "id": secrets.token_hex(16), "text": transcript.text, "speech": speech,
                "source": ticket["source"], "source_authenticity_verified": False,
                "purpose": ticket["purpose"], "proposed_label": proposed,
                "question_id": ticket["question_id"], "command_version": self.version,
                "scene_version": self.executor.scene.version, "generation": self.generation,
                "confirmation_required": True, "acoustic_channel_calibrated": False,
                "reply_protocol": "human_confirmation_then_exact_registered_label" if ticket["purpose"] == "answer" else None,
                "parse_status": ("matched_registered_label" if proposed else "unmatched_or_ambiguous") if ticket["purpose"] == "answer" else "command_text_preview",
            }
            self._decode_ticket = None
            return self.snapshot()

    def fail_decode(self, ticket):
        with self.lock:
            if self._decode_ticket == ticket:
                self._invalidate_speech()

    def discard_speech(self, preview_id):
        with self.lock:
            self._ensure_active()
            if self.speech_preview is None or self.speech_preview["id"] != preview_id:
                raise ValueError("语音预览已失效")
            self._invalidate_speech()
            return self.snapshot()

    def confirm_speech(self, preview_id):
        with self.lock:
            self._ensure_active()
            preview = self.speech_preview
            if (preview is None or preview["id"] != preview_id
                    or preview["generation"] != self.generation
                    or preview["command_version"] != self.version
                    or preview["scene_version"] != self.executor.scene.version
                    or preview["question_id"] != (self.pending.id if self.pending else None)):
                raise ValueError("语音预览或任务已改变，请重新识别")
            if preview["purpose"] == "answer" and not preview["proposed_label"]:
                raise ValueError("回答无法唯一对应选项，请重新说或手动选择")
            # One-shot confirmation, including when an ensuing contract rejects.
            self.speech_preview = None
            confirmation = {"kind": "human_confirmed_asr_label" if preview["purpose"] == "answer" else "human_confirmed_asr_text",
                            "preview_id": preview_id, "acoustic_channel_calibrated": False,
                            "source_authenticity_verified": False}
            if preview["purpose"] == "command":
                return self.command(preview["text"], preview["speech"], preview["source"], confirmation=confirmation)
            return self.answer(preview["proposed_label"], speech=preview["speech"],
                               source=preview["source"], confirmation=confirmation)

    def _step(self):
        decision = choose(self.candidates, self.executor.scene, self.public.questions,
                          self.public.channels, command_version=self.version)
        event = {"decision": asdict(decision),
                 "candidate_weights": {c.intent.id: c.weight for c in self.candidates}}
        self.pending = decision.question if decision.kind == "ask" else None
        if decision.kind == "execute":
            result = self.executor.execute(decision.plan, f"web:{self.id}:{self.version}")
            event["execution"] = asdict(result)
        self.events[-1]["steps"].append(event)
        return self.snapshot()

    def command(self, text, speech=None, source="unknown", *, confirmation=None):
        with self.lock:
            self._ensure_active()
            if not isinstance(text, str) or not text.strip() or len(text) > 2000:
                raise ValueError("请输入不超过2000字的完整指令")
            self._invalidate_speech()
            if self.events:
                self.version += 1
                self.executor.revise(self.version)
            self.public = ground_text(text, self.executor.scene)
            self.candidates = self.public.candidates
            self.events.append({"raw_text": text, "normalized_text": normalize_transcript(text),
                                "input_source_declared": source, "speech": speech,
                                "input_confirmation": confirmation,
                                "scene_before": asdict(self.executor.scene), "steps": []})
            return self._step()

    def answer(self, label, *, speech=None, source="typed", confirmation=None):
        with self.lock:
            self._ensure_active()
            if self.pending is None:
                raise ValueError("当前没有待回答的问题")
            updated = posterior(self.candidates, self.pending, label, self.public.channels[self.pending.id])
            self._invalidate_speech()
            self.candidates = updated
            if speech is None:
                self.events[-1]["steps"][-1]["typed_reply"] = label
            else:
                self.events[-1]["steps"][-1]["speech_reply"] = {
                    "label": label, "speech": speech, "source": source,
                    "confirmation": confirmation, "acoustic_channel_calibrated": False,
                    "posterior_evidence": "human_confirmed_exact_registered_label"}
            return self._step()

    def snapshot(self):
        result = {"session_id": self.id, "domain": self.domain,
                  "scene": asdict(self.executor.scene), "command_version": self.version,
                  "robot_connected": False, "mode": "symbolic_local_demo",
                  "events": copy.deepcopy(self.events), "question": asdict(self.pending) if self.pending else None,
                  "speech_preview": copy.deepcopy(self.speech_preview), "generation": self.generation}
        if self.output_dir:
            write_json(self.output_dir / f"{self.id}.json", result)
        return result


def make_server(port=8765, *, output_dir=None):
    token, sessions = secrets.token_urlsafe(32), {}
    html = (ROOT / "web/index.html").read_text(encoding="utf-8").replace("__LOCAL_TOKEN__", token)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Do not print audio/transcripts into terminal logs.

        def _send(self, status, payload, content_type="application/json; charset=utf-8"):
            body = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline' blob:; style-src 'self' 'unsafe-inline'; connect-src 'self'; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _local(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            if not self._local():
                return self._send(403, {"error": "只接受本机地址"})
            path = urlsplit(self.path).path
            if path == "/":
                return self._send(200, html, "text/html; charset=utf-8")
            # Explicit assets only. User paths never select a filesystem path.
            assets = {"/recorder.js": ROOT / "web/recorder.js", "/worklet.js": ROOT / "web/worklet.js",
                      "/app.js": ROOT / "web/app.js"}
            if path in assets and assets[path].is_file():
                return self._send(200, assets[path].read_text(encoding="utf-8"), "text/javascript; charset=utf-8")
            self._send(404, {"error": "不存在"})

        def do_POST(self):
            if not self._local() or not secrets.compare_digest(self.headers.get("X-Local-Token", ""), token):
                return self._send(403, {"error": "本地会话校验失败"})
            if self.path != "/api":
                return self._send(404, {"error": "不存在"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 12 * 1024 * 1024:
                    raise ValueError("请求大小超限，WAV请小于8MB")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("请求应为JSON对象")
                action = data.get("action")
                if action == "reset":
                    previous = sessions.pop(data.get("session_id"), None)
                    if previous is not None:
                        previous.close()
                    if len(sessions) >= 64:
                        raise ValueError("会话已满，请重启服务")
                    session = DemoSession(data.get("domain", "board"), output_dir=output_dir)
                    sessions[session.id] = session
                    return self._send(200, session.snapshot())
                session = sessions.get(data.get("session_id"))
                if session is None:
                    raise ValueError("请先选择场景并初始化")
                if action == "answer":
                    return self._send(200, session.answer(data.get("answer", "")))
                if action == "command":
                    return self._send(200, session.command(data.get("text"), source="typed"))
                if action == "confirm_speech":
                    return self._send(200, session.confirm_speech(data.get("preview_id")))
                if action == "discard_speech":
                    return self._send(200, session.discard_speech(data.get("preview_id")))
                if action in ("wav", "decode_wav"):
                    from .vosk_speech import VoskLocalRecognizer
                    source = data.get("source", "unknown")
                    if source not in ("human", "synthetic", "unknown"):
                        raise ValueError("无效的音频来源声明")
                    raw = base64.b64decode(data.get("audio", ""), validate=True)
                    if len(raw) > 8 * 1024 * 1024:
                        raise ValueError("WAV请小于8MB")
                    ticket = session.begin_decode(data.get("purpose", "command") if action == "decode_wav" else "command", source)
                    try:
                        with tempfile.TemporaryDirectory(prefix="embodied-wav-") as tmp:
                            wav = Path(tmp) / "input.wav"
                            wav.write_bytes(raw)
                            transcript = VoskLocalRecognizer().transcribe(wav)
                        if action == "decode_wav":
                            return self._send(200, session.finish_decode(ticket, transcript))
                        # Retain the original direct-command endpoint for old
                        # scripts, but do not let a late decode replace a newer
                        # task or claim that a human confirmed its text.
                        with session.lock:
                            session.finish_decode(ticket, transcript)
                            speech = transcript.to_dict()
                            speech["audio"]["path"] = "temporary_uploaded_wav_removed_after_decode"
                            result = session.command(transcript.text, speech=speech, source=source,
                                                     confirmation={"kind": "legacy_direct_asr_command", "human_confirmation": False})
                        return self._send(200, result)
                    except (ValueError, TypeError, KeyError, OSError, RuntimeError):
                        if ticket is not None:
                            session.fail_decode(ticket)
                        raise
                raise ValueError("未知操作")
            except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
                self._send(400, {"error": str(exc)})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(port=8765):
    server = make_server(port, output_dir=ROOT / "outputs/web_sessions")
    print(f"本地演示：http://127.0.0.1:{server.server_port}/\nCtrl+C停止。仅符号执行；WAV上传需16kHz单声道PCM16bit。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
