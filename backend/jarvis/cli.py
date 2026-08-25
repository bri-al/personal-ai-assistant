from __future__ import annotations

import argparse
import asyncio
import json
import sys

from jarvis.api.app import JarvisRuntime, get_runtime
from jarvis.core.diagnostics import render_diagnostics, run_diagnostics
from jarvis.core.orchestrator import TurnResult


def _print_trace(result: TurnResult) -> None:
    if not result.tool_trace:
        return
    print("  tool activity:")
    for entry in result.tool_trace:
        mark = "VERIFIED" if entry.get("verified") else entry["status"]
        print(f"   - {entry['tool']} -> {mark} (attempts: {entry['attempts']})")
    if result.task_id:
        print(f"  task: {result.task_id} | status: {result.status}")


async def _chat_turn(runtime: JarvisRuntime, text: str, conversation_id: str | None) -> TurnResult:
    result = await runtime.orchestrator.handle(text, conversation_id)
    guard = 0
    while result.status == "WAITING_FOR_APPROVAL" and result.approval_id and guard < 10:
        guard += 1
        record = runtime.repos.approvals.get(result.approval_id)
        print(f"\n  APPROVAL REQUIRED (risk={record['risk']}): run '{record['tool']}'")
        print(f"  arguments: {json.dumps(record['arguments'], default=str)[:500]}")
        try:
            answer = input("  Approve? [y/N] > ").strip().lower()
        except EOFError:
            print("\n  (non-interactive session: leaving approval PENDING)")
            break
        result = await runtime.orchestrator.decide_and_resume(result.approval_id, answer == "y")
    conversation_id = result.conversation_id or conversation_id
    print(f"{runtime.settings.assistant_name} [{result.status}]: {result.reply}\n")
    _print_trace(result)
    result.conversation_id = conversation_id
    return result


async def _voice_loop(runtime: JarvisRuntime) -> None:
    from jarvis.voice.recorder import MicRecorder
    from jarvis.voice.stt import GeminiSTT
    from jarvis.voice.tts import Speaker

    recorder = MicRecorder()
    stt = GeminiSTT(runtime.settings)
    speaker = Speaker(enabled=True)
    conversation_id: str | None = None

    print(f"{runtime.settings.assistant_name} voice mode. Press ENTER and speak (silence stops recording).")
    print("Type 'exit' to leave voice mode.\n")
    while True:
        try:
            command = input("[ENTER=talk] > ").strip().lower()
        except EOFError:
            print("\nLeaving voice mode.")
            return
        if command == "exit":
            print("Leaving voice mode.\n")
            return
        if command not in {"", "talk"}:
            print("(press ENTER empty to talk, or 'exit')\n")
            continue
        try:
            wav_path = await asyncio.to_thread(recorder.record)
        except Exception as exc:
            print(f"  {exc}\n")
            speaker.speak("I could not access the microphone.")
            continue
        try:
            transcript = await asyncio.to_thread(stt.transcribe, wav_path)
        except Exception as exc:
            print(f"  transcription failed: {exc}\n")
            speaker.speak("Sorry, I could not transcribe that.")
            continue
        if not transcript:
            print("  (no speech detected - try again)\n")
            continue
        print(f"  you > {transcript}")
        result = await _chat_turn(runtime, transcript, conversation_id)
        conversation_id = result.conversation_id or conversation_id
        await asyncio.to_thread(speaker.speak, result.reply)


async def _repl(runtime: JarvisRuntime) -> None:
    print(f"{runtime.settings.assistant_name} online. Type your request; /help for commands.\n")
    conversation_id: str | None = None
    while True:
        try:
            text = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return
        if not text:
            continue
        if text == "/exit":
            print("Goodbye.")
            return
        if text == "/new":
            conversation_id = None
            print("(new conversation)\n")
            continue
        if text == "/diagnostics":
            results = await run_diagnostics(runtime.registry)
            print("\n" + render_diagnostics(results) + "\n")
            continue
        if text == "/tasks":
            tasks = runtime.repos.tasks.list_tasks(15)
            for t in tasks:
                print(f"  {t['id']} [{t['status']}] {t['goal'][:70]}")
            if not tasks:
                print("  (no tasks)")
            continue
        if text == "/memory":
            for m in runtime.repos.memories.recent(10):
                print(f"  #{m['id']} ({m['kind']}) {m['content'][:80]}")
            continue
        if text.startswith("/forget "):
            raw = text.split(None, 1)[1]
            if raw.isdigit():
                ok = runtime.repos.memories.forget(int(raw))
                print(f"  {'deleted' if ok else 'not found'}\n")
            else:
                print("  usage: /forget <id>\n")
            continue
        if text == "/help":
            print("  /new /diagnostics /tasks /memory /forget <id> /exit\n")
            continue
        if text.startswith("/remember "):
            content = text.split(None, 1)[1]
            try:
                mid = runtime.memory.remember(content)
                await runtime.memory.embed_and_attach(mid, content)
                print(f"  remembered as #{mid}\n")
            except Exception as exc:
                print(f"  refused: {exc}\n")
            continue
        result = await _chat_turn(runtime, text, conversation_id)
        conversation_id = result.conversation_id or conversation_id


async def cmd_chat(one_shot: str | None) -> int:
    runtime = get_runtime()
    if one_shot:
        await _chat_turn(runtime, one_shot, None)
        return 0
    await _repl(runtime)
    return 0


async def cmd_voice() -> int:
    runtime = get_runtime()
    await _voice_loop(runtime)
    return 0


async def cmd_diagnostics() -> int:
    runtime = get_runtime()
    results = await run_diagnostics(runtime.registry)
    print(render_diagnostics(results))
    return 0


def cmd_serve(host: str, port: int) -> int:
    import uvicorn

    from jarvis.api.app import create_app

    get_runtime()
    uvicorn.run(create_app(), host=host, port=port, log_level="info")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="jarvis", description="JARVIS personal AI assistant")
    sub = parser.add_subparsers(dest="command")
    chat_parser = sub.add_parser("chat", help="interactive chat (default)")
    chat_parser.add_argument("--say", dest="say", default=None, help="one-shot message")
    sub.add_parser("voice", help="voice mode: push-to-talk with mic + Gemini STT + TTS")
    sub.add_parser("diagnostics", help="run system diagnostics")
    serve_parser = sub.add_parser("serve", help="start FastAPI server")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8310)
    args = parser.parse_args()

    command = args.command or "chat"
    try:
        if command == "chat":
            return asyncio.run(cmd_chat(args.say))
        if command == "voice":
            return asyncio.run(cmd_voice())
        if command == "diagnostics":
            return asyncio.run(cmd_diagnostics())
        if command == "serve":
            return cmd_serve(args.host, args.port)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    print(f"Unknown command: {command}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
