import asyncio
from pathlib import Path

import httpx
import numpy as np
import pytest

from jarvis.voice.recorder import MicRecorder, friendly_mic_error, rms_of, save_wav
from jarvis.voice.stt import GeminiSTT
from jarvis.voice.tts import Speaker, speech_text


def test_rms_detects_loud_vs_silent():
    loud = np.full(800, 0.5, dtype=np.float32)
    silent = np.zeros(800, dtype=np.float32)
    assert rms_of(loud) > 0.4
    assert rms_of(silent) == 0.0


def test_friendly_mic_error_mentions_privacy_settings():
    class FakeErr(Exception):
        pass

    msg = friendly_mic_error(FakeErr("Error opening InputStream: Unanticipated host error [PaErrorCode -9999]"))
    assert "Privacy" in msg and "Microphone" in msg
    generic = friendly_mic_error(FakeErr("device unplugged"))
    assert "Privacy" not in generic


def test_recorder_candidate_configs_prefer_native_rate():
    recorder = MicRecorder()
    configs = recorder._candidate_configs()
    assert configs, "must always produce at least one fallback config"
    rates = [c[0] for c in configs]
    device = __import__("sounddevice").query_devices(
        __import__("sounddevice").default.device[0]
    ) if __import__("sounddevice").default.device[0] is not None and __import__("sounddevice").default.device[0] >= 0 else None
    if device is not None:
        native = int(device["default_samplerate"])
        assert rates[0] == native


def test_save_wav_roundtrip(tmp_path):
    samples = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    path = save_wav(tmp_path / "t.wav", samples, sample_rate=16000)
    import wave

    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        frames = wf.readframes(wf.getnframes())
    restored = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32767.0
    assert len(restored) == 1600
    assert abs(restored[0] - (-0.5)) < 0.01


def test_stt_success_parses_transcript(env):
    def handler(request: httpx.Request) -> httpx.Response:
        assert b"inline_data" in request.content
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": " hello jarvis "}]} }]},
        )

    wav = Path(env.settings.workspace_root) / "fake.wav"
    wav.write_bytes(b"RIFF")
    stt = GeminiSTT(env.settings, transport=httpx.MockTransport(handler))
    text = asyncio.run(asyncio.to_thread(stt.transcribe, wav))
    assert text == "hello jarvis"


def test_stt_maps_auth_errors(env):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error": {"message": "bad key"}})

    wav = Path(env.settings.workspace_root) / "fake.wav"
    wav.write_bytes(b"RIFF")
    stt = GeminiSTT(env.settings, transport=httpx.MockTransport(handler))
    from jarvis.core.errors import LLMError

    with pytest.raises(LLMError) as excinfo:
        asyncio.run(asyncio.to_thread(stt.transcribe, wav))
    assert excinfo.value.kind == "auth"


def test_speech_text_strips_markdown():
    raw = "**Bold** and `code` and ```\nblock\n``` and [link](http://x)"
    spoken = speech_text(raw)
    assert "*" not in spoken and "`" not in spoken and "](http" not in spoken
    assert "Bold" in spoken and "code" in spoken


def test_speaker_disables_itself_when_engine_missing(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pyttsx3":
            raise ImportError("no audio subsystem")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    speaker = Speaker(enabled=True)
    result = speaker.speak("hello")
    assert result is False
    assert speaker.enabled is False
