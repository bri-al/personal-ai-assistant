from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

from jarvis.core.errors import JarvisError

CHANNEL_CHUNK_SECONDS = 0.05
SILENCE_RMS_THRESHOLD = 0.008
SILENCE_CHUNKS_TO_STOP = 24
MAX_DURATION_S = 20.0
MIN_DURATION_S = 0.5
FALLBACK_RATES = (16000, 44100, 48000)


class MicError(JarvisError):
    kind = "io"


def friendly_mic_error(exc: Exception) -> str:
    text = str(exc)
    if "-9999" in text or "Unanticipated host error" in text or "MME error 1" in text:
        return (
            "Windows blocked microphone access. Fix: Settings > Privacy & security "
            "> Microphone > turn ON 'Microphone access' and 'Let desktop apps access "
            "your microphone', then relaunch Cerlyne."
        )
    return f"Microphone error: {text}"


def default_input_device() -> sd.DeviceList | None:
    try:
        input_id = sd.default.device[0]
        if input_id is None or int(input_id) < 0:
            return None
        return sd.query_devices(int(input_id))
    except Exception:
        return None


def rms_of(chunk: np.ndarray) -> float:
    if chunk.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(chunk.astype(np.float64)))))


def save_wav(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        clipped = np.clip(samples, -1.0, 1.0)
        wf.writeframes((clipped * 32767.0).astype("<i2").tobytes())
    return path


class MicRecorder:
    def __init__(
        self,
        silence_threshold: float = SILENCE_RMS_THRESHOLD,
        silence_chunks: int = SILENCE_CHUNKS_TO_STOP,
        max_duration_s: float = MAX_DURATION_S,
    ):
        self.silence_threshold = silence_threshold
        self.silence_chunks = silence_chunks
        self.max_duration_s = max_duration_s

    def _candidate_configs(self) -> list[tuple[int, int]]:
        configs: list[tuple[int, int]] = []
        device = default_input_device()
        if device is not None:
            native_rate = int(device.get("default_samplerate", 44100))
            max_ch = max(1, int(device.get("max_input_channels", 1)))
            configs.append((native_rate, min(1, max_ch)))
            configs.append((native_rate, max_ch))
        for rate in FALLBACK_RATES:
            configs.append((rate, 1))
        seen = set()
        unique: list[tuple[int, int]] = []
        for cfg in configs:
            if cfg not in seen and cfg[1] >= 1:
                seen.add(cfg)
                unique.append(cfg)
        return unique

    def _collect(self, rate: int, channels: int) -> tuple[np.ndarray, int]:
        blocksize = max(80, int(rate * CHANNEL_CHUNK_SECONDS))
        chunks_per_s = rate / blocksize
        max_chunks = int(self.max_duration_s * chunks_per_s)
        min_chunks = int(MIN_DURATION_S * chunks_per_s)
        collected: list[np.ndarray] = []
        silent_run = 0
        saw_sound = False

        with sd.InputStream(
            samplerate=rate,
            channels=channels,
            dtype="float32",
            blocksize=blocksize,
        ) as stream:
            for _ in range(max_chunks):
                data, overflowed = stream.read(blocksize)
                if overflowed:
                    continue
                mono = data[:, 0]
                collected.append(mono.copy())
                level = rms_of(mono)
                if level > self.silence_threshold:
                    saw_sound = True
                    silent_run = 0
                else:
                    silent_run += 1
                if (
                    saw_sound
                    and silent_run >= self.silence_chunks
                    and len(collected) >= min_chunks
                ):
                    break

        audio = (
            np.concatenate(collected)
            if collected
            else np.zeros(int(MIN_DURATION_S * rate), dtype=np.float32)
        )
        return audio.astype(np.float32), rate

    def record(self) -> Path:
        last_error: Exception | None = None
        for rate, channels in self._candidate_configs():
            try:
                audio, used_rate = self._collect(rate, channels)
            except Exception as exc:
                last_error = exc
                continue
            out_path = Path(__file__).resolve().parents[3] / "data" / "last_utterance.wav"
            return save_wav(out_path, audio, used_rate)
        raise MicError(friendly_mic_error(last_error or RuntimeError("no input device")))
