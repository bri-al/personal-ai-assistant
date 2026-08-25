from __future__ import annotations

import logging
import re
import threading

logger = logging.getLogger("jarvis.tts")

_MARKDOWN_PATTERNS = [
    (re.compile(r"```.*?```", re.S), " code block omitted. "),
    (re.compile(r"`([^`]+)`"), r"\1"),
    (re.compile(r"\*\*([^*]+)\*\*"), r"\1"),
    (re.compile(r"\*([^*]+)\*"), r"\1"),
    (re.compile(r"^#{1,6}\s+", re.M), ""),
    (re.compile(r"\[(.*?)\]\(.*?\)"), r"\1"),
]


def speech_text(reply: str) -> str:
    text = reply
    for pattern, replacement in _MARKDOWN_PATTERNS:
        text = pattern.sub(replacement, text)
    return text.strip() or "I have nothing to say."


class Speaker:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._engine = None
        self._lock = threading.Lock()

    def _get_engine(self):
        if self._engine is None:
            import pyttsx3

            self._engine = pyttsx3.init()
        return self._engine

    def speak(self, text: str) -> bool:
        spoken = speech_text(text)
        if not self.enabled:
            return False
        try:
            with self._lock:
                engine = self._get_engine()
                engine.say(spoken)
                engine.runAndWait()
            return True
        except Exception as exc:
            logger.warning("TTS unavailable (%s); falling back to silent mode.", exc)
            self.enabled = False
            return False
