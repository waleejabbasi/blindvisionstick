"""
voice.py — Threaded TTS voice system with content-aware deduplication.

Key features:
- Single-speaker lock (no overlapping audio)
- Urgent messages cleanly interrupt lower priority
- Content-aware dedup: "chair 1.2m" and "chair 1.3m" treated as same
- Max 2 items in queue to prevent pile-up
"""

import re
import time
import threading

from config import CFG


class VoiceSystem:
    LEVEL_RANK = {"info": 0, "warning": 1, "urgent": 2}

    def __init__(self):
        self.queue      = []
        self.queue_lock = threading.Lock()
        self.last_said  = {}      # meaning_key → timestamp
        self.last_any   = 0.0
        self.speaking   = threading.Event()
        self.speaking.set()
        self.running    = True
        self.muted      = False
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _meaning_key(self, text):
        """
        Extract semantic meaning, ignoring exact numbers.
        "Chair straight ahead. 1.2 meters." → "chair straight ahead meters"
        """
        cleaned = re.sub(r'[\d.]+', '', text.lower())
        cleaned = re.sub(r'[^\w\s]', '', cleaned)
        skip = {'the', 'a', 'an', 'is', 'are', 'to', 'and', 'or', 'your'}
        meaningful = [w for w in cleaned.split() if w not in skip]
        return ' '.join(meaningful)

    def _loop(self):
        while self.running:
            item = None
            with self.queue_lock:
                if self.queue and self.speaking.is_set():
                    self.queue.sort(key=lambda x: -x[0])
                    item = self.queue.pop(0)
            if item:
                self.speaking.clear()
                _, text, level = item
                if not self.muted:
                    self._speak(text, level)
                else:
                    print(f"  🔇 [{level.upper():7}] {text}")
                self.speaking.set()
            time.sleep(0.05)

    def _speak(self, text, level):
        spoken = False

        # Try Windows SAPI first
        try:
            import win32com.client
            spk = win32com.client.Dispatch("SAPI.SpVoice")
            rate_map = {
                "info":    CFG["tts_speed_info"],
                "warning": CFG["tts_speed_warning"],
                "urgent":  CFG["tts_speed_urgent"],
            }
            spk.Rate   = rate_map.get(level, 0)
            spk.Volume = 100
            spk.Speak(text)
            spoken = True
        except Exception:
            pass

        # Fallback to pyttsx3
        if not spoken:
            try:
                import pyttsx3
                e = pyttsx3.init()
                rate_map = {"info": 125, "warning": 145, "urgent": 170}
                e.setProperty('rate',   rate_map.get(level, 135))
                e.setProperty('volume', 1.0)
                e.say(text)
                e.runAndWait()
                del e
            except Exception as ex:
                print(f"  TTS error: {ex}")

        print(f"  🔊 [{level.upper():7}] {text}")

    def say(self, text, level="info", force=False):
        now  = time.time()
        rank = self.LEVEL_RANK.get(level, 0)
        key  = self._meaning_key(text)

        if not force:
            if now - self.last_said.get(key, 0) < CFG["same_meaning_cooldown"]:
                return False

            if level == "urgent":
                if now - self.last_any < CFG["urgent_override_cooldown"]:
                    return False
            else:
                if now - self.last_any < CFG["any_msg_cooldown"]:
                    return False

        self.last_said[key] = now
        self.last_any       = now

        with self.queue_lock:
            self.queue = [(r, t, l) for r, t, l in self.queue
                          if self._meaning_key(t) != key]

            if level == "urgent":
                self.queue = [(r, t, l) for r, t, l in self.queue
                              if r >= self.LEVEL_RANK["urgent"]]
            elif level == "warning":
                self.queue = [(r, t, l) for r, t, l in self.queue
                              if r >= self.LEVEL_RANK["warning"]]

            if len(self.queue) >= 2:
                self.queue = self.queue[:1]

            self.queue.append((rank, text, level))
        return True

    def stop(self):
        self.running = False