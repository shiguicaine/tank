"""程序化音效：不依赖任何素材文件，numpy 合成后交给 pygame.mixer。"""

from __future__ import annotations

import numpy as np
import pygame

RATE = 44100


def _t(duration: float) -> np.ndarray:
    return np.linspace(0.0, duration, max(1, int(RATE * duration)), endpoint=False)


def _normalize(wave: np.ndarray, peak: float = 0.85) -> np.ndarray:
    m = float(np.max(np.abs(wave))) or 1.0
    return wave / m * peak


def _make_sound(wave: np.ndarray) -> pygame.mixer.Sound:
    wave = np.clip(wave, -1.0, 1.0)
    stereo = np.column_stack([wave, wave]).astype(np.float32)
    data = (stereo * 32767.0).astype(np.int16)
    return pygame.sndarray.make_sound(np.ascontiguousarray(data))


def _shoot() -> np.ndarray:
    t = _t(0.18)
    rng = np.random.default_rng(11)
    sweep = 300.0 * np.exp(-t * 9.0) + 65.0
    tone = np.sin(2 * np.pi * np.cumsum(sweep) / RATE)
    grit = rng.standard_normal(t.size) * np.exp(-t * 42.0) * 0.55
    return _normalize((tone * 0.7 + grit) * np.exp(-t * 13.0))


def _bounce() -> np.ndarray:
    t = _t(0.085)
    rng = np.random.default_rng(23)
    tone = np.sin(2 * np.pi * (1500.0 * np.exp(-t * 5.0)) * t)
    click = rng.standard_normal(t.size) * np.exp(-t * 90.0) * 0.5
    return _normalize((tone * 0.7 + click) * np.exp(-t * 38.0), 0.45)


def _explosion() -> np.ndarray:
    t = _t(0.8)
    rng = np.random.default_rng(37)
    noise = rng.standard_normal(t.size)
    kernel = np.ones(14) / 14.0
    noise = np.convolve(noise, kernel, mode="same")
    boom_sweep = 95.0 * np.exp(-t * 3.2) + 32.0
    boom = np.sin(2 * np.pi * np.cumsum(boom_sweep) / RATE)
    tail = rng.standard_normal(t.size) * np.exp(-t * 6.0) * 0.12
    return _normalize((noise * 1.1 + boom * 0.85 + tail) * np.exp(-t * 5.2), 0.9)


def _beep(freq: float, duration: float = 0.09, attack: float = 0.004) -> np.ndarray:
    t = _t(duration)
    env = np.minimum(1.0, t / attack) * np.exp(-t * 9.0)
    return _normalize(np.sin(2 * np.pi * freq * t) * env, 0.4)


def _go() -> np.ndarray:
    t = _t(0.32)
    freq = 640.0 + 520.0 * np.minimum(1.0, t / 0.18)
    env = np.minimum(1.0, t / 0.01) * np.exp(-t * 4.5)
    return _normalize(np.sin(2 * np.pi * np.cumsum(freq) / RATE) * env, 0.5)


def _win() -> np.ndarray:
    out = []
    for freq, dur in ((523.25, 0.12), (659.25, 0.12), (783.99, 0.24)):
        t = _t(dur)
        out.append(np.sin(2 * np.pi * freq * t) * np.exp(-t * 5.0))
        out.append(np.zeros(int(RATE * 0.02)))
    return _normalize(np.concatenate(out), 0.5)


def _click() -> np.ndarray:
    t = _t(0.045)
    return _normalize(np.sin(2 * np.pi * 720.0 * t) * np.exp(-t * 70.0), 0.35)


class Audio:
    """所有音效失败都静默降级，不影响游戏运行。"""

    def __init__(self, muted: bool = False) -> None:
        self.ok = False
        self.muted = muted
        self.sounds: dict[str, pygame.mixer.Sound] = {}
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=RATE, size=-16, channels=2, buffer=512)
            pygame.mixer.set_num_channels(24)
            self.sounds = {
                "shoot": _make_sound(_shoot()),
                "bounce": _make_sound(_bounce()),
                "explosion": _make_sound(_explosion()),
                "beep": _make_sound(_beep(720.0)),
                "go": _make_sound(_go()),
                "win": _make_sound(_win()),
                "click": _make_sound(_click()),
            }
            self.sounds["shoot"].set_volume(0.35)
            self.sounds["bounce"].set_volume(0.3)
            self.sounds["explosion"].set_volume(0.5)
            self.sounds["beep"].set_volume(0.3)
            self.sounds["go"].set_volume(0.4)
            self.sounds["win"].set_volume(0.4)
            self.sounds["click"].set_volume(0.3)
            self.ok = True
        except Exception:
            self.ok = False

    def play(self, name: str) -> None:
        if not self.ok or self.muted:
            return
        snd = self.sounds.get(name)
        if snd is not None:
            snd.play()

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        return self.muted
