import json
from math import ceil

import numpy as np
import torch
from torch.nn import functional as F

from .model import AttrDict, ZipEnhancer, mag_pha_istft, mag_pha_stft


class ZipEnhancer16k:
    window = 32_000
    stride = 24_000

    def __init__(self, weights, settings, device="cpu"):
        self.device = torch.device(device)
        self.model = ZipEnhancer(AttrDict(json.loads(settings.read_text(encoding="utf-8"))))
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["generator"], strict=True)
        self.model.eval().to(self.device)

    def restore_clip(self, waveform):
        length = len(waveform)
        if not np.any(waveform):
            return np.zeros_like(waveform)
        wave = torch.from_numpy(np.array(waveform, dtype=np.float32, copy=True))[None]
        # The model uses unit RMS. Restore the source scale before waveform mixing.
        scale = wave.square().mean().clamp_min(1e-12).rsqrt()
        padded_length = max(self.window, ceil(length / 100) * 100)
        normalized = F.pad(wave * scale, (0, padded_length - length))
        amp, phase, _ = mag_pha_stft(normalized, 400, 100, 400, 0.3)
        amp, phase, *_ = self.model(amp.to(self.device), phase.to(self.device))
        wave = mag_pha_istft(amp.cpu(), phase.cpu(), 400, 100, 400, 0.3)
        return (wave[0, :length] / scale).numpy()

    @torch.inference_mode()
    def __call__(self, waveform):
        if len(waveform) <= 3 * self.window:
            return self.restore_clip(waveform)

        # Keep the center of overlapping windows, with full coverage at both ends.
        restored = np.empty_like(waveform)
        trim = (self.window - self.stride) // 2
        for start in range(0, len(waveform), self.stride):
            end = min(start + self.window, len(waveform))
            clip = self.restore_clip(waveform[start:end])
            left = trim if start else 0
            right = len(clip) if end == len(waveform) else self.window - trim
            restored[start + left:start + right] = clip[left:right]
            if end == len(waveform):
                break
        return restored
