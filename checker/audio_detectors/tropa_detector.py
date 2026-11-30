# Vendored, unmodified below this header, from https://huggingface.co/wasitaigeneratedcom/ai-voice-detector-small
# (file detector.py at revision 4858b4064b1f8530def904e6340d2780ad847160, git blob 584f016c).
# Licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Reviewed: no exec/eval, no pickle or torch.load (weights via safetensors). It calls ffmpeg only when given a
# file path and downloads only when given a repo name; we pass a numpy array and a local folder.

"""wasitaigenerated AI voice detector – standalone inference (torch + transformers + soundfile).

    from detector import VoiceDetector
    det = VoiceDetector.from_pretrained("wasitaigeneratedcom/ai-voice-detector-small")
    print(det("clip.mp3"))   # {'ai_score': 0.98, 'verdict': 'ai', 'segments': [...]}
"""
from __future__ import annotations

import json
import math
import os
import subprocess

import numpy as np
import torch
import torch.nn as nn

SR = 16000


class AttentiveStatsPool(nn.Module):
    def __init__(self, dim: int, bottleneck: int = 128):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(dim, bottleneck), nn.Tanh(), nn.Linear(bottleneck, 1))

    def forward(self, x):
        w = torch.softmax(self.att(x).float(), dim=1).to(x.dtype)
        mu = (w * x).sum(1)
        sd = ((w * x * x).sum(1) - mu * mu).clamp(min=1e-5).sqrt()
        return torch.cat([mu, sd], -1)


class SLSHead(nn.Module):
    def __init__(self, dim: int, hidden: int = 256):
        super().__init__()
        self.gate = nn.Linear(dim, 1)
        self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU())
        self.pool = AttentiveStatsPool(hidden)
        self.cls = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(0.0), nn.Linear(hidden, 1))

    def forward(self, hs):  # hs: [L, B, T, D]
        w = torch.softmax(self.gate(hs.mean(2)).float(), dim=0).to(hs.dtype)
        x = self.proj((w.unsqueeze(2) * hs).sum(0))
        return self.cls(self.pool(x)).squeeze(-1)


class VoiceDetectorModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        self.ssl = Wav2Vec2Model(Wav2Vec2Config(**cfg["backbone_config"]))
        self.head = SLSHead(cfg["backbone_config"]["hidden_size"], cfg["head_hidden"])

    def forward(self, wav):  # [B, N] float32 @16 kHz → AI-Logit pro Fenster
        wav = (wav - wav.mean(1, keepdim=True)) / (wav.std(1, keepdim=True) + 1e-7)
        hs = torch.stack(self.ssl(wav, output_hidden_states=True).hidden_states)
        return self.head(hs)


def load_audio(path: str) -> np.ndarray:
    """Beliebiges Audio/Video → 16 kHz mono float32 (ffmpeg, Fallback soundfile)."""
    try:
        out = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR),
                              "-f", "f32le", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(out, np.float32).copy()
    except (FileNotFoundError, subprocess.CalledProcessError):
        import soundfile as sf
        import torchaudio.functional as AF

        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = torch.from_numpy(x.mean(1))
        return (AF.resample(x, sr, SR) if sr != SR else x).numpy()


class VoiceDetector:
    def __init__(self, model: VoiceDetectorModel, head: dict, device: str):
        self.model, self.head, self.device = model.eval().to(device), head, device
        self.win = int(head["window_seconds"] * SR)
        self.hop = int(head["hop_seconds"] * SR)

    @classmethod
    def from_pretrained(cls, repo_or_path: str, device: str | None = None) -> "VoiceDetector":
        from safetensors.torch import load_file

        if os.path.isdir(repo_or_path):
            f = lambda n: os.path.join(repo_or_path, n)
        else:
            from huggingface_hub import hf_hub_download

            f = lambda n: hf_hub_download(repo_or_path, n)
        cfg = json.load(open(f("config.json")))
        head = json.load(open(f("serving_head.json")))
        model = VoiceDetectorModel(cfg)
        model.load_state_dict(load_file(f("model.safetensors")))
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return cls(model, head, device)

    def _windows(self, x: np.ndarray) -> tuple[np.ndarray, list[int]]:
        if x.size <= self.win:  # kurze Clips in Originallänge (genauer als Wiederholen, siehe Benchmarks)
            if x.size < SR // 10:
                x = np.tile(x, SR // 10 // max(1, x.size) + 1)[: SR // 10]
            return x[None], [0]
        starts = list(range(0, x.size - self.win + 1, self.hop))
        if starts[-1] != x.size - self.win:
            starts.append(x.size - self.win)
        return np.stack([x[s : s + self.win] for s in starts]), starts

    def _prob(self, logit: float) -> float:
        c = self.head["calibration"]
        return 1 / (1 + math.exp(-(c["a"] * logit + c["b"])))

    @torch.inference_mode()
    def __call__(self, audio, batch_size: int = 16) -> dict:
        x = load_audio(audio) if isinstance(audio, str) else np.asarray(audio, np.float32)
        w, starts = self._windows(x)
        logits = []
        for i in range(0, len(w), batch_size):
            logits.append(self.model(torch.from_numpy(w[i : i + batch_size]).to(self.device)).float().cpu())
        logits = torch.cat(logits).numpy()
        k = max(1, math.ceil(self.head["topk_fraction"] * logits.size))
        score = self._prob(float(np.sort(logits)[-k:].mean()))
        v = self.head["verdict"]
        verdict = "ai" if score >= v["ai"] else "human" if score <= v["human"] else "uncertain"
        segs = [{"start": round(s / SR, 2), "end": round(min(s + self.win, x.size) / SR, 2),
                 "ai_score": round(self._prob(float(l)), 4)} for s, l in zip(starts, logits)]
        return {"ai_score": round(score, 4), "verdict": verdict, "duration": round(x.size / SR, 2), "segments": segs}


if __name__ == "__main__":
    import sys

    det = VoiceDetector.from_pretrained(sys.argv[1])
    for p in sys.argv[2:]:
        r = det(p)
        print(p, {k: r[k] for k in ("ai_score", "verdict", "duration")})
