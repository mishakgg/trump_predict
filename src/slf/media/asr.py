"""Transcribe downloaded audio and find who speaks when (GPU).

faster-whisper (batched, with word times) writes the words; pyannote writes speaker turns and one
voice embedding per speaker. Voice identification runs later on CPU (`slf.media.assemble`), so the
threshold can change without transcribing again.

One `asr/<id>.json.gz` per recording:
    segments: [{start, end, text, avg_logprob, no_speech_prob, compression_ratio,
                words: [[start, end, word, probability], ...]}]
    turns: [[start, end, speaker_label]]
    speaker_embeddings: {label: [float, ...]}  (L2-normalised)
    speaker_seconds: {label: seconds}

Needs a Hugging Face token whose account has accepted the terms of the pyannote models
(`HF_TOKEN`). On Kaggle with two T4s, run two shards, one per GPU:
    CUDA_VISIBLE_DEVICES=0 python -m slf.media.asr --media-dir M --shard 0 --num-shards 2 &
    CUDA_VISIBLE_DEVICES=1 python -m slf.media.asr --media-dir M --shard 1 --num-shards 2
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from slf.media.discover import _read_jsonl
from slf.media.download import audio_path, priority_key

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000


def asr_path(media_dir: Path, mid: str) -> Path:
    return media_dir / "asr" / mid[:2] / f"{mid}.json.gz"


def in_shard(mid: str, shard: int, num_shards: int) -> bool:
    return int(hashlib.sha1(mid.encode()).hexdigest()[:8], 16) % num_shards == shard


def write_json_gz(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    tmp.replace(path)


def read_json_gz(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


class Transcriber:
    def __init__(self, model: str = "large-v3", compute_type: str = "float16", batch_size: int = 16,
                 diarization_model: Optional[str] = None, hf_token: Optional[str] = None):
        import torch
        from faster_whisper import BatchedInferencePipeline, WhisperModel
        from pyannote.audio import Pipeline

        if diarization_model is None:
            # pyannote.audio 4.x loads community-1 (its 3.1 config also fetches files from that gated repo)
            import importlib.metadata as md
            major = int(md.version("pyannote.audio").split(".")[0])
            diarization_model = "pyannote/speaker-diarization-community-1" if major >= 4 else "pyannote/speaker-diarization-3.1"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name, self.diar_name, self.batch_size = model, diarization_model, batch_size
        whisper = WhisperModel(model, device=self.device, compute_type=compute_type if self.device == "cuda" else "int8")
        self.whisper = BatchedInferencePipeline(model=whisper)
        token = hf_token or os.environ.get("HF_TOKEN")
        try:
            self.diar = Pipeline.from_pretrained(diarization_model, token=token)
        except TypeError:  # pyannote.audio 3.x
            self.diar = Pipeline.from_pretrained(diarization_model, use_auth_token=token)
        if self.diar is None:
            raise RuntimeError(f"Could not load {diarization_model}: accept its terms on Hugging Face and set HF_TOKEN")
        self.diar.to(torch.device(self.device))
        self.torch = torch

    def diarize(self, audio: np.ndarray) -> Dict[str, Any]:
        wav = {"waveform": self.torch.from_numpy(audio).float()[None], "sample_rate": SAMPLE_RATE}
        try:
            out = self.diar(wav, return_embeddings=True)
        except TypeError:  # pyannote.audio 4.x always returns embeddings
            out = self.diar(wav)
        if isinstance(out, tuple):
            ann, emb = out
        else:
            ann, emb = out.speaker_diarization, getattr(out, "speaker_embeddings", None)
        labels = list(ann.labels())
        turns = [[round(float(s.start), 3), round(float(s.end), 3), str(lab)]
                 for s, _, lab in ann.itertracks(yield_label=True)]
        secs: Dict[str, float] = {}
        for s, e, lab in turns:
            secs[lab] = secs.get(lab, 0.0) + (e - s)
        embs: Dict[str, List[float]] = {}
        if emb is not None:
            emb = np.asarray(emb, dtype=np.float32)
            for i, lab in enumerate(labels):
                v = emb[i]
                if np.all(np.isfinite(v)) and np.linalg.norm(v) > 0:
                    embs[str(lab)] = (v / np.linalg.norm(v)).round(5).tolist()
        return {"turns": turns, "speaker_seconds": {k: round(v, 2) for k, v in secs.items()}, "speaker_embeddings": embs}

    def transcribe(self, audio: np.ndarray) -> Dict[str, Any]:
        segs, info = self.whisper.transcribe(audio, language="en", batch_size=self.batch_size,
                                             word_timestamps=True, vad_filter=True)
        out = []
        for s in segs:
            out.append({
                "start": round(float(s.start), 3), "end": round(float(s.end), 3), "text": s.text,
                "avg_logprob": round(float(s.avg_logprob), 4), "no_speech_prob": round(float(s.no_speech_prob), 4),
                "compression_ratio": round(float(s.compression_ratio), 3),
                "words": [[round(float(w.start), 3), round(float(w.end), 3), w.word, round(float(w.probability), 3)]
                          for w in (s.words or [])],
            })
        return {"segments": out, "language": getattr(info, "language", "en"), "duration_s": float(getattr(info, "duration", 0.0))}

    def __call__(self, path: Path) -> Dict[str, Any]:
        from faster_whisper import decode_audio

        audio = decode_audio(str(path), sampling_rate=SAMPLE_RATE)
        t0 = time.perf_counter()
        res = self.transcribe(audio)
        t1 = time.perf_counter()
        res.update(self.diarize(audio))
        t2 = time.perf_counter()
        res.update(model=self.model_name, diarization_model=self.diar_name,
                   seconds_asr=round(t1 - t0, 1), seconds_diarization=round(t2 - t1, 1))
        return res


def run(media_dir: Path, shard: int = 0, num_shards: int = 1, model: str = "large-v3", batch_size: int = 16,
        limit: Optional[int] = None, only: Optional[List[str]] = None,
        deadline_minutes: Optional[float] = None) -> Dict[str, Any]:
    """Transcribe this shard's recordings. With `deadline_minutes`, no new file starts after that much
    wall time minus 1.5x the longest file so far, so a time-limited session (Kaggle: 12 h) ends cleanly."""
    t_start = time.perf_counter()
    rows = [r for r in _read_jsonl(media_dir / "downloads.jsonl") if r.get("status") == "ok"]
    cands = {r["media_id"]: r for r in _read_jsonl(media_dir / "candidates.jsonl")}
    mids = sorted({r["media_id"] for r in rows})
    if cands:  # only recordings that still pass the catalog rules (see discover --refilter)
        n0 = len(mids)
        mids = [m for m in mids if (cands.get(m) or {}).get("approved")]
        if len(mids) < n0:
            logger.info("Skipping %d downloaded recordings that are no longer approved", n0 - len(mids))
        mids.sort(key=lambda m: priority_key(cands[m]))
    if only:
        mids = [m for m in mids if m in set(only)]
    todo = [m for m in mids if in_shard(m, shard, num_shards) and not asr_path(media_dir, m).exists()
            and audio_path(media_dir, m).exists()]
    if limit:
        todo = todo[:limit]
    logger.info("Shard %d/%d: %d recordings to transcribe", shard, num_shards, len(todo))
    if not todo:
        return {"done": 0}
    tr = Transcriber(model=model, batch_size=batch_size)
    done, audio_s, wall, longest = 0, 0.0, 0.0, 0.0
    stopped_early = False
    for mid in todo:
        if deadline_minutes is not None:
            left = deadline_minutes * 60 - (time.perf_counter() - t_start)
            if left < 1.5 * longest + 60:
                stopped_early = True
                logger.info("Deadline: stopping with %.0f min left; %d files left for the next run", left / 60,
                            len(todo) - done)
                break
        try:
            t0 = time.perf_counter()
            res = tr(audio_path(media_dir, mid))
            res["media_id"] = mid
            write_json_gz(asr_path(media_dir, mid), res)
            dt_ = time.perf_counter() - t0
            done, audio_s, wall = done + 1, audio_s + res["duration_s"], wall + dt_
            longest = max(longest, dt_)
            logger.info("%s: %.0f min audio in %.0f s (%.0fx realtime)", mid, res["duration_s"] / 60, dt_,
                        res["duration_s"] / max(dt_, 1e-6))
        except Exception as e:  # one bad file must not stop a long GPU run
            logger.warning("Failed %s: %s", mid, e)
    return {"done": done, "left": len(todo) - done, "stopped_early": stopped_early,
            "audio_hours": round(audio_s / 3600, 2), "realtime_factor": round(audio_s / max(wall, 1e-6), 1)}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--media-dir", type=Path, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--model", default="large-v3")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=None, help="Transcribe at most this many (timing runs)")
    p.add_argument("--only", nargs="+", default=None)
    p.add_argument("--deadline-minutes", type=float, default=None, help="Start no new file after this (Kaggle: ~690)")
    a = p.parse_args()
    print(json.dumps(run(a.media_dir, a.shard, a.num_shards, a.model, a.batch_size, a.limit, a.only,
                         a.deadline_minutes), indent=2))


if __name__ == "__main__":
    main()
