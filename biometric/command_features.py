"""Classical short-word descriptors, isolated from biometric speaker features.

No pretrained models. Keep the original 30-value MFCC summary available as a
baseline; the temporal descriptor retains rough ordering within a spoken word.
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import librosa
import numpy as np

from .features import AUDIO_SR, MAX_BYTES, voice_features

BASELINE_FEATURES = "voice_summary_v1"
TEMPORAL_FEATURES = "isolated_temporal_mfcc_v1"
SUPPORTED_FEATURES = (BASELINE_FEATURES, TEMPORAL_FEATURES)


def command_features(source: bytes | str | Path, *, feature_kind: str = TEMPORAL_FEATURES) -> np.ndarray:
    if feature_kind == BASELINE_FEATURES:
        return voice_features(source)
    if feature_kind != TEMPORAL_FEATURES:
        raise ValueError(f"Unknown command feature descriptor: {feature_kind}")
    raw = Path(source).read_bytes() if isinstance(source, (Path, str)) else bytes(source)
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("Audio is empty or too large.")
    try:
        audio, sr = librosa.load(BytesIO(raw), sr=AUDIO_SR, mono=True, duration=4.0)
    except Exception as exc:
        raise ValueError("Could not read command WAV audio.") from exc
    if len(audio) < int(sr * .30) or not np.isfinite(audio).all():
        raise ValueError("Record a clear isolated word.")
    # Trim surrounding silence. Short-word classifiers should focus on speech,
    # not varying browser recording delays. Retain small margins for consonants.
    trimmed, (start, stop) = librosa.effects.trim(audio, top_db=25, frame_length=512, hop_length=128)
    margin = int(.045 * sr)
    audio = audio[max(0, start-margin):min(len(audio), stop+margin)]
    if len(audio) < int(.18 * sr):
        raise ValueError("Too little speech in the command recording.")
    rms_signal = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    if rms_signal < .001:
        raise ValueError("Command recording is too quiet.")
    # Amplitude normalization removes microphone gain as a shortcut, while
    # remaining robust to near-silent or extremely loud recordings.
    audio = (audio / rms_signal * .12).astype(np.float32)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13, n_fft=512, hop_length=128)
    # Temporal 3-part pooling keeps beginning/middle/end consonant structure.
    chunks = np.array_split(mfcc, 3, axis=1)
    segments = np.concatenate([c.mean(axis=1) for c in chunks])
    zcr = librosa.feature.zero_crossing_rate(audio, frame_length=512, hop_length=128)
    rms = librosa.feature.rms(y=audio, frame_length=512, hop_length=128)
    result = np.concatenate([segments, mfcc.std(axis=1),
                             [zcr.mean(), zcr.std(), rms.mean(), rms.std()]]).astype(np.float32)
    if result.shape != (56,) or not np.isfinite(result).all():
        raise ValueError("Command features are invalid.")
    return result
