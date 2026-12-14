"""Command feature regression tests: isolated from face/voice biometric models."""
from io import BytesIO
import numpy as np
import pytest
import soundfile as sf
from biometric.command_features import command_features, BASELINE_FEATURES, TEMPORAL_FEATURES
from biometric.features import voice_features


def _wav(tone=310, *, silence=.3, length=.7, amplitude=.2):
    sr = 16000
    signal = amplitude * np.sin(2*np.pi*tone*np.arange(int(sr*length))/sr)
    signal *= np.hanning(len(signal))
    samples = np.concatenate([np.zeros(int(sr*silence)), signal, np.zeros(int(sr*silence))])
    stream = BytesIO()
    sf.write(stream, samples, sr, format='WAV', subtype='PCM_16')
    return stream.getvalue()


def test_temporal_command_descriptor_deterministic_and_finite():
    wav = _wav()
    x = command_features(wav)
    assert x.shape == (56,)
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x, command_features(wav))


def test_legacy_summary_remains_byte_compatible():
    wav = _wav()
    np.testing.assert_array_equal(command_features(wav, feature_kind=BASELINE_FEATURES), voice_features(wav))


def test_temporal_descriptor_follows_approximate_silence_trim_and_gain():
    a = command_features(_wav(silence=.2))
    b = command_features(_wav(silence=.5))
    # Silence padding should have limited influence compared with spectral changes.
    assert np.linalg.norm(a-b) < 30.0


def test_invalid_feature_scheme_rejected():
    with pytest.raises(ValueError, match='Unknown command'):
        command_features(_wav(), feature_kind='unknown')
