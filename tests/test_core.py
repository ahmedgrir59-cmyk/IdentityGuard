"""Small tests that use NO personal biometric records."""
import unittest
from io import BytesIO
import numpy as np
import soundfile as sf
import cv2
from skimage import data

from biometric.features import face_features, fingerprint_features, voice_features
from biometric.trainer import FusionEncoder, identity_trials, metric_dict, choose_threshold


class CoreTests(unittest.TestCase):
    def test_voice_features_and_silence_rejection(self):
        sr = 16000
        t = np.arange(sr * 2) / sr
        audio = 0.2 * np.sin(2 * np.pi * 220 * t) * (1 + 0.1 * np.sin(2 * np.pi * 4 * t))
        wav = BytesIO()
        sf.write(wav, audio, sr, format='WAV')
        features = voice_features(wav.getvalue())
        self.assertEqual(features.shape, (30,))
        self.assertTrue(np.all(np.isfinite(features)))
        silent = BytesIO()
        sf.write(silent, np.zeros(sr), sr, format='WAV')
        with self.assertRaises(ValueError):
            voice_features(silent.getvalue())

    def test_face_and_fingerprint_descriptor_lengths(self):
        img = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
        _, png = cv2.imencode('.png', img)
        self.assertEqual(face_features(png.tobytes()).shape, (1774,))
        self.assertEqual(fingerprint_features(png.tobytes()).shape, (1774,))

    def test_claim_trials_and_confusion(self):
        probs = np.array([[0.8, 0.2], [0.15, 0.85]])
        actual = np.array(['a', 'b'])
        truths, scores = identity_trials(probs, actual, ['a', 'b'])
        self.assertEqual(truths.tolist(), [1, 0, 0, 1])
        m = metric_dict(truths, scores >= 0.5)
        self.assertEqual(m['confusion_matrix'], [[2, 0], [0, 2]])
        threshold, _ = choose_threshold(probs, actual, ['a', 'b'])
        self.assertGreater(threshold, 0.2)
        self.assertLessEqual(threshold, 0.8)

    def test_fusion_dimensions(self):
        faces = np.random.default_rng(1).normal(size=(12, 1774))
        voices = np.random.default_rng(2).normal(size=(12, 30))
        encoder = FusionEncoder().fit(faces, voices)
        out = encoder.transform(faces[:2], voices[:2])
        self.assertEqual(out.shape, (2, 41))  # PCA max 11 dims + 30 voice features
        self.assertTrue(np.all(np.isfinite(out)))


if __name__ == '__main__':
    unittest.main()
