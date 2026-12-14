"""Feature extraction: face HOG+LBP; audio MFCC+ZCR+RMS; fingerprint HOG+LBP."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import cv2
import librosa
import numpy as np
from skimage.feature import hog, local_binary_pattern

IMAGE_SHAPE = (96, 96)
AUDIO_SR = 16000
MAX_BYTES = 12 * 1024 * 1024


def _read_image(source: bytes | str | Path) -> np.ndarray:
    if isinstance(source, (str, Path)):
        raw = Path(source).read_bytes()
    else:
        raw = bytes(source)
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("Image is empty or exceeds 12 MB.")
    array = np.frombuffer(raw, np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode the image. Upload a JPG or PNG.")
    return image


def _texture_descriptors(gray: np.ndarray) -> np.ndarray:
    gray = cv2.resize(gray, IMAGE_SHAPE, interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray.astype(np.uint8))
    descriptor_hog = hog(
        gray,
        orientations=9,
        pixels_per_cell=(12, 12),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10))
    hist = hist.astype(np.float32) / max(1, hist.sum())
    return np.concatenate([descriptor_hog, hist]).astype(np.float32)


def face_features(source: bytes | str | Path) -> np.ndarray:
    """Detect exactly one face using OpenCV Haar Cascade, then HOG+LBP."""
    image = _read_image(source)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if cascade.empty():
        raise ValueError("OpenCV face detector unavailable.")
    detections = cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
    )
    if len(detections) == 0:
        raise ValueError("No clear face detected. Face the camera in good light.")
    if len(detections) != 1:
        raise ValueError("Exactly one face must appear in the picture.")
    x, y, w, h = (int(z) for z in detections[0])
    pad = int(min(w, h) * 0.15)
    h_img, w_img = gray.shape
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
    return _texture_descriptors(gray[y0:y1, x0:x1])


def fingerprint_features(source: bytes | str | Path) -> np.ndarray:
    """Image-based fingerprint texture features; requires a real fingerprint image."""
    image = _read_image(source)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return _texture_descriptors(gray)


def fingerprint_signature(source: bytes | str | Path) -> dict[str, np.ndarray]:
    """Extract HOG/LBP and deterministic image-quality descriptors for matching."""
    image = _read_image(source)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if gray.shape[0] < 32 or gray.shape[1] < 32:
        raise ValueError("Fingerprint image is too small; use an image at least 32×32 pixels.")
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    descriptor = _texture_descriptors(enhanced)

    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    edges = cv2.Canny(enhanced, 80, 160)
    histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    probability = histogram / max(float(histogram.sum()), 1.0)
    nonzero = probability > 0
    entropy = -float(np.sum(probability[nonzero] * np.log2(probability[nonzero]))) / 8.0
    quality = np.asarray([
        float(gray.std()) / 128.0,
        float(np.log1p(np.var(laplacian))) / 10.0,
        float(np.count_nonzero(edges)) / float(edges.size),
        float(np.count_nonzero(gray < 128)) / float(gray.size),
        entropy,
    ], dtype=np.float32)
    if not np.all(np.isfinite(descriptor)) or not np.all(np.isfinite(quality)):
        raise ValueError("Fingerprint image produced invalid feature values.")
    return {"descriptor": descriptor, "quality": quality}


def voice_features(source: bytes | str | Path) -> np.ndarray:
    """13 MFCCs x (mean,std), ZCR mean/std and RMS mean/std = 30 values."""
    if isinstance(source, (str, Path)):
        raw = Path(source).read_bytes()
    else:
        raw = bytes(source)
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("Audio is empty or exceeds 12 MB.")
    try:
        waveform, sr = librosa.load(BytesIO(raw), sr=AUDIO_SR, mono=True, duration=12.0)
    except Exception as exc:
        raise ValueError("Could not read audio. Use WAV audio or the microphone widget.") from exc
    if len(waveform) < int(sr * 0.5):
        raise ValueError("Record at least half a second of speech.")
    if not np.all(np.isfinite(waveform)):
        raise ValueError("Audio contains invalid samples.")
    if float(np.sqrt(np.mean(np.square(waveform)))) < 0.001:
        raise ValueError("Audio is too quiet. Record clear speech.")
    waveform, _ = librosa.effects.trim(waveform, top_db=30)
    if len(waveform) < int(sr * 0.35):
        raise ValueError("Too little speech after silence removal.")
    mfcc = librosa.feature.mfcc(
        y=waveform, sr=sr, n_mfcc=13, n_fft=1024, hop_length=256
    )
    zcr = librosa.feature.zero_crossing_rate(waveform, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=waveform, frame_length=1024, hop_length=256)
    result = np.concatenate(
        [mfcc.mean(axis=1), mfcc.std(axis=1),
         [zcr.mean(), zcr.std(), rms.mean(), rms.std()]]
    ).astype(np.float32)
    if result.shape != (30,) or not np.all(np.isfinite(result)):
        raise ValueError("Audio features could not be computed.")
    return result
