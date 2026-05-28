import numpy as np
import librosa
from skimage.transform import resize


def preprocess_wav(audio_bytes: bytes,
                   sr: int = 22050,
                   duration: float = 4.0,
                   n_mels: int = 128,
                   n_fft: int = 1024,
                   hop_length: int = 512,
                   fmax: int = 8000,
                   img_size: int = 128) -> np.ndarray:

    import io
    # Load from bytes
    y, _ = librosa.load(io.BytesIO(audio_bytes), sr=sr, mono=True)

    # Trim silence
    y, _ = librosa.effects.trim(y, top_db=25)

    # Normalize amplitude
    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val

    # Fixed length
    target_len = int(sr * duration)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    # Mel spectrogram
    mel    = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels,
        n_fft=n_fft, hop_length=hop_length, fmax=fmax
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Resize the image + normalize
    mel_r  = resize(mel_db, (img_size, img_size), anti_aliasing=True)
    mel_n  = (mel_r - mel_r.mean()) / (mel_r.std() + 1e-8)

    return mel_n.astype(np.float32)
