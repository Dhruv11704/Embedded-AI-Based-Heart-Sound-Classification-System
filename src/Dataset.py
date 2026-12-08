# src/dataset.py 

import numpy as np
import pandas as pd
import soundfile as sf
import scipy.signal as signal
from pathlib import Path
from torch.utils.data import Dataset
import torch
from sklearn.model_selection import GroupShuffleSplit
import librosa

TARGET_SR   = 4000     # 2022 are at 4000Hz
SEGMENT_S   = 3.0
HOP_S       = 1.0
HOP_LENGTH = 128
N_MELS = 64
N_FFT = 512
SEGMENT_LEN = int(SEGMENT_S * TARGET_SR)   # 12000 samples
DATA_DIR    = Path(r'')


def load_and_preprocess(wav_path: Path, target_sr: int = TARGET_SR) -> np.ndarray:
    audio, sr = sf.read(str(wav_path), dtype='float32', always_2d=False)

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)

    nyq  = target_sr / 2.0
    b, a = signal.butter(4, [25 / nyq, 400 / nyq], btype='band')
    audio = signal.filtfilt(b, a, audio)

    peak = np.max(np.abs(audio))
    if peak > 1e-8:
        audio = audio / peak

    return audio.astype(np.float32)

def audio_to_mels(audio, sr=TARGET_SR):
    """
    Convert audio segment to log mel spectrogram
    """
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=N_MELS,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )
    # Log scale - better dynamic range
    log_mel = librosa.power_to_db(mel, ref=np.max)

    # Normalize to [-1, 1]
    log_mel = log_mel / 80.0   # dB range -80 to 0
    return log_mel.astype(np.float32)   # shape: (64, 94)


def slice_segments(audio, seg_len=SEGMENT_LEN, hop=int(HOP_S * TARGET_SR)):
    segments = []
    for start in range(0, len(audio) - seg_len + 1, hop):
        segments.append(audio[start:start + seg_len])
    return np.array(segments, dtype=np.float32)

