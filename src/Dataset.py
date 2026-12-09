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

def build_dataset(data_dir: Path = DATA_DIR):
    """
    2022 label mapping:
      Absent 0 (normal)
      Present 1 (abnormal)
      Unknown excluded
    """
    csv_path = data_dir / 'training_data.csv'
    if not csv_path.exists():
        raise FileNotFoundError(
            f'training_data.csv not found at {csv_path}'
        )

    df = pd.read_csv(csv_path)

    df = df[df['Murmur'] != 'Unknown'].reset_index(drop=True)
    df['label'] = (df['Murmur'] == 'Present').astype(int)

    print(f'Records — Normal: {(df.label==0).sum()} | Murmur: {(df.label==1).sum()}')

    X_list, y_list, group_list = [], [], []
    failed = 0

    for _, row in df.iterrows():
        patient_id    = row['Patient ID']
        patient_label = row['label']

        # Which sites actually have an audible murmur
        murmur_locations = row.get('Murmur locations', '')
        if pd.isna(murmur_locations):
            murmur_locations = ''
        murmur_sites = set(str(murmur_locations).split('+')) if murmur_locations else set()

        wav_files = list((data_dir / "training_data").glob(f'{patient_id}_*.wav'))
        if not wav_files:
            failed += 1
            continue

        for wav_path in wav_files:
            # Extract site code from filename
            site = wav_path.stem.split('_')[1]

            if patient_label == 0:
                label = 0                                     
            else:
                label = 1 if site in murmur_sites else 0       

            try:
                audio    = load_and_preprocess(wav_path)
                segments = slice_segments(audio)
                for seg in segments:
                    spec = audio_to_mels(seg)
                    X_list.append(spec)
                    y_list.extend([label] * len(segments))
                    group_list.extend([str(patient_id)] * len(segments))
            except Exception as e:
                print(f'  Failed {wav_path.name}: {e}')

    print(f'Loaded {len(df) - failed}/{len(df)} patients')

    X      = np.stack(X_list).astype(np.float32)   # shape: (num_segments, 64, 94)
    y      = np.array(y_list,     dtype=np.int64)
    groups = np.array(group_list, dtype=object)

    print(f'Total segments: {len(X)} | Normal: {(y==0).sum()} | Abnormal: {(y==1).sum()}')
    return X, y, groups
    


def split_dataset(X, y, groups, val_size=0.2, seed=42):
    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(gss.split(X, y, groups))
    return X[train_idx], y[train_idx], groups[train_idx], X[val_idx], y[val_idx], groups[val_idx]


class PCGDataset(Dataset):
    def __init__(self, X, y):
        # X shape: (N, 64, 94)
        self.X = torch.FloatTensor(X).unsqueeze(1)   # (N, 1, 64, 94)
        self.y = torch.LongTensor(y)

    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]


class NormalOnlyDataset(Dataset):
    def __init__(self, X, y):
        normal = X[y == 0]
        self.X = torch.FloatTensor(normal).unsqueeze(1)

    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx]