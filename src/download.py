import wfdb
import pandas as pd
from pathlib import Path

DATA_DIR = Path('data/physionet')
DATA_DIR.mkdir(parents=True, exist_ok=True)
try:
    wfdb.dl_database(
        'challenge-2022/training_data',
        dl_dir=str(DATA_DIR)
    )
    wav_count = len(list(DATA_DIR.glob('*.wav')))
    print(f'Done {wav_count} wav files', flush=True)
except Exception as e:
    print(f'Error: {e}', flush=True)
    print('Try to download:', flush=True)
    print('https://physionet.org/content/challenge-2022/1.0.0/', flush=True)