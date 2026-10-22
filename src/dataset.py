"""Dataset of fixed-length (5 s) audio chunks with event and scene labels.

Expected CSV layout:
    - columns 0..24 : multi-hot event labels, in the order of labels.EVENT_COLUMNS
    - 'chunk_path'  : path of the audio file, relative to --data_path
    - 'scene_label_num': integer scene label (see labels.SCENE_CLASSES)
"""
import librosa
import torch
from torch.utils.data import Dataset

from .labels import N_EVENTS


class WavDataset(Dataset):
    def __init__(self, df, data_path, sample_rate):
        self.data_path = data_path
        self.sample_rate = sample_rate

        self.filenames = df['chunk_path'].reset_index(drop=True)
        self.scene_labels = df['scene_label_num'].reset_index(drop=True)
        self.event_labels = df.iloc[:, :N_EVENTS].reset_index(drop=True)

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        chunk_name = self.filenames[idx]
        waveform, _ = librosa.load(f"{self.data_path}/{chunk_name}", sr=self.sample_rate, mono=True)

        return {
            'chunk_name': chunk_name,
            'waveform': torch.tensor(waveform),                                   # [samples]
            'scene_label': torch.tensor(self.scene_labels[idx]),                  # []   (class index)
            'event_label': torch.tensor(self.event_labels.iloc[idx, :].values),   # [25] (multi-hot)
        }
