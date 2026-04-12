import torch
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import os

class DesedDataset(Dataset):
    def __init__(self,feature_dir,tsv_path,n_frames = 626,n_classes = 10):
        self.feature_dir = feature_dir
        self.df = pd.read_csv(tsv_path,sep='\t')
        self.n_frames = n_frames

        self.classes = [
            'Alarm_bell_ringing', 'Blender', 'Cat', 'Dog', 'Dishes',
            'Electric_shaver_toothbrush', 'Frying', 'Running_water', 
            'Speech', 'Vacuum_cleaner'
        ]
        self.classes_to_idx = {cls: i for i, cls in enumerate(self.classes)}

        self.filenames = self.df['filename'].unique()

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]

        feat_name = fname.replace('.wav', '.npy')
        feat_path = os.path.join(self.feature_dir,feat_name)

        feat = np.load(feat_path,mmap_mode='r')

        target = np.zeros((self.n_frames,len(self.classes)))

        file_events = self.df[self.df['filename'] == fname]

        for _, row in file_events.iterrows():
            if row['event_label'] in self.classes_to_idx:
                c_idx = self.classes_to_idx[row['event_label']]
                start_frame = int(row['onset'] * 16000 / 256)
                end_frame = int(row['offset'] * 16000 / 256)

                target[max(0,start_frame):min(self.n_frames, end_frame),c_idx] = 1
        return torch.from_numpy(feat).float(), torch.from_numpy(target).float()

def get_dataloader(feature_dir, tsv_path,batch_size=32,shuffle=True, num_workers=4):
    dataset = DesedDataset(feature_dir,tsv_path)
    loader = DataLoader(
        dataset,
        batch_size = batch_size,
        shuffle = shuffle,
        num_workers = num_workers,
        pin_memory = True #for GPU: True
    )
    return loader