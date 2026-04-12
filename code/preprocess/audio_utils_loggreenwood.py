import numpy as np
import librosa
import torch

class FeatureExtractor:
    def __init__(self, sr=16000, n_fft=1024, hop_length=256, n_mels=128, fmin=20, fmax=8000):
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        
        # Pre-compute and cache Greenwood filterbank
        self.greenwood_fb = self._get_greenwood_filters()

    def _greenwood_f_to_x(self, f):
        """Greenwood Frequency to Cochlear Position (standard human constants)"""
        return (1/2.1) * np.log10(f/165 + 0.88)

    def _greenwood_x_to_f(self, x):
        """Greenwood Cochlear Position to Frequency"""
        return 165 * (10**(2.1 * x) - 0.88)

    def _get_greenwood_filters(self):
        """Build custom Greenwood filterbank matrix."""
        x_min = self._greenwood_f_to_x(self.fmin)
        x_max = self._greenwood_f_to_x(self.fmax)
        x_points = np.linspace(x_min, x_max, self.n_mels + 2)
        freq_points = self._greenwood_x_to_f(x_points)
        
        bin_points = np.floor((self.n_fft + 1) * freq_points / self.sr).astype(int)
        
        filters = np.zeros((self.n_mels, int(self.n_fft // 2 + 1)))
        for i in range(self.n_mels):
            # Left slope of triangular window
            filters[i, bin_points[i]:bin_points[i+1]] = \
                np.linspace(0, 1, bin_points[i+1] - bin_points[i])
            # Right slope of triangular window
            filters[i, bin_points[i+1]:bin_points[i+2]] = \
                np.linspace(1, 0, bin_points[i+2] - bin_points[i+1])
        return filters

    def extract_dual_channel(self, audio_path, duration=10.0):
        """Extract [Log-Mel, Log-Greenwood] dual-channel features."""
        y, _ = librosa.load(audio_path, sr=self.sr, duration=duration)
        
        # Pad to target length
        target_len = int(self.sr * duration)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        
        # Compute STFT power spectrum
        stft = np.abs(librosa.stft(y, n_fft=self.n_fft, hop_length=self.hop_length))**2
        
        # 1. Extract Log-Mel
        mel_fb = librosa.filters.mel(sr=self.sr, n_fft=self.n_fft, n_mels=self.n_mels, 
                                     fmin=self.fmin, fmax=self.fmax)
        log_mel = librosa.power_to_db(np.dot(mel_fb, stft), ref=np.max)
        
        # 2. Extract Log-Greenwood
        log_green = librosa.power_to_db(np.dot(self.greenwood_fb, stft), ref=np.max)
        
        # Stack as dual-channel (2, n_mels, n_frames)
        dual_feat = np.stack([log_mel, log_green], axis=0)
        return dual_feat.astype(np.float32)