import numpy as np
import librosa

class FeatureExtractorPCEN:
    """PCEN feature extractor -- replaces log compression with adaptive normalization."""
    def __init__(self, sr=16000, n_fft=1024, hop_length=256, n_mels=128, fmin=20, fmax=8000):
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax

    def extract_pcen(self, audio_path, duration=10.0):
        """Extract single-channel PCEN-Mel features [1, n_mels, n_frames]."""
        y, _ = librosa.load(audio_path, sr=self.sr, duration=duration)

        # Pad to target length
        target_len = int(self.sr * duration)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))

        # Mel spectrogram (no log -- PCEN needs raw energy)
        S = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length,
            n_mels=self.n_mels, fmin=self.fmin, fmax=self.fmax
        )

        # PCEN normalization
        # gain=0.98: AGC smoothing coefficient (higher = smoother)
        # bias=2: offset
        # power=0.5: compression exponent (similar to sqrt compression)
        # time_constant=0.4: AGC time constant (seconds)
        # eps=1e-6: prevents division by zero
        pcen_feat = librosa.pcen(
            S * (2 ** 31),  # librosa.pcen expects integer-level input
            sr=self.sr,
            hop_length=self.hop_length,
            gain=0.98,
            bias=2,
            power=0.5,
            time_constant=0.4,
            eps=1e-6
        )

        # [1, n_mels, n_frames]
        return pcen_feat[np.newaxis, :, :].astype(np.float32)
