import torch
import torch.nn as nn


class CRNN(nn.Module):
    """
    CRNN for Sound Event Detection.
    Input:  [B, 2, 128, 626]  (dual-channel spectrogram)
    Output: [B, 626, 10]      (frame-level multi-label prediction)
    """

    def __init__(self, n_in_channels=2, n_classes=10, n_rnn_layers=2,
                 rnn_hidden=128, dropout=0.5):
        super().__init__()

        # ---- CNN ----
        # freq axis: 128 -> 64 -> 32 -> 16 -> 8
        self.cnn = nn.Sequential(
            # Block 1
            nn.Conv2d(n_in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Dropout2d(dropout),

            # Block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Dropout2d(dropout),

            # Block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Dropout2d(dropout),

            # Block 4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Dropout2d(dropout),
        )
        # CNN output: [B, 128, 8, 626]

        # ---- RNN ----
        # flatten freq: 128 * 8 = 1024
        self.rnn = nn.GRU(
            input_size=128 * 8,
            hidden_size=rnn_hidden,
            num_layers=n_rnn_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_rnn_layers > 1 else 0,
        )

        # ---- Classifier ----
        self.fc = nn.Sequential(
            nn.Linear(rnn_hidden * 2, n_classes),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: [B, 2, 128, 626]
        x = self.cnn(x)             # [B, 128, 8, 626]
        B, C, F, T = x.shape
        x = x.permute(0, 3, 1, 2)   # [B, T, C, F]
        x = x.reshape(B, T, C * F)  # [B, T, 1024]
        x, _ = self.rnn(x)          # [B, T, 256]
        x = self.fc(x)              # [B, T, 10]
        return x


if __name__ == "__main__":
    model = CRNN()
    dummy = torch.randn(4, 2, 128, 626)
    out = model(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {out.shape}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params:,}")
