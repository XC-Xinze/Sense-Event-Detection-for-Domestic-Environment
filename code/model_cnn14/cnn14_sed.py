import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """ConvBlock matching PANNs naming for pretrained weight loading."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels,
                               kernel_size=(3, 3), padding=(1, 1), bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels,
                               kernel_size=(3, 3), padding=(1, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x, pool_size=(2, 2)):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.avg_pool2d(x, kernel_size=pool_size)
        return x


class CNN14_SED(nn.Module):
    """
    CNN14 (PANNs) backbone + BiGRU for Sound Event Detection.
    Uses pretrained AudioSet weights for the CNN blocks.

    Input:  [B, 2, 128, 626]
    Output: [B, 626, 10]
    """

    def __init__(self, n_in_channels=2, n_classes=10, n_rnn_layers=2,
                 rnn_hidden=128, dropout=0.5):
        super().__init__()

        self.n_in_channels = n_in_channels

        # ---- CNN14 Blocks 1-4 (pretrained) ----
        # Pool only on freq axis (2,1) to preserve temporal resolution
        # freq: 128 -> 64 -> 32 -> 16 -> 8
        self.conv_block1 = ConvBlock(n_in_channels, 64)
        self.conv_block2 = ConvBlock(64, 128)
        self.conv_block3 = ConvBlock(128, 256)
        self.conv_block4 = ConvBlock(256, 512)

        self.dropout = nn.Dropout(dropout)

        # ---- Projection ----
        # CNN output: [B, 512, 8, 626] -> flatten freq -> [B, 626, 4096]
        self.fc_reduce = nn.Linear(512 * 8, 512)

        # ---- RNN ----
        self.rnn = nn.GRU(
            input_size=512,
            hidden_size=rnn_hidden,
            num_layers=n_rnn_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_rnn_layers > 1 else 0,
        )

        # ---- Classifier ----
        self.fc_out = nn.Sequential(
            nn.Linear(rnn_hidden * 2, n_classes),
            nn.Sigmoid(),
        )

    def load_pretrained(self, checkpoint_path):
        """Load pretrained CNN14 weights from PANNs checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location="cpu",
                                weights_only=False)
        pretrained = checkpoint["model"]

        # Adapt conv_block1.conv1: [64, 1, 3, 3] -> [64, 2, 3, 3]
        key = "conv_block1.conv1.weight"
        if key in pretrained:
            w = pretrained[key]  # [64, 1, 3, 3]
            if w.shape[1] != self.n_in_channels:
                # Repeat along input channel dim and scale down
                pretrained[key] = w.repeat(1, self.n_in_channels, 1, 1) / self.n_in_channels

        # Load only matching keys (skip fc, bn0, blocks 5-6, etc.)
        model_dict = self.state_dict()
        loaded_keys = []
        for k, v in pretrained.items():
            if k in model_dict and v.shape == model_dict[k].shape:
                model_dict[k] = v
                loaded_keys.append(k)

        self.load_state_dict(model_dict)
        print(f"Loaded {len(loaded_keys)} pretrained layers from CNN14")
        return loaded_keys

    def forward(self, x):
        # x: [B, 2, 128, 626]
        x = self.dropout(self.conv_block1(x, pool_size=(2, 1)))  # [B, 64,  64, 626]
        x = self.dropout(self.conv_block2(x, pool_size=(2, 1)))  # [B, 128, 32, 626]
        x = self.dropout(self.conv_block3(x, pool_size=(2, 1)))  # [B, 256, 16, 626]
        x = self.dropout(self.conv_block4(x, pool_size=(2, 1)))  # [B, 512,  8, 626]

        B, C, Fr, T = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, T, C * Fr)  # [B, 626, 4096]
        x = F.relu(self.fc_reduce(x))                    # [B, 626, 512]
        x = self.dropout(x)

        x, _ = self.rnn(x)   # [B, 626, 256]
        x = self.fc_out(x)   # [B, 626, 10]
        return x


if __name__ == "__main__":
    model = CNN14_SED()
    dummy = torch.randn(4, 2, 128, 626)
    out = model(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {out.shape}")
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params:     {total_params:,}")
    print(f"Trainable params: {trainable:,}")
