import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

# Input shape: batch, 1, 64, 94
SPEC_H = 64   
SPEC_W = 94   


class CardiacSpectrogramAutoencoder(nn.Module):
    """
    2D CNN autoencoder on log mel spectrograms.
    """
    def __init__(self):
        super().__init__()

        # Encoder: (1,64,94) -- (128,4,6)
        self.encoder = nn.Sequential(
            nn.Conv2d(1,  16,  kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2), nn.BatchNorm2d(16),
            nn.Conv2d(16, 32,  kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2), nn.BatchNorm2d(32),
            nn.Conv2d(32, 64,  kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2), nn.BatchNorm2d(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2), nn.BatchNorm2d(128),
        )

        # Bottle neck
        self.enc_flat = nn.Linear(128 * 4 * 6, 128)
        self.dec_flat = nn.Linear(128, 128 * 4 * 6)

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64,  kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(0.2), nn.BatchNorm2d(64),
            nn.ConvTranspose2d(64,  32,  kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(0.2), nn.BatchNorm2d(32),
            nn.ConvTranspose2d(32,  16,  kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(0.2), nn.BatchNorm2d(16),
            nn.ConvTranspose2d(16,  1,   kernel_size=3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, x):
        z = self.encoder(x)
        z = z.view(z.size(0), -1)
        z = torch.relu(self.enc_flat(z))
        z = torch.relu(self.dec_flat(z))
        z = z.view(z.size(0), 128, 4, 6)
        out = self.decoder(z)
        # Trim 
        out = out[:, :, :SPEC_H, :SPEC_W]
        return out

    def reconstruction_error(self, x):
        with torch.no_grad():
            recon = self.forward(x)
            return torch.mean((x - recon) ** 2)

    def anomaly_score(self, x):
        return self.reconstruction_error(x).cpu().numpy()

    def save(self, path):
        torch.save({'model_state': self.state_dict()}, path)
        print(f'Model saved to {path}')

    @classmethod
    def load(cls, path, device='cpu'):
        ckpt  = torch.load(path, map_location=device)
        model = cls()
        model.load_state_dict(ckpt['model_state'])
        model.eval()
        return model

class CardiacSpectrogramClassifier(nn.Module):
    """
    Supervised 2D CNN classifier on log mel spectrograms.
    """
    def __init__(self, dropout=0.3):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1,  16,  kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2), nn.BatchNorm2d(16),

            nn.Conv2d(16, 32,  kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2), nn.BatchNorm2d(32),

            nn.Conv2d(32, 64,  kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2), nn.BatchNorm2d(64),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2), nn.BatchNorm2d(128),
        )


        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(64, 1)   # single logit
        )

    def forward(self, x):
        z = self.features(x)
        z = self.pool(z)
        logit = self.classifier(z)
        return logit.squeeze(-1)   # (B,)

    def predict_proba(self, x):
        with torch.no_grad():
            logit = self.forward(x)
            return torch.sigmoid(logit)

    def save(self, path):
        torch.save({'model_state': self.state_dict()}, path)
        print(f'Model saved to {path}')

