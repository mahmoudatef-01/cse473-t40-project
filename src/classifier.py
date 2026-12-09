import torch
import torch.nn as nn
from src.vae import ConvVAE


class DownstreamClassifier(nn.Module):
    """
    10-way classifier built on top of the ConvVAE encoder (deterministic latent mean mu).
    Supports three regimes:
      - 'frozen': Pretrained ConvVAE encoder weights and BatchNorm stats stay completely frozen.
      - 'finetune': Pretrained ConvVAE encoder weights are fine-tuned end-to-end with the head.
      - 'scratch': Identical encoder + head architecture initialized randomly.
    """

    def __init__(self, latent_dim: int = 128, num_classes: int = 10, freeze_encoder: bool = False):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.freeze_encoder = freeze_encoder

        backbone = ConvVAE(latent_dim=latent_dim)
        self.encoder_conv = backbone.encoder_conv
        self.fc_mu = backbone.fc_mu

        self.head = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

        if self.freeze_encoder:
            self.set_encoder_frozen(True)

    def load_pretrained_encoder(self, ckpt_path: str, device: torch.device):
        """Loads encoder_conv and fc_mu weights from a saved ConvVAE checkpoint."""
        ckpt = torch.load(ckpt_path, map_location=device)
        state = ckpt["model_state_dict"]
        enc_state = {k.replace("encoder_conv.", "", 1): v for k, v in state.items() if k.startswith("encoder_conv.")}
        mu_state = {k.replace("fc_mu.", "", 1): v for k, v in state.items() if k.startswith("fc_mu.")}
        self.encoder_conv.load_state_dict(enc_state)
        self.fc_mu.load_state_dict(mu_state)

    def set_encoder_frozen(self, frozen: bool = True):
        self.freeze_encoder = frozen
        for param in self.encoder_conv.parameters():
            param.requires_grad = not frozen
        for param in self.fc_mu.parameters():
            param.requires_grad = not frozen
        if frozen:
            self.encoder_conv.eval()
            self.fc_mu.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep encoder BatchNorm running statistics frozen when encoder is frozen
        if self.freeze_encoder:
            self.encoder_conv.eval()
            self.fc_mu.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            with torch.no_grad():
                h = self.encoder_conv(x).flatten(start_dim=1)
                mu = self.fc_mu(h)
        else:
            h = self.encoder_conv(x).flatten(start_dim=1)
            mu = self.fc_mu(h)
        return self.head(mu)