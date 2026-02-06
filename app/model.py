import torch
import torch.nn as nn
from torchvision.models.video import r3d_18, R3D_18_Weights


class HorseAIDiseaseDetector(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        num_symptoms: int = 16,
        lstm_hidden_size: int = 512,
        lstm_num_layers: int = 2,
        attention_heads: int = 8,
        dropout_rate: float = 0.5,
    ):
        super().__init__()

        # 1. Feature extraction: 3D CNN (R3D-18)
        self.backbone = r3d_18(weights=R3D_18_Weights.DEFAULT)
        for param in list(self.backbone.parameters())[:-30]:
            param.requires_grad = False
        self.backbone.fc = nn.Identity()
        feature_dim = 512

        # 2. Temporal modeling: Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=lstm_hidden_size // 2,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=dropout_rate if lstm_num_layers > 1 else 0,
            bidirectional=True,
        )

        # 3. Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=lstm_hidden_size,
            num_heads=attention_heads,
            dropout=0.2,
            batch_first=True,
        )
        self.layer_norm = nn.LayerNorm(lstm_hidden_size)

        # 4. Shared feature layer
        self.shared_features = nn.Sequential(
            nn.Linear(lstm_hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.BatchNorm1d(512),
        )

        # 5. Task-specific heads
        self.classification_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.BatchNorm1d(256),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.7),
            nn.Linear(128, num_classes),
        )

        self.severity_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.7),
            nn.BatchNorm1d(256),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        self.symptom_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.7),
            nn.BatchNorm1d(256),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_symptoms),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)
        features = features.unsqueeze(1)

        lstm_out, _ = self.lstm(features)

        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        attn_out = self.layer_norm(lstm_out + attn_out)

        shared = self.shared_features(attn_out.squeeze(1))

        return {
            "disease": self.classification_head(shared),
            "severity": self.severity_head(shared),
            "symptoms": self.symptom_head(shared),
        }
