import torch
import torch.nn as nn
from facenet_pytorch import InceptionResnetV1

from config import NUM_CLASSES, DROPOUT_RATE

#backkbon
class FeatureExtractor(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone = InceptionResnetV1(
            pretrained='vggface2' if pretrained else None,
            classify=False,
        )
        self.out_dim = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

#fusion
class SimpleFusion(nn.Module):
    def __init__(self, feature_dim: int):
        super().__init__()
        self.out_dim = feature_dim * 4

    def forward(self, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(f1 - f2)
        product = f1 * f2
        return torch.cat([f1, f2, diff, product], dim=1)


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))

#classification
class ClassificationHead(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_classes: int = NUM_CLASSES,
        dropout: float = DROPOUT_RATE,
    ):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(dropout),
            ResidualBlock(512, dropout * 0.7),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class KinshipModel(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        num_classes: int = NUM_CLASSES,
        dropout: float = DROPOUT_RATE,
    ):
        super().__init__()
        self.feature_extractor = FeatureExtractor(pretrained=pretrained)
        feat_dim = self.feature_extractor.out_dim
        self.fusion = SimpleFusion(feat_dim)
        fused_dim = self.fusion.out_dim
        self.classifier = ClassificationHead(fused_dim, num_classes, dropout)
    #algorithm
    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        f1 = self.feature_extractor(img1)
        f2 = self.feature_extractor(img2)
        fused = self.fusion(f1, f2)
        return self.classifier(fused)

    #ghofl shabake faz1
    def freeze_backbone(self):
        for p in self.feature_extractor.backbone.parameters():
            p.requires_grad = False

    #bazkardan faz2
    def unfreeze_backbone(self):
        for p in self.feature_extractor.backbone.parameters():
            p.requires_grad = True

    #faz 3  3 block akhar
    def unfreeze_last_n_blocks(self, n: int = 3):
        for p in self.feature_extractor.backbone.parameters():
            p.requires_grad = False

        layers_to_unfreeze = [
            'block8',
            'avgpool_1a',
            'last_linear',
            'last_bn',
        ]

        if n >= 2:
            layers_to_unfreeze.append('repeat_3')
        if n >= 3:
            layers_to_unfreeze.append('mixed_7a')

        for name, module in self.feature_extractor.backbone.named_children():
            if name in layers_to_unfreeze:
                for p in module.parameters():
                    p.requires_grad = True

    def get_param_groups(self, head_lr: float, backbone_lr_factor: float = 0.1):
        backbone_params = list(self.feature_extractor.parameters())
        head_params = (
            list(self.fusion.parameters()) +
            list(self.classifier.parameters())
        )
        return [
            {"params": backbone_params, "lr": head_lr * backbone_lr_factor},
            {"params": head_params, "lr": head_lr},
        ]