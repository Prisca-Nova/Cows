"""
ResNet-50 backbone with ArcFace loss for cattle identification.

Architecture:
    Input image
    -> ResNet-50 (pretrained ImageNet, fc removed)
    -> BatchNorm1d
    -> Linear(2048 -> embed_dim)
    -> L2 normalisation
    -> ArcFaceHead (class weights, adds angular margin during training)
    -> Cross-Entropy loss
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class EmbeddingNet(nn.Module):
    """
    ResNet-50 backbone that outputs a fixed-size L2-normalised embedding.
    The classification head (ArcFaceHead) is kept separate so we can
    extract raw embeddings at inference time without it.
    """

    def __init__(self, embed_dim: int = 512, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet50(weights=weights)

        # Remove the original fc layer; keep everything up to the avg pool
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # output: (B, 2048, 1, 1)

        self.neck = nn.Sequential(
            nn.BatchNorm1d(2048),
            nn.Linear(2048, embed_dim, bias=False),
            nn.BatchNorm1d(embed_dim),
        )
        self.embed_dim = embed_dim

    def forward(self, x):
        x = self.features(x)          # (B, 2048, 1, 1)
        x = x.flatten(1)              # (B, 2048)
        x = self.neck(x)              # (B, embed_dim)
        x = F.normalize(x, p=2, dim=1)  # L2 normalise
        return x


class ArcFaceHead(nn.Module):
    """
    ArcFace (Additive Angular Margin) loss head.

    During forward pass it adds the angular margin m to the target class
    cosine and scales everything by s, then returns logits for cross-entropy.

    Reference: Deng et al. (2019) "ArcFace: Additive Angular Margin Loss
    for Deep Face Recognition"

    Args:
        embed_dim:  dimension of the input embedding (must be L2-normalised)
        num_classes: number of identity classes
        s:  scale factor (default 64)
        m:  angular margin in radians (default 0.5 ≈ 28.6°)
    """

    def __init__(self, embed_dim: int, num_classes: int,
                 s: float = 64.0, m: float = 0.5):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)

        # Pre-compute constants for numerical stability
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)   # threshold for safe margin addition
        self.mm = math.sin(math.pi - m) * m

    def forward(self, embeddings, labels=None):
        """
        Args:
            embeddings: (B, embed_dim) L2-normalised feature vectors
            labels:     (B,) integer class labels — required during training,
                        pass None during inference to get raw cosine logits

        Returns:
            logits: (B, num_classes) scaled logits
        """
        # Normalise class weight vectors
        W = F.normalize(self.weight, p=2, dim=1)  # (num_classes, embed_dim)

        # Cosine similarity between each embedding and each class centroid
        cosine = F.linear(embeddings, W)  # (B, num_classes)

        if labels is None:
            return self.s * cosine

        # Add angular margin to the target class only
        sine = torch.sqrt(1.0 - cosine.pow(2).clamp(0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m  # cos(theta + m)

        # Clamp: if cos(theta) < cos(pi - m), use linear approximation to avoid
        # the non-monotonic region where cos(theta + m) > cos(theta)
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # One-hot mask for target classes
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)

        # Replace cosine with phi only for the target class
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        logits *= self.s

        return logits


class CowIDModel(nn.Module):
    """
    Full model = EmbeddingNet + ArcFaceHead.
    Convenience wrapper for training.
    """

    def __init__(self, num_classes: int, embed_dim: int = 512,
                 pretrained: bool = True, s: float = 64.0, m: float = 0.5):
        super().__init__()
        self.backbone = EmbeddingNet(embed_dim=embed_dim, pretrained=pretrained)
        self.head = ArcFaceHead(embed_dim=embed_dim, num_classes=num_classes,
                                s=s, m=m)

    def forward(self, x, labels=None):
        emb = self.backbone(x)
        logits = self.head(emb, labels)
        return logits, emb

    def get_embedding(self, x):
        """Inference only — returns L2-normalised embedding, no head needed."""
        with torch.no_grad():
            return self.backbone(x)


if __name__ == "__main__":
    model = CowIDModel(num_classes=301, embed_dim=512, pretrained=False)
    x = torch.randn(4, 3, 224, 224)
    labels = torch.tensor([0, 1, 2, 3])
    logits, emb = model(x, labels)
    print(f"Logits shape: {logits.shape}")   # (4, 301)
    print(f"Embedding shape: {emb.shape}")   # (4, 512)
    print(f"Embedding norms: {emb.norm(dim=1)}")  # should all be ~1.0
