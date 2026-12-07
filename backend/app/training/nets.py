from __future__ import annotations

import torch
from torch import nn


class TaskNet(nn.Module):
    """小型卷积网络。检测、关键点和折线都预测主实例；分割预测主实例掩码。"""

    def __init__(self, task: str, num_classes: int, keypoint_count: int = 17, line_points: int = 8) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes 至少为 1")
        self.task = task
        self.keypoint_count = keypoint_count
        self.line_points = line_points
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, num_classes)
        self.bbox_head = nn.Linear(64, 4)
        self.point_head = nn.Linear(64, max(keypoint_count, line_points) * 2)
        self.mask_head = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),
        )

    def forward(self, images: torch.Tensor):
        features = self.encoder(images)
        pooled = self.pool(features).flatten(1)
        logits = self.classifier(pooled)
        if self.task == "classification":
            return logits
        if self.task == "detection":
            return logits, torch.sigmoid(self.bbox_head(pooled))
        if self.task == "segmentation":
            return logits, self.mask_head(features)
        if self.task == "keypoints":
            points = torch.sigmoid(self.point_head(pooled))
            return logits, points[:, : self.keypoint_count * 2]
        if self.task == "line_detection":
            points = torch.sigmoid(self.point_head(pooled))
            return logits, points[:, : self.line_points * 2]
        raise RuntimeError(f"未知任务：{self.task}")

    def output_names(self) -> list[str]:
        if self.task == "classification":
            return ["logits"]
        if self.task == "detection":
            return ["logits", "bbox"]
        if self.task == "segmentation":
            return ["logits", "mask"]
        if self.task == "keypoints":
            return ["logits", "keypoints"]
        return ["logits", "polyline"]


class FrameTrackNet(nn.Module):
    """逐帧检测加跟踪编号。输入仍是单帧 RGB，方便沿用图像侧的 ONNX 和校准。"""

    def __init__(self, num_classes: int, num_tracks: int) -> None:
        super().__init__()
        if num_classes < 1 or num_tracks < 1:
            raise ValueError("类别和跟踪编号至少各有一个")
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(32, num_classes)
        self.bbox_head = nn.Linear(32, 4)
        self.track_head = nn.Linear(32, num_tracks)

    def forward(self, images: torch.Tensor):
        pooled = self.encoder(images).flatten(1)
        return self.classifier(pooled), torch.sigmoid(self.bbox_head(pooled)), self.track_head(pooled)

    def output_names(self) -> list[str]:
        return ["logits", "bbox", "track_logits"]


class TextNet(nn.Module):
    """字符嵌入。分类对有效字符取平均，序列标注给每个字符一个标签。"""

    def __init__(self, vocab_size: int, num_classes: int, num_tags: int, task: str) -> None:
        super().__init__()
        if vocab_size < 2:
            raise ValueError("词表至少要有填充和未登录两个符号")
        self.task = task
        self.embed = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.classifier = nn.Linear(32, max(num_classes, 1))
        self.tagger = nn.Linear(32, max(num_tags, 1))

    def forward(self, tokens: torch.Tensor):
        hidden = self.embed(tokens)
        if self.task == "sequence_labeling":
            return self.tagger(hidden)
        mask = (tokens != 0).to(hidden.dtype).unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.classifier(pooled)
