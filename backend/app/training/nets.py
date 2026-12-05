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
