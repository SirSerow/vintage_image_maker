from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple


@dataclass(frozen=True)
class UserSettings:
    resolution: tuple[int, int] = (640, 480)  # Width x Height in pixels
    image_quality: int = 90  # JPEG quality from 0 to 100
    filter_type: Literal["none", "grayscale", "sepia", "invert"] = "none"
    aspect_ratio: Tuple[int, int] = (4, 3)  # Width x Height aspect ratio

    def __post_init__(self):
        if not (0 <= self.image_quality <= 100):
            raise ValueError("image_quality must be between 0 and 100")

        if self.resolution[0] <= 0 or self.resolution[1] <= 0:
            raise ValueError("resolution dimensions must be positive integers")

        if self.filter_type not in {"none", "grayscale", "sepia", "invert"}:
            raise ValueError(
                "filter_type must be one of 'none', 'grayscale', 'sepia', 'invert'"
            )

        if self.aspect_ratio[0] <= 0 or self.aspect_ratio[1] <= 0:
            raise ValueError("aspect_ratio dimensions must be positive integers")
