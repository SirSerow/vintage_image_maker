from typing import Tuple

import cv2
import numpy as np
from loguru import logger

from user_types import UserSettings


class ImageProcessor:
    def __init__(self, user_settings: UserSettings, logger_instance=None) -> None:
        self.user_settings = user_settings
        self.logger = logger_instance or logger

    def _crop_aspect_ratio(
        self, image: np.ndarray, target_aspect_ratio: Tuple[int, int]
    ) -> np.ndarray:
        """
        Crop the image to the target aspect ratio.

        Args:
            image (np.ndarray): The input image.
            target_aspect_ratio (Tuple[int, int]): The desired aspect ratio, for example (16, 9).
        """
        self.logger.debug(f"Cropping image to aspect ratio: {target_aspect_ratio}")

        vertical = True if image.shape[0] / image.shape[1] > 1 else False

        if (target_aspect_ratio[0] / target_aspect_ratio[1] > 1) and vertical:
            target_aspect_ratio_temp = (target_aspect_ratio[1], target_aspect_ratio[0])
            target_aspect_ratio = target_aspect_ratio_temp
        elif (not vertical) and (target_aspect_ratio[0] / target_aspect_ratio[1] < 1):
            target_aspect_ratio_temp = (target_aspect_ratio[1], target_aspect_ratio[0])
            target_aspect_ratio = target_aspect_ratio_temp

        target_ratio = target_aspect_ratio[0] / target_aspect_ratio[1]
        current_ratio = image.shape[1] / image.shape[0]

        if current_ratio > target_ratio:
            new_width = int(image.shape[0] * target_ratio)
            offset = (image.shape[1] - new_width) // 2
            cropped_image = image[:, offset : offset + new_width]
        else:
            new_height = int(image.shape[1] / target_ratio)
            offset = (image.shape[0] - new_height) // 2
            cropped_image = image[offset : offset + new_height, :]

        return cropped_image

    def _downscale_image(
        self, image: np.ndarray, target_resolution: Tuple[int, int]
    ) -> np.ndarray:
        """
        Downscale the image to user settings resolution.

        Args:
            image (np.ndarray): The input image.
        """

        user_res = target_resolution

        is_user_res_vertical = True if user_res[1] / user_res[0] > 1 else False
        is_image_vertical = True if image.shape[0] / image.shape[1] > 1 else False

        if is_user_res_vertical != is_image_vertical:
            user_res = (user_res[1], user_res[0])

        if image.shape[1] > user_res[0] or image.shape[0] > user_res[1]:
            self.logger.debug(
                f"Downscaling image from {image.shape[1]}x{image.shape[0]} to {user_res[0]}x{user_res[1]}"
            )

            image = cv2.resize(image, user_res, interpolation=cv2.INTER_AREA)

        return image

    def _add_sensor_noise(self, image: np.ndarray) -> np.ndarray:
        """
        Add sensor noise to the image.

        Args:
            image (np.ndarray): The input image.
        """

        row, col, ch = image.shape
        mean = 0
        sigma = 10
        gauss = np.random.normal(mean, sigma, (row, col, ch))
        gauss = gauss.reshape(row, col, ch)
        noisy_image = image + gauss
        noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)

        return noisy_image

    def _add_white_balance_shift(self, image: np.ndarray) -> np.ndarray:
        """
        Adds a white balance shift to the image.

        Args:
            image (np.ndarray): The input image.

        Returns:
            np.ndarray: The image with white balance shift applied.
        """

        gains = np.array(
            [1.05, 1.00, 0.95], dtype=np.float32
        )  # a touch cooler/greenish
        up_f = image.astype(np.float32) * gains[None, None, :]
        up = np.clip(up_f, 0, 255).astype(np.uint8)

        return up

    def _add_contast_variation(self, image: np.ndarray) -> np.ndarray:
        """
        Adds contrast variation to the image.

        Args:
            image (np.ndarray): The input image.

        Returns:
            np.ndarray: The image with contrast variation applied.
        """

        alpha = 1.1  # Contrast control
        beta = 10  # Brightness control

        adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

        return adjusted

    def _posterize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Posterizes the image to reduce the number of colors.

        Args:
            image (np.ndarray): The input image.

        Returns:
            np.ndarray: The posterized image.
        """
        bits = 6  # Number of bits to keep
        shift = 8 - bits
        x = image.astype(np.uint8)

        return ((x >> shift) << shift).astype(np.uint8)  # type: ignore

    def _oversharpen_image(self, image: np.ndarray) -> np.ndarray:
        """
        Oversharpens the image.

        Args:
            image (np.ndarray): The input image.

        Returns:
            np.ndarray: The oversharpened image.
        """
        blur = cv2.GaussianBlur(image, (0, 0), 1.0)
        image = cv2.addWeighted(image, 1.35, blur, -0.35, 0)

        return image

    def _add_tiny_blur(self, image: np.ndarray) -> np.ndarray:
        """
        Adds a tiny blur to the image.

        Args:
            image (np.ndarray): The input image.

        Returns:
            np.ndarray: The blurred image.
        """
        blurred_image = cv2.GaussianBlur(image, (0, 0), 0.6)
        return blurred_image

    def __call__(self, image: np.ndarray) -> np.ndarray:
        logger.debug("Starting image processing")
        # Crop to aspect ratio 4:3
        image = self._crop_aspect_ratio(image, self.user_settings.aspect_ratio)
        # Downscale to user resolution
        image = self._downscale_image(image, self.user_settings.resolution)
        # Add sensor noise
        image = self._add_sensor_noise(image)
        # Add white balance shift
        image = self._add_white_balance_shift(image)
        # Add contrast variation
        image = self._add_contast_variation(image)
        # Posterize image
        image = self._posterize_image(image)
        # Oversharpen image
        image = self._oversharpen_image(image)
        # Add tiny blur
        image = self._add_tiny_blur(image)
        logger.debug("Finished image processing")
        return image
