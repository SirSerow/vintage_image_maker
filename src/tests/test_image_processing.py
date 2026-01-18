import numpy as np
import cv2
import pytest
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from img_proc.image_processing import ImageProcessor
from user_types.user_settings import UserSettings


@pytest.fixture
def sample_image():
    """Create a sample test image (800x600 RGB)."""
    # image = np.zeros((600, 800, 3), dtype=np.uint8)
    # # Add some color gradients and patterns for better visualization
    # image[:, :, 0] = np.linspace(0, 255, 800, dtype=np.uint8)  # Red gradient
    # image[:, :, 1] = np.linspace(0, 255, 600, dtype=np.uint8).reshape(
    #     -1, 1
    # )  # Green gradient
    # image[:, :, 2] = 128  # Constant blue
    # # Add some shapes for testing
    # cv2.circle(image, (400, 300), 100, (255, 255, 0), -1)
    # cv2.rectangle(image, (200, 150), (600, 450), (0, 255, 255), 5)
    load_image_path = Path(__file__).parent / "test_images" / "sample_image_2.jpg"
    image = cv2.imread(str(load_image_path))
    assert image is not None, f"Failed to load image from {load_image_path}"
    return image


@pytest.fixture
def vertical_image():
    """Create a vertical test image (600x800 RGB)."""
    image = np.zeros((800, 600, 3), dtype=np.uint8)
    image[:, :, 0] = 100
    image[:, :, 1] = 150
    image[:, :, 2] = 200
    cv2.circle(image, (300, 400), 80, (255, 0, 255), -1)
    return image


@pytest.fixture
def default_settings():
    """Create default user settings."""
    return UserSettings(
        resolution=(640, 480), aspect_ratio=(4, 3), image_quality=90, filter_type="none"
    )


@pytest.fixture
def processor(default_settings):
    """Create an ImageProcessor instance with default settings."""
    return ImageProcessor(default_settings)


class TestImageProcessor:
    """Test suite for ImageProcessor class."""

    def test_initialization(self, default_settings):
        """Test that ImageProcessor initializes correctly."""
        processor = ImageProcessor(default_settings)
        assert processor.user_settings == default_settings
        assert processor.logger is not None

    def test_crop_aspect_ratio_horizontal(self, processor, sample_image):
        """Test cropping to 4:3 aspect ratio on horizontal image."""
        original_shape = sample_image.shape
        cropped = processor._crop_aspect_ratio(sample_image, (4, 3))

        assert cropped.shape[2] == 3  # Still RGB
        assert cropped.shape[0] <= original_shape[0]
        assert cropped.shape[1] <= original_shape[1]

        # Check aspect ratio is approximately 4:3
        aspect_ratio = cropped.shape[1] / cropped.shape[0]
        expected_ratio = 4 / 3
        assert abs(aspect_ratio - expected_ratio) < 0.01

    def test_crop_aspect_ratio_vertical(self, processor, vertical_image):
        """Test cropping vertical image to appropriate aspect ratio."""
        cropped = processor._crop_aspect_ratio(vertical_image, (4, 3))

        # For vertical images, aspect ratio should be flipped to 3:4
        aspect_ratio = cropped.shape[1] / cropped.shape[0]
        expected_ratio = 3 / 4
        assert abs(aspect_ratio - expected_ratio) < 0.01

    def test_crop_aspect_ratio_16_9(self, processor, sample_image):
        """Test cropping to 16:9 aspect ratio."""
        cropped = processor._crop_aspect_ratio(sample_image, (16, 9))

        aspect_ratio = cropped.shape[1] / cropped.shape[0]
        expected_ratio = 16 / 9
        assert abs(aspect_ratio - expected_ratio) < 0.01

    def test_downscale_image(self, processor, sample_image):
        """Test image downscaling."""
        target_resolution = (640, 480)
        downscaled = processor._downscale_image(sample_image, target_resolution)

        assert downscaled.shape[1] == target_resolution[0]
        assert downscaled.shape[0] == target_resolution[1]

    def test_downscale_smaller_image_unchanged(self, processor):
        """Test that images smaller than target resolution are not upscaled."""
        small_image = np.zeros((200, 300, 3), dtype=np.uint8)
        result = processor._downscale_image(small_image, (640, 480))

        # Image should remain unchanged
        assert result.shape == small_image.shape

    def test_add_sensor_noise(self, processor, sample_image):
        """Test that sensor noise is added to the image."""
        noisy = processor._add_sensor_noise(sample_image)

        assert noisy.shape == sample_image.shape
        assert noisy.dtype == np.uint8
        # Check that images are different (noise was added)
        assert not np.array_equal(noisy, sample_image)
        # Check values are still in valid range
        assert np.all(noisy >= 0) and np.all(noisy <= 255)

    def test_add_white_balance_shift(self, processor, sample_image):
        """Test white balance shift application."""
        shifted = processor._add_white_balance_shift(sample_image)

        assert shifted.shape == sample_image.shape
        assert shifted.dtype == np.uint8
        assert not np.array_equal(shifted, sample_image)

    def test_add_contrast_variation(self, processor, sample_image):
        """Test contrast variation application."""
        contrasted = processor._add_contast_variation(sample_image)

        assert contrasted.shape == sample_image.shape
        assert contrasted.dtype == np.uint8

    def test_posterize_image(self, processor, sample_image):
        """Test image posterization."""
        posterized = processor._posterize_image(sample_image)

        assert posterized.shape == sample_image.shape
        assert posterized.dtype == np.uint8

    def test_oversharpen_image(self, processor, sample_image):
        """Test image oversharpening."""
        sharpened = processor._oversharpen_image(sample_image)

        assert sharpened.shape == sample_image.shape

    def test_add_tiny_blur(self, processor, sample_image):
        """Test tiny blur application."""
        blurred = processor._add_tiny_blur(sample_image)

        assert blurred.shape == sample_image.shape
        assert blurred.dtype == np.uint8

    def test_full_pipeline(self, processor, sample_image):
        """Test the complete image processing pipeline."""
        processed = processor(sample_image)

        # Check output properties
        assert processed.dtype == np.uint8
        assert processed.shape[2] == 3  # RGB
        assert processed.shape[1] == processor.user_settings.resolution[0]
        assert processed.shape[0] == processor.user_settings.resolution[1]

    def test_full_pipeline_with_visualization(self, processor, sample_image):
        """Test pipeline and save images for visual inspection."""
        # Process the image
        processed = processor(sample_image)

        # Create output directory
        output_dir = Path(__file__).parent / "test_output"
        output_dir.mkdir(exist_ok=True)

        # Save original and processed images
        cv2.imwrite(str(output_dir / "original.png"), sample_image)
        cv2.imwrite(str(output_dir / "processed.png"), processed)

        # Create a side-by-side comparison
        # Resize original to match processed for comparison
        original_resized = cv2.resize(
            sample_image, (processed.shape[1], processed.shape[0])
        )
        comparison = np.hstack([original_resized, processed])
        cv2.imwrite(str(output_dir / "comparison.png"), comparison)

        # Display images if running interactively
        try:
            cv2.imshow("Original", sample_image)
            cv2.imshow("Processed", processed)
            cv2.imshow("Side-by-Side Comparison", comparison)
            cv2.waitKey(2000)  # Display for 2 seconds
            cv2.destroyAllWindows()
        except:
            # If display is not available (e.g., headless environment)
            pass

        print(f"\nTest images saved to: {output_dir.absolute()}")
        print(f"- original.png: Original test image")
        print(f"- processed.png: Processed image")
        print(f"- comparison.png: Side-by-side comparison")

        assert processed.shape[1] == processor.user_settings.resolution[0]
        assert processed.shape[0] == processor.user_settings.resolution[1]

    def test_different_resolutions(self, sample_image):
        """Test processing with different resolution settings."""
        # Only test downscaling since the function doesn't upscale
        resolutions = [(320, 240), (640, 480)]

        for res in resolutions:
            settings = UserSettings(resolution=res, aspect_ratio=(4, 3))
            processor = ImageProcessor(settings)
            processed = processor(sample_image)

            assert processed.shape[1] == res[0]
            assert processed.shape[0] == res[1]

    def test_different_aspect_ratios(self, sample_image):
        """Test processing with different aspect ratios."""
        aspect_ratios = [(4, 3), (16, 9), (1, 1), (3, 2)]

        for ar in aspect_ratios:
            settings = UserSettings(resolution=(640, 480), aspect_ratio=ar)
            processor = ImageProcessor(settings)
            processed = processor(sample_image)

            # Check that final image has correct resolution
            assert processed.shape[1] == 640
            assert processed.shape[0] == 480

    def test_pipeline_preserves_color_channels(self, processor, sample_image):
        """Test that the pipeline preserves 3 color channels."""
        processed = processor(sample_image)
        assert len(processed.shape) == 3
        assert processed.shape[2] == 3

    def test_step_by_step_visualization(self, processor, sample_image):
        """Test and visualize each processing step individually."""
        output_dir = Path(__file__).parent / "test_output" / "steps"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save original
        cv2.imwrite(str(output_dir / "00_original.png"), sample_image)

        # Step 1: Crop
        step1 = processor._crop_aspect_ratio(
            sample_image, processor.user_settings.aspect_ratio
        )
        cv2.imwrite(str(output_dir / "01_cropped.png"), step1)

        # Step 2: Downscale
        step2 = processor._downscale_image(step1, processor.user_settings.resolution)
        cv2.imwrite(str(output_dir / "02_downscaled.png"), step2)

        # Step 3: Add noise
        step3 = processor._add_sensor_noise(step2)
        cv2.imwrite(str(output_dir / "03_noise_added.png"), step3)

        # Step 4: White balance
        step4 = processor._add_white_balance_shift(step3)
        cv2.imwrite(str(output_dir / "04_white_balance.png"), step4)

        # Step 5: Contrast
        step5 = processor._add_contast_variation(step4)
        cv2.imwrite(str(output_dir / "05_contrast.png"), step5)

        # Step 6: Posterize
        step6 = processor._posterize_image(step5)
        cv2.imwrite(str(output_dir / "06_posterized.png"), step6)

        # Step 7: Oversharpen
        step7 = processor._oversharpen_image(step6)
        cv2.imwrite(str(output_dir / "07_sharpened.png"), step7)

        # Step 8: Tiny blur
        step8 = processor._add_tiny_blur(step7)
        cv2.imwrite(str(output_dir / "08_final_blur.png"), step8)

        print(f"\nStep-by-step images saved to: {output_dir.absolute()}")
        print("Files:")
        for i, name in enumerate(
            [
                "original",
                "cropped",
                "downscaled",
                "noise_added",
                "white_balance",
                "contrast",
                "posterized",
                "sharpened",
                "final_blur",
            ]
        ):
            print(f"  {i:02d}_{name}.png")

        assert step8.shape == (
            processor.user_settings.resolution[1],
            processor.user_settings.resolution[0],
            3,
        )


if __name__ == "__main__":
    # Allow running tests directly with visualization
    pytest.main([__file__, "-v", "-s"])
