import os
import tempfile
import unittest
from importlib.metadata import PackageNotFoundError, version

import cv2
import numpy as np
from PIL import Image
from scenedetect import ContentDetector, SceneManager, open_video

from interfaces.image_output import ImageOutput


class HeadlessOpenCVTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_desktop_opencv_is_not_installed(self):
        with self.assertRaises(PackageNotFoundError):
            version("opencv-python")

    def test_save_np_writes_png(self):
        path = os.path.join(self.tmp.name, "out.png")
        pixels = np.zeros((8, 12, 3), dtype=np.uint8)
        pixels[:, :, 2] = 255

        ImageOutput(fmt="np", ext="png", data=pixels).save(path)

        with Image.open(path) as image:
            self.assertEqual(image.format, "PNG")
            self.assertEqual(image.size, (12, 8))
            self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))

    def test_scenedetect_finds_two_scenes(self):
        path = os.path.join(self.tmp.name, "two_scenes.avi")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        self.assertTrue(writer.isOpened())
        for color in (0, 255):
            for _ in range(20):
                writer.write(np.full((48, 64, 3), color, dtype=np.uint8))
        writer.release()

        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector())
        scene_manager.detect_scenes(open_video(path), show_progress=False)

        self.assertEqual(len(scene_manager.get_scene_list()), 2)


if __name__ == "__main__":
    unittest.main()
