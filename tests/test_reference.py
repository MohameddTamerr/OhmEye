"""Reference matching can fail closed without affecting optional manual selection."""

from pathlib import Path
import unittest

import cv2
import numpy as np

from pcbinspect.reference import find_reference


ROOT = Path(__file__).resolve().parents[1]


class ReferenceMatchingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.references = {
            path.stem: cv2.imread(str(path)) for path in (ROOT / "data" / "PCB_USED").glob("*.JPG")
        }

    def test_matches_a_board_and_its_rotated_capture(self):
        for relative in ("images/Short/09_short_10.jpg", "rotation/Short_rotation/09_short_10.jpg"):
            with self.subTest(path=relative):
                board = cv2.imread(str(ROOT / "data" / relative))
                self.assertEqual(find_reference(board, self.references), "09")

    def test_rejects_boards_without_a_catalog_match(self):
        unrelated = cv2.imread(str(ROOT / "examples" / "golden.png"))
        self.assertIsNone(find_reference(unrelated, self.references))
        self.assertIsNone(find_reference(np.zeros((200, 200, 3), dtype=np.uint8), self.references))

    def test_rejects_duplicate_reference_candidates(self):
        board = self.references["09"]
        self.assertIsNone(find_reference(board, {"board": board, "duplicate": board}))
