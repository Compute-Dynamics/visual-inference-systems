import unittest

from evaluation import cube_mask, evaluate


class SpatialVerdictTest(unittest.TestCase):
    def test_points_against_reference_cube(self):
        mask = cube_mask((640, 480))
        for point, expected in [
            ((130, 300), "inside_cube"),
            ((460, 270), "outside_cube"),
            ((-0.1, 300), "outside_image"),
            ((640, 300), "outside_image"),
            (None, "not_evaluable"),
        ]:
            with self.subTest(point=point):
                self.assertEqual(evaluate(point, mask), expected)
