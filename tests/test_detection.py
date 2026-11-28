import cv2
import numpy as np
import pytest
from msri_screening.models import GeneralDetection, OD_Macula_detection


@pytest.mark.parametrize("method", [cv2.TM_CCOEFF_NORMED, cv2.TM_SQDIFF_NORMED])
def test_localizes_inserted_patch(method):
    rng = np.random.default_rng(7)
    image = rng.integers(0, 100, (90, 140, 3), dtype=np.uint8)
    template = rng.integers(0, 256, (12, 18, 3), dtype=np.uint8)
    image[31:43, 77:95] = template
    result = GeneralDetection(method=method)({"image": image, "template": template})
    assert result["bbox"] == ((77, 31), (95, 43))
    assert result["pos"] == (86, 37)


def test_two_landmarks():
    rng = np.random.default_rng(42)
    image = rng.integers(0, 80, (240, 320, 3), dtype=np.uint8)
    od = rng.integers(0, 256, (24, 30, 3), dtype=np.uint8)
    macula = rng.integers(0, 256, (20, 22, 3), dtype=np.uint8)
    image[60:84, 220:250] = od
    image[140:160, 90:112] = macula
    result = OD_Macula_detection()(image, od, macula, roi=False)
    assert result["OD"]["pos"] == (235, 72)
    assert result["M"]["pos"] == (101, 150)
