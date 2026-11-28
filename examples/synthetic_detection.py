"""Run the real detector against deterministic, synthetic RGB patches."""
import numpy as np
from msri_screening.models import OD_Macula_detection


def main():
    rng = np.random.default_rng(42)
    image = rng.integers(0, 80, (240, 320, 3), dtype=np.uint8)
    optic_disc = rng.integers(0, 256, (24, 30, 3), dtype=np.uint8)
    macula = rng.integers(0, 256, (20, 22, 3), dtype=np.uint8)
    image[60:84, 220:250] = optic_disc
    image[140:160, 90:112] = macula
    # The historical ROI uses retinal geometry; disable it for artificial patches.
    result = OD_Macula_detection()(image, optic_disc, macula, roi=False)
    assert result["OD"]["pos"] == (235, 72), result
    assert result["M"]["pos"] == (101, 150), result
    print("Synthetic localization passed (not a retinal accuracy benchmark).")
    for landmark, prediction in result.items():
        print(f"{landmark}: center={prediction['pos']}, score={prediction['conf']:.4f}")


if __name__ == "__main__":
    main()
