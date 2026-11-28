from typing import List, Dict, Tuple, Iterable, Union
from joblib import Parallel, delayed

import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm
import torch

from msri_screening.models import OD_Macula_detection
from msri_screening.utils import is_in_range, is_align_center, split_list2columns

import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)


def compute_image_quality(image: np.ndarray) -> Dict[str, float]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Laplacian Variance (Focus measure)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Sobel (Tenengrad)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = np.sqrt(sobelx**2 + sobely**2).mean()

    # Brenner's measure
    brenner = np.sum((gray[:, 2:] - gray[:, :-2]) ** 2)

    # Michelson contrast
    I_max = gray.max()
    I_min = gray.min()
    michelson = (I_max - I_min) / (I_max + I_min + 1e-6)

    # RMS contrast
    rms_contrast = gray.std()

    # Histogram entropy (exposure/contrast metric)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist_norm = hist.ravel() / hist.sum()
    hist_norm = hist_norm[hist_norm > 0]
    entropy = -np.sum(hist_norm * np.log2(hist_norm))

    return {
        "Laplacian Variance (Focus)": laplacian_var,
        # "Tenengrad (Focus)": tenengrad,
        # "Brenner Gradient (Focus)": brenner,
        "Michelson Contrast": michelson,
        # "RMS Contrast": rms_contrast,
        # "Histogram Entropy": entropy,
    }


def _feature_extraction(img, template: dict, roi: bool = True):
    od_m_detection = OD_Macula_detection()
    opti_template, m_template = template["OD"], template["M"]
    res = od_m_detection(img, opti_template, m_template, roi=roi)
    # Get the OD and macula confidence
    od_conf = res["OD"]["conf"]
    m_conf = res["M"]["conf"]
    # Get the OD and macula positions
    m_pos = np.array(res["M"]["pos"])
    od_pos = np.array(res["OD"]["pos"])
    x_ref = np.array(img.shape[:2]) // 2
    # Get the imformation of the OD and macula
    _, dr_val = is_in_range(m_pos, x_ref, return_report=True)
    _, dy_inter = is_align_center(od_pos, m_pos, return_report=True)

    organ_info_dict = {
        "OD_conf": od_conf,
        "M_conf": m_conf,
        "OD_position": od_pos,
        "M_position": m_pos,
        "Dy_intercept": dy_inter,
        "Dr_distance": dr_val,
    }

    # Get the image quality
    # img_quality_dict = compute_image_quality(img)

    # Combine the dictionaries
    info_dict = organ_info_dict.copy()
    # info_dict.update(img_quality_dict)

    return info_dict


def feature_extraction(
    datasets: Iterable, template: dict, roi: bool = True, n_jobs: int = -1
) -> pd.DataFrame:
    """
    Parallel feature extraction using joblib.
    Args:
        datasets: A PyTorch Dataset or NumPy array of images.
        template: The template for OD and macula detection.
        roi: Whether to use ROI or not.
        n_jobs: Number of parallel workers (default = -1 for all cores).
    Returns:
        A DataFrame with extracted features.
    """

    # Prepare iterable images from dataset
    if isinstance(datasets, torch.utils.data.Dataset):
        img_iterable = [
            datasets[i][0] for i in tqdm(range(len(datasets)), desc="Preparing images")
        ]
    elif isinstance(datasets, (np.ndarray, list, tuple)):
        img_iterable = [
            datasets[i] for i in tqdm(range(len(datasets)), desc="Preparing images")
        ]
    else:
        raise ValueError("The datasets must be a Dataset, list, tuple, or np.ndarray.")

    # Parallel feature extraction
    results = Parallel(n_jobs=n_jobs)(
        delayed(_feature_extraction)(img, template, roi=roi)
        for img in tqdm(img_iterable, desc="Parallel Feature Extraction")
    )

    # Combine results into a DataFrame
    info_df = pd.DataFrame(results)

    # Split the columns
    info_df = split_list2columns(info_df, ["OD_position", "M_position"])
    info_df = info_df[sorted(info_df.columns)]
    
    return info_df
