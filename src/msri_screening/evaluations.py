from typing import Union
from tqdm import tqdm

import numpy as np

from .utils import is_align_center, is_in_range, is_macula_center
from .models import OD_Macula_detection


def evaluate_good_poor(
    dataset,
    template: dict,
    thresh_val: Union[int, float] = 0.5,
    circle_range: int = 300,
    align_range: int = 100,
    center_range: int = 60,
    roi: bool = True,
):
    od_m_detection = OD_Macula_detection()
    opti_template, m_template = template["OD"], template["M"]
    pred_lst = []
    print(f"{circle_range=}, {align_range=}")
    for i in tqdm(range(len(dataset)), desc="progession"):
        # for i in tqdm(range(3), desc='progession'):
        img, label = dataset[i]
        res = od_m_detection(img, opti_template, m_template, roi=roi)
        od_bool = res["OD"]["conf"] >= thresh_val
        m_bool = res["M"]["conf"] >= thresh_val
        if od_bool and m_bool:
            m_pos = np.array(res["M"]["pos"])
            od_pos = np.array(res["OD"]["pos"])
            x_ref = np.array(img.shape[:2]) // 2
            range_bool = is_in_range(
                m_pos, x_ref, a_range=circle_range, return_report=False
            )
            align_bool = is_align_center(
                od_pos, m_pos, a_range=align_range, return_report=False
            )
            center_bool = is_macula_center(
                od_pos, m_pos, a_range=center_range, return_report=False
            )
            if (range_bool or center_bool) and align_bool:
                pred_lst.append(1)
            else:
                pred_lst.append(0)
        else:
            pred_lst.append(0)
    return pred_lst


def get_good_poor_report(
    dataset,
    template: dict,
    thresh_val: Union[int, float] = 0.5,
    circle_range: int = 300,
    align_range: int = 100,
    roi: bool = True,
):
    od_m_detection = OD_Macula_detection()
    opti_template, m_template = template["OD"], template["M"]
    report_dict = {
        "Actual": [],
        "Prediction": [],
        "OD_confident": [],
        "M_confident": [],
        "Dy_intercept": [],
        "Dr_distance": [],
        "OD_position": [],
        "M_position": [],
    }
    print(f"{circle_range=}, {align_range=}")
    for i in tqdm(range(len(dataset)), desc="progession"):
        img, label = dataset[i]
        res = od_m_detection(img, opti_template, m_template, roi=roi)
        od_bool = res["OD"]["conf"] >= thresh_val
        m_bool = res["M"]["conf"] >= thresh_val
        m_pos = np.array(res["M"]["pos"])
        od_pos = np.array(res["OD"]["pos"])
        x_ref = np.array(img.shape[:2]) // 2
        range_bool, dr_val = is_in_range(
            m_pos, x_ref, a_range=circle_range, return_report=True
        )
        align_bool, dy_inter = is_align_center(
            od_pos, m_pos, a_range=align_range, return_report=True
        )
        if od_bool and m_bool:
            if range_bool and align_bool:
                pred_val = 1
            else:
                pred_val = 0
        else:
            pred_val = 0
        report_dict["Actual"].append(label)
        report_dict["Prediction"].append(pred_val)
        report_dict["OD_confident"].append(res["OD"]["conf"])
        report_dict["M_confident"].append(res["M"]["conf"])
        report_dict["Dy_intercept"].append(dy_inter)
        report_dict["Dr_distance"].append(dr_val)
        report_dict["OD_position"].append(od_pos)
        report_dict["M_position"].append(m_pos)

    return report_dict
