from typing import Union

import numpy as np

from msri_screening.utils import (
    is_in_region,
    is_out_region,
)
from msri_screening.models import OD_Macula_detection


def rulebase_screening(
    img: np.array,
    template: dict,
    thresh_val: Union[int, float] = 0.45,
    epsilon: int = 170,
    delta: int = 200,
    roi: bool = True,
):
    od_m_detection = OD_Macula_detection()
    opti_template, m_template = template["OD"], template["M"]
    res = od_m_detection(img, opti_template, m_template, roi=roi)
    m_pos = np.array(res["M"]["pos"])
    od_pos = np.array(res["OD"]["pos"])
    # check the confidence of prediction
    od_bool = res["OD"]["conf"] >= thresh_val
    m_bool = res["M"]["conf"] >= thresh_val
    y_ref, x_ref = np.array(img.shape[:2]) // 2

    # check the condition of R1 and R2
    r1_bool = is_in_region(od_pos[1], center=y_ref, epsilon=epsilon) & is_in_region(m_pos[1], center=y_ref, epsilon=epsilon)
    r2_bool = is_out_region(od_pos[0], center=x_ref, delta=delta)

    all_logic = all((od_bool, m_bool, r1_bool, r2_bool))
    
    return int(all_logic)
