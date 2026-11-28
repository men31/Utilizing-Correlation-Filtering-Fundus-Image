import os, sys
from typing import Any
import numpy as np
import cv2


class BaseDetection:
    def __init__(self, method: int = cv2.TM_CCOEFF_NORMED):
        self.method = method

    def preprocess(self, x: dict) -> dict:
        raise NotImplementedError("The pre-processing is not implemented")

    def detection(self, x: dict) -> dict:
        img, template = x["image"], x["template"]
        res = cv2.matchTemplate(img, template, self.method)

        # post-process
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

        template_size = template.shape
        if self.method in [cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED]:
            top_left = min_loc
        else:
            top_left = max_loc
        bottom_right = (top_left[0] + template_size[1], top_left[1] + template_size[0])
        center = (
            top_left[0] + template_size[1] // 2,
            top_left[1] + template_size[0] // 2,
        )

        return {"conf": res.max(), "bbox": (top_left, bottom_right), "pos": center}


class GeneralDetection(BaseDetection):
    def __init__(self, method: int = cv2.TM_CCOEFF_NORMED, clahe: bool = False):
        super().__init__(method)

    def preprocess(self, x: dict) -> dict:
        img, template = x["image"], x["template"]
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray_template = cv2.cvtColor(template, cv2.COLOR_RGB2GRAY)
        return {"image": gray_img, "template": gray_template}

    def __call__(self, x: dict) -> dict:
        x = self.preprocess(x)
        return self.detection(x)
