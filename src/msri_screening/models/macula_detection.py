import cv2

from ._base_model import BaseDetection


class MaculaDetection(BaseDetection):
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
