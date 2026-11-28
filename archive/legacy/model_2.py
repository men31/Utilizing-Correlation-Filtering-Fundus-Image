import os, sys
from typing import Any
import numpy as np
import pandas as pd
import cv2

# sys.path.append('./utils/')
# from utils import make_ROI_area
# from base_model import BaseDetection
from utils.utils import make_ROI_area, crop_dark_region, add_offset
from utils.base_model import BaseDetection


class ODDetection(BaseDetection):
    def __init__(self, method:int=cv2.TM_CCOEFF_NORMED, clahe:bool=False):
        super().__init__(method)
        self.clahe = clahe

    def preprocess(self, x:dict) -> dict:
        img, template = x['image'], x['template']
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray_template = cv2.cvtColor(template, cv2.COLOR_RGB2GRAY)
        return {'image':gray_img, 'template':gray_template}

    def __call__(self, x:dict) -> dict:
        x = self.preprocess(x)
        return self.detection(x)
    

class MaculaDetection(BaseDetection):
    def __init__(self, method:int=cv2.TM_CCOEFF_NORMED, clahe:bool=False):
        super().__init__(method)
        self.clahe = clahe

    def preprocess(self, x:dict) -> dict:
        img, template = x['image'], x['template']
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray_template = cv2.cvtColor(template, cv2.COLOR_RGB2GRAY)
        return {'image':gray_img, 'template':gray_template}

    def __call__(self, x:dict) -> dict:
        x = self.preprocess(x)
        return self.detection(x)
    

class OD_Macula_detection:
    '''
    Optic disc and macula detection based on template matching techniuqe
    
    Arguments:
        - img [np.array]: the fundus image
        - opti_template [np.array]: the template for optic disc detection
        - m_template [np.array]: the template for macula detection
        - roi [bool]: If 'True', the image that is used to detect the macula will be scoped the search area by roi algorithms. Else 'False', the original image is used instead. default: 'True'.

    Return:
        - pred [dict]: the prediction of OD and macula {'OD':{'conf', 'bbox'}, 'M':{'conf', 'bbox'}}
    '''
    def __init__(self, od_method:int=cv2.TM_CCOEFF_NORMED, od_clahe:bool=False,
                 m_method:int=cv2.TM_CCOEFF_NORMED, m_clahe:bool=False):
        self.od_detection = ODDetection(method=od_method, clahe=od_clahe)
        self.m_detection = MaculaDetection(method=m_method, clahe=m_clahe)
    
    def __call__(self, img:np.array, opti_template:np.array, m_template:np.array, 
                       roi:bool=True, crop_roi:bool=True) -> dict:
        '''
        Optic disc and macula detection based on template matching techniuqe
        
        Arguments:
            - img [np.array]: the fundus image
            - opti_template [np.array]: the template for optic disc detection
            - m_template [np.array]: the template for macula detection
            - roi [bool]: If 'True', the image that is used to detect the macula will be scoped the search area by roi algorithms. Else 'False', the original image is used instead. default: 'True'.

        Return:
            - pred [dict]: the prediction of OD and macula {'OD':{'conf', 'bbox'}, 'M':{'conf', 'bbox'}}
        '''
        pred = {}
        x = {'image':img, 'template':opti_template}
        od_pred = self.od_detection(x)
        pred['OD'] = od_pred
        if roi:
            roi_img = make_ROI_area(img, od_pred['pos'])
        else:
            roi_img = img
        
        if crop_roi and roi:
            crop_dict = crop_dark_region(roi_img)
            roi_img = crop_dict['croped_image']

        x = {'image':roi_img, 'template':m_template}
        m_pred = self.m_detection(x)
        if crop_roi and roi:
            m_pred['pos'] = add_offset(m_pred['pos'], crop_dict['top_left'])
            m_pred['bbox'] = add_offset(m_pred['bbox'], crop_dict['top_left'])
        pred['M'] = m_pred
        return pred
    

# if __name__ == '__main__':
    # import matplotlib.pyplot as plt
    # img = (np.random.rand(500, 500, 3) * 255).astype(np.uint8)
    # # img = (np.zeros((500, 500, 3)) * 255).astype(np.uint8)
    # od_template = (np.random.rand(50, 50, 3) * 255).astype(np.uint8)
    # m_template = (np.random.rand(50, 50, 3) * 255).astype(np.uint8)
    # # m_template = (np.zeros((50, 50, 3)) * 255).astype(np.uint8)
    # m_template[10:40, 10:40] = 255
    # img[200:230, 200:230] = 255
    # od_detection = OD_Macula_detection()
    # t = od_detection(img, od_template, m_template, roi=False)
    # print(t)

    # plt.subplot(1, 3, 1)
    # plt.imshow(img)

    # plt.subplot(1, 3, 2)
    # plt.imshow(od_template)

    # plt.subplot(1, 3, 3)
    # plt.imshow(m_template)

    # plt.tight_layout()
    # plt.show()
