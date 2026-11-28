import os, sys
from typing import Any
import numpy as np
import pandas as pd
import cv2


# Function 
def is_right_eye(img, od_pos:tuple) -> bool:
    '''
    Function is used to decide the eye side of retinal image
    '''
    left_sum = img[od_pos[1], :od_pos[0]].sum()
    right_sum = img[od_pos[1], od_pos[0]:].sum()
    return True if right_sum < left_sum else False

def make_ROI_area(img, od_pos):
    roi_configs = {'degree':35, 'radius':3.5*200}
    X, Y = np.meshgrid(np.arange(img.shape[1]), np.arange(img.shape[0]))
    # degree
    deg_area = np.arctan((Y - od_pos[1])/(X - od_pos[0])) * 180 / np.pi
    deg_bool = (deg_area >= -roi_configs['degree']) & (deg_area <= roi_configs['degree'])
    # radius distance
    rad_area = (Y - od_pos[1])**2 + (X - od_pos[0])**2
    rad_bool = rad_area <= (roi_configs['radius'])**2
    # side of eye
    side_bool = np.array(np.zeros(img.shape[:2]), dtype=bool)
    side_bool[:, :od_pos[0]] = True if is_right_eye(img, od_pos) else False
    side_bool[:, od_pos[0]:] = False if is_right_eye(img, od_pos) else True
    # The roi
    roi_bool = deg_bool & rad_bool & side_bool
    roi_area = np.zeros_like(img)
    roi_area[roi_bool] = img[roi_bool]
    
    return roi_area


class OD_Macula_detection:
    '''
    Optic disc and macula detection based on template matching techniuqe
    
    Arguments:
        - templates [dict]: the dictionary of OD and macula template for detection {'OD': np.array(OD_template), 'M': np.array(M_template)}

    Return:
        - pred [dict]: the prediction of OD and macula {'OD':{'conf', 'bbox'}, 'M':{'conf', 'bbox'}}
    '''
    def __init__(self, process_type='default', clahe:bool=False):
        self.templates = {}
        self.process_type = process_type
        self.clahe = clahe
        self.OD_independent_threshold = 0.94 # Optimized value
        self.M_independent_threshold = 0.91 # Optimized value
        
    def voting_matchTemplate(self, img, gray_template, corr=cv2.TM_CCOEFF_NORMED):
        b_res, b_max_val = 0, 0
        for idx in range(img.shape[-1]):
            a_img = img[:, :, idx].copy()
            res = cv2.matchTemplate(a_img, gray_template, corr)
            if res.max() > b_max_val:
                b_res = res
        return b_res
    
    def OD_preprocess(self, img, template):
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray_template = cv2.cvtColor(template, cv2.COLOR_RGB2GRAY)
        return gray_img, gray_template

    def OD_detection(self, img, template):
        self.templates['OD'] = template
        opti_template = self.templates['OD'].copy()

        # pre-process
        gray_img, gray_template = self.OD_preprocess(img, opti_template)

        # calculation
        res = cv2.matchTemplate(gray_img, gray_template, cv2.TM_CCOEFF_NORMED)

        # post-process
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
        
        template_size = gray_template.shape
        top_left = max_loc
        bottom_right = (top_left[0] + template_size[1], top_left[1] + template_size[0])
        center = (top_left[0] + template_size[1]//2, top_left[1] + template_size[0]//2)

        return {'OD':{'conf':res.max(), 'bbox':(top_left, bottom_right), 'pos': center}}
    
    def Macula_preprocess(self, img, template):
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray_template = cv2.cvtColor(template, cv2.COLOR_RGB2GRAY)
        # new_img = []
        # for idx in range(img.shape[-1]):
        #     a_img = img[:, :, idx].copy()
        #     clip_val = a_img.size / 256 * (1 + 3/100*(3-1))
        #     clahe_operator = cv2.createCLAHE(clipLimit=clip_val, tileGridSize=(8, 8))
        #     a_img = clahe_operator.apply(a_img)
        #     new_img.append(np.expand_dims(a_img, axis=-1))
        # gray_img = np.concatenate(new_img, axis=-1)
        return gray_img, gray_template

    def Macula_detection(self, img, template):
        self.templates['M'] = template
        m_template = self.templates['M'].copy()

        # pre-process
        gray_img, gray_template = self.Macula_preprocess(img, m_template)

        # calculation
        res = cv2.matchTemplate(gray_img, gray_template, cv2.TM_CCOEFF_NORMED)
        # res = self.voting_matchTemplate(img.copy(), gray_template, corr=cv2.TM_CCOEFF_NORMED)

        # post-process
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
        
        template_size = gray_template.shape
        top_left = max_loc
        bottom_right = (top_left[0] + template_size[1], top_left[1] + template_size[0])
        center = (top_left[0] + template_size[1]//2, top_left[1] + template_size[0]//2)

        return {'M':{'conf':res.max(), 'bbox':(top_left, bottom_right), 'pos': center}}

    def Both_detection(self, img, opti_template, m_template, roi=False):
        pred = {}
        od_pred = self.OD_detection(img, opti_template)
        pred.update(od_pred)
        if roi:
            roi_img = make_ROI_area(img, od_pred['OD']['pos'])
        else:
            roi_img = img
        m_pred = self.Macula_detection(roi_img, m_template)
        pred.update(m_pred)
        return pred
