import numpy as np
import cv2

from .od_detection import ODDetection
from .macula_detection import MaculaDetection
from msri_screening.utils import make_ROI_area, crop_dark_region, add_offset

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
