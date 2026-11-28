import os, sys
from typing import Any, Union
import numpy as np
import pandas as pd
import cv2
import skimage.filters as skf


# Function 
def is_right_eye(img, od_pos:tuple) -> bool:
    '''
    Function is used to decide the eye side of retinal image
    '''
    left_sum = img[od_pos[1], :od_pos[0]].sum()
    right_sum = img[od_pos[1], od_pos[0]:].sum()
    return True if right_sum < left_sum else False

def make_ROI_area(img:np.array, od_pos:Union[tuple, list], return_bool:bool=False):
    epsilon = 1e-12
    roi_configs = {'degree':35, 'radius':3.5*200}
    X, Y = np.meshgrid(np.arange(img.shape[1]), np.arange(img.shape[0]))
    # degree
    deg_area = np.arctan((Y - od_pos[1])/(X - od_pos[0] + epsilon)) * 180 / np.pi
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

    if return_bool:
        return roi_area, roi_bool
    
    return roi_area

def add_offset(old_pos:tuple, offset:tuple) -> tuple:
    new_pos = []
    for idx, a_tuple in enumerate(old_pos):
        if isinstance(a_tuple, tuple):
            new_pos.append(add_offset(a_tuple, offset))
        else:
            new_pos.append(a_tuple + offset[idx])
    return tuple(new_pos)

def crop_dark_region(img:np.array) -> dict:
    gray_plot_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    thresh = skf.threshold_isodata(gray_plot_img)
    bool_plot_img = np.where(gray_plot_img >= thresh)
    y_min, y_max = bool_plot_img[0].min(), bool_plot_img[0].max()
    x_min, x_max = bool_plot_img[1].min(), bool_plot_img[1].max()

    return {'croped_image': img[y_min:y_max, x_min:x_max], 
            'top_left': (x_min, y_min), 'bottom_right': (x_max, y_max)}
