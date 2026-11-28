import numpy as np
import pandas as pd
from PIL import Image
import skimage.filters as skf
from torch.utils.data import Dataset
# from torchvision.transforms import v2
import torch
import cv2

from typing import Any, Optional, Union
import os, sys
import warnings

warnings.filterwarnings('ignore') 
seed = 2000
torch.manual_seed(seed)


def do_CLAHE(img:np.array) -> np.array:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clip_val = lab[:, :, 0].size / 256 * (1 + 3/100*(3-1))
    clahe_operator = cv2.createCLAHE(clipLimit=clip_val, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe_operator.apply(lab[:, :, 0])
    clahe_img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return clahe_img


class MESSIDOR_dataset(Dataset):
    def __init__(self, resize_shape:Optional[Union[tuple[int, int], list[int, int]]]=None, 
                 clahe_bool:bool=False, crop_dark:bool=False, task:str='object'):
        self.resize_shape = resize_shape
        self.clahe_bool = clahe_bool
        self.crop_dark = crop_dark
        self.task = task
        if sys.platform == 'win32':
            self.img_dir = r'D:\Aj_Aof_Work\OCT_Disease\DATASET\Messidors\images'
            self.label_dir = r'D:\Aj_Aof_Work\OCT_Disease\DATASET\Messidors\labels\train.csv'
        elif sys.platform == 'darwin':
            self.img_dir = r'/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/Dataset/Messidors/images'
            self.label_dir = r'/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/Dataset/Messidors/labels/train.csv'
        else:
            print('[-]  NOT FOUND THE PLATFORM NAME:', sys.platform)
        self.label_df = pd.read_csv(self.label_dir)

        self.a_img = None
        self.ratio = [1, 1]

    @property
    def curr_shape(self):
        if self.resize_shape:
            return self.resize_shape
        else:
            if self.a_img is None:
                self.a_img = Image.open(os.path.join(self.img_dir, self.label_df.iloc[0, 0]))
            return self.a_img.size
        
    def __len__(self) -> int:
        return len(self.label_df)
      
    def __getitem__(self, idx:int) -> dict:
        curr_name = self.label_df.iloc[idx, 0]
        m_x, m_y = self.label_df.iloc[idx]['fovea_x'], self.label_df.iloc[idx]['fovea_y']
        od_diameter = self.label_df.iloc[idx]['OD_diameter']
        img = Image.open(os.path.join(self.img_dir, curr_name))
        img = np.array(img)

        if self.crop_dark:
            gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            thresh = skf.threshold_isodata(gray_img)
            bool_img = (gray_img >= thresh).astype(int)
            x_bool_img = np.where(bool_img.sum(axis=0) >= 10)
            y_bool_img = np.where(bool_img.sum(axis=1) >= 10)
            y_min, y_max = y_bool_img[0][0], y_bool_img[0][-1]
            x_min, x_max = x_bool_img[0][0], x_bool_img[0][-1]
            img = img[y_min:y_max, x_min:x_max]
            m_x -= x_min
            m_y -= y_min

        if self.resize_shape:
            img_shape = img.shape[:2][::-1]

            ratio_x, ratio_y = self.resize_shape[0] / img_shape[0], self.resize_shape[1] / img_shape[1]
            m_x, m_y = int(m_x * ratio_x),  int(m_y * ratio_y)
            od_diameter_x, od_diameter_y = int(od_diameter * ratio_x), int(od_diameter * ratio_y)
            # img = img.resize(self.resize_shape)
            cv2.resize(img, self.resize_shape,interpolation = cv2.INTER_LINEAR)
        else:
            ratio_x, ratio_y = 1, 1
            od_diameter_x, od_diameter_y = od_diameter, od_diameter
        
        if self.clahe_bool:
            gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            thresh = skf.threshold_isodata(gray_img)
            img = do_CLAHE(img)
            img[gray_img < thresh] = 0
    
        match self.task:
            case 'object':
                sample = {'image': img, 'pos': (m_x, m_y), 'od_diameter': (od_diameter_x, od_diameter_y),
                        'ratio': (ratio_x, ratio_y)}
            case 'classify':
                sample = (img, 1)

        return sample   