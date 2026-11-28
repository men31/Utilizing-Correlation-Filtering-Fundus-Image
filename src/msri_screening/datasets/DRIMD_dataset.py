import os, sys
from typing import Optional, Union

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from ._utils import do_CLAHE


class DRIMD_dataset(Dataset):
    def __init__(self, resize_shape:Optional[Union[int, tuple]]=None, clahe_bool:bool=False, balancing:bool=False):
        self.resize_shape = resize_shape if isinstance(resize_shape, tuple) else (resize_shape, resize_shape)
        self.clahe_bool = clahe_bool
        if sys.platform == 'darwin':
            self.img_dir = r'/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/Dataset/Mix_images'
            self.positive_dir = os.path.join(self.img_dir, 'positive')
            self.negative_dir = os.path.join(self.img_dir, 'negative')
        elif sys.platform == 'win32':
            self.img_dir = r'D:\Aj_Aof_Work\OCT_Disease\DATASET\DRIMDB'
            self.positive_dir = os.path.join(self.img_dir, 'positive')
            self.negative_dir = os.path.join(self.img_dir, 'negative')
        else:
            print('There is not the other OS support')
            sys.exit()

        positive_img_name_lst = [os.path.join(self.positive_dir, img_name) for img_name in os.listdir(self.positive_dir) if img_name.endswith(('.png', '.jpg', '.jpeg', '.tif'))]
        negative_img_name_lst  = [os.path.join(self.negative_dir, img_name) for img_name in os.listdir(self.negative_dir) if img_name.endswith(('.png', '.jpg', '.jpeg', '.tif'))]

        if balancing:
            if len(positive_img_name_lst) <= len(negative_img_name_lst):
                balance_num = len(positive_img_name_lst)
                temp_lst = np.random.choice(negative_img_name_lst, balance_num, replace=False)
                negative_img_name_lst = list(temp_lst)
            else:
                balance_num = len(negative_img_name_lst)
                temp_lst = np.random.choice(positive_img_name_lst, balance_num, replace=False)
                positive_img_name_lst = list(temp_lst)

        positive_label = [1]*len(positive_img_name_lst)
        negative_label = [0]*len(negative_img_name_lst)
        self.img_name_lst = positive_img_name_lst.copy()
        self.img_name_lst.extend(negative_img_name_lst)
        self.label = positive_label.copy()
        self.label.extend(negative_label)

        self.a_img = None

    @property
    def curr_shape(self):
        if self.resize_shape:
            return self.resize_shape
        else:
            if self.a_img is None:
                self.a_img = Image.open(self.img_name_lst[0])
            return self.a_img.size

    def __len__(self):
        return len(self.label)
    
    def __getitem__(self, idx:int):
        img = Image.open(self.img_name_lst[idx])
        label = self.label[idx]

        if self.resize_shape:
            img = img.resize(self.resize_shape)
        
        img = np.array(img)

        if self.clahe_bool:
            img = do_CLAHE(img)

        return img, label