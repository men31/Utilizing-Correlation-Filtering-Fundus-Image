import numpy as np
import pandas as pd
from PIL import Image
import skimage.filters as skf
from torch.utils.data import Dataset
from torchvision.transforms import v2
import torch
import cv2

from typing import Optional, Union
import os, sys
import warnings
# from memory_profiler import profile
import gc 


warnings.filterwarnings('ignore') 
seed = 2000
torch.manual_seed(seed)
np.random.seed(seed)


def do_CLAHE(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clip_val = lab[:, :, 0].size / 256 * (1 + 3/100*(3-1))
    clahe_operator = cv2.createCLAHE(clipLimit=clip_val, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe_operator.apply(lab[:, :, 0])
    clahe_img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return clahe_img


class Custom_dataset(Dataset):
    def __init__(self, resize_shape:Optional[Union[int, tuple]]=None, clahe_bool:bool=False, balancing:bool=False):
        self.resize_shape = resize_shape if isinstance(resize_shape, tuple) else (resize_shape, resize_shape)
        self.clahe_bool = clahe_bool
        if sys.platform == 'darwin':
            self.img_dir = r'/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/Dataset/Mix_images'
            self.positive_dir = os.path.join(self.img_dir, 'positive')
            self.negative_dir = os.path.join(self.img_dir, 'negative')
        elif sys.platform == 'win32':
            self.img_dir = r'D:\Aj_Aof_Work\OCT_Disease\DATASET\Custom_dataset'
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
    

class Custom_dataset_dl(Dataset):
    def __init__(self, stage:str='train', transform=None):
        if transform:
            self.transform = transform
        else:
            self.transform = v2.Compose([
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
            ])
        if sys.platform == 'darwin':
            self.img_dir = r'/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/Dataset/Mix_images'
            self.positive_dir = os.path.join(self.img_dir, 'positive')
            self.negative_dir = os.path.join(self.img_dir, 'negative')
        elif sys.platform == 'win32':
            self.img_dir = r'D:\Aj_Aof_Work\OCT_Disease\DATASET\Custom_dataset'
            self.positive_dir = os.path.join(self.img_dir, 'positive')
            self.negative_dir = os.path.join(self.img_dir, 'negative')
        else:
            print('There is not the other OS support')
            sys.exit()

        # self.positive_img_name_lst = [os.path.join(self.positive_dir, img_name) for img_name in os.listdir(self.positive_dir) if img_name.endswith(('.png', '.jpg', '.jpeg', '.tif'))]
        # self.negative_img_name_lst  = [os.path.join(self.negative_dir, img_name) for img_name in os.listdir(self.negative_dir) if img_name.endswith(('.png', '.jpg', '.jpeg', '.tif'))]

        if stage == 'train':
            self.label_df = pd.read_csv(os.path.join(self.img_dir, 'label', 'train.csv'))
        elif stage == 'val':
            self.label_df = pd.read_csv(os.path.join(self.img_dir, 'label', 'val.csv'))
        elif stage == 'test':
            self.label_df = pd.read_csv(os.path.join(self.img_dir, 'label', 'test.csv'))

    def get_labels(self):
        return self.label_df['label'].to_list()

    def __len__(self):
        return len(self.label_df)
    
    def __getitem__(self, idx:int):
        label = self.label_df['label'][idx]
        if label == 0:
            img_dir = os.path.join(self.negative_dir, self.label_df['image'][idx])
        else:
            img_dir = os.path.join(self.positive_dir, self.label_df['image'][idx])
        img = Image.open(img_dir)

        img = self.transform(img)

        return {'image':img, 'label':label}