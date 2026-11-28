import numpy as np
import pandas as pd
from PIL import Image
import skimage.filters as skf
from torch.utils.data import Dataset
from torchvision.transforms import v2
import torch
import cv2

# from typing import Any
from tqdm import tqdm
import os, sys
import warnings
# from memory_profiler import profile
import gc 

warnings.filterwarnings('ignore') 
seed = 2000
torch.manual_seed(seed)
np.random.seed(seed)


# @profile
# def func(num, dataset):
#     for idx in range(num):
#         img, pos = dataset[idx]
#         print('PID:', os.getpid())

# @profile
# def func_1(num, dataset):
#     for idx in range(num):
#         img, pos = dataset[0]

def do_CLAHE(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clip_val = lab[:, :, 0].size / 256 * (1 + 3/100*(3-1))
    clahe_operator = cv2.createCLAHE(clipLimit=clip_val, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe_operator.apply(lab[:, :, 0])
    clahe_img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return clahe_img

def make_background(img, pos, pos_shape:tuple=(350, 350), clahe_bool:bool=False):
    transforms = v2.Compose([
            v2.ToPILImage(),
            v2.RandomResizedCrop(size=img.shape[:2], scale=(0.2, 0.8))
        ])
    new_img = img.copy()
    thresh = skf.threshold_isodata(cv2.cvtColor(new_img, cv2.COLOR_RGB2GRAY))
    mean_val = [new_img[:, :, idx][new_img[:, :, idx] >= thresh].mean() for idx in range(new_img.shape[2])]
    for pos_idx in range(len(pos)):
        new_img[pos[pos_idx][1]-pos_shape[0]//2:pos[pos_idx][1]+pos_shape[0]//2, pos[pos_idx][0]-pos_shape[1]//2:pos[pos_idx][0]+pos_shape[1]//2] = mean_val    
    gen_img = transforms(new_img)
    gen_img = np.array(gen_img)
    if clahe_bool:
        gen_img = do_CLAHE(gen_img)

    return gen_img


class IDRiD_dataset(Dataset):
    def __init__(self, train:bool=True, resize_shape=None, return_type:str='both', clahe_bool:bool=False):
        '''
        Arguments:
            - train [bool]: True if return traing set, False if return testing set
            - resize_shape [(int, int), [int, int]]: the size of desired image, which is (x, y)
            - return_type [str]: choice to return wanted ocular part {'od': optic disk, 'm': macula, 'both'}. Defualt is 'both'

        Returns:
            - img [np.array]: image of selected index
            - position [tuple]: the ocular structure {'od': (od_x, od_y), 'm': (m_x, m_y), 'both': (od, m)}
        '''
        self.train = train
        self.resize_shape = resize_shape
        self.return_type = return_type
        self.clahe_bool = clahe_bool
        if train:
            # Triaining mode
            if sys.platform == 'win32':
                self.img_dir = r'D:\Aj_Aof_Work\OCT_Disease\DATASET\C. Localization\1. Original Images\a. Training Set'
                od_pos_dir = r'D:\Aj_Aof_Work\OCT_Disease\DATASET\C. Localization\2. Groundtruths\1. Optic Disc Center Location\a. IDRiD_OD_Center_Training Set_Markups.csv'
                m_pos_dir = r'D:\Aj_Aof_Work\OCT_Disease\DATASET\C. Localization\2. Groundtruths\2. Fovea Center Location\IDRiD_Fovea_Center_Training Set_Markups.csv'
            elif sys.platform == 'darwin':
                self.img_dir = r'/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/Dataset/C. Localization/1. Original Images/a. Training Set'
                od_pos_dir = r'/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/Dataset/C. Localization/2. Groundtruths/1. Optic Disc Center Location/a. IDRiD_OD_Center_Training Set_Markups.csv'
                m_pos_dir = r'/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/Dataset/C. Localization/2. Groundtruths/2. Fovea Center Location/IDRiD_Fovea_Center_Training Set_Markups.csv'
            else:
                print('[-]  NOT FOUND THE PLATFORM NAME:', sys.platform)
            
            self.img_name_lst = sorted([name for name in os.listdir(self.img_dir) if name.endswith(('png', 'jpeg', 'jpg', 'tif'))], key=lambda x: int(x.split('.')[0].split('_')[1]))
            # Macula and optic disc location
            self.od_pos_df = pd.read_csv(od_pos_dir).dropna(subset=['X - Coordinate', 'Y - Coordinate']).dropna(axis=1)
            self.m_pos_df = pd.read_csv(m_pos_dir).dropna(subset=['X - Coordinate', 'Y - Coordinate']).dropna(axis=1)
        else:
            if sys.platform == 'win32':
                self.img_dir = r'D:\Aj_Aof_Work\OCT_Disease\DATASET\C. Localization\1. Original Images\b. Testing Set'
                od_pos_dir = r'D:\Aj_Aof_Work\OCT_Disease\DATASET\C. Localization\2. Groundtruths\1. Optic Disc Center Location\b. IDRiD_OD_Center_Testing Set_Markups.csv'
                m_pos_dir = r'D:\Aj_Aof_Work\OCT_Disease\DATASET\C. Localization\2. Groundtruths\2. Fovea Center Location\IDRiD_Fovea_Center_Testing Set_Markups.csv'
            elif sys.platform == 'darwin':
                self.img_dir = r'/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/Dataset/C. Localization/1. Original Images/b. Testing Set'
                od_pos_dir = r'/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/Dataset/C. Localization/2. Groundtruths/1. Optic Disc Center Location/b. IDRiD_OD_Center_Testing Set_Markups.csv'
                m_pos_dir = r'/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/Dataset/C. Localization/2. Groundtruths/2. Fovea Center Location/IDRiD_Fovea_Center_Testing Set_Markups.csv'
            else:
                print('[-]  NOT FOUND THE PLATFORM NAME:', sys.platform)
            
            self.img_name_lst = sorted([name for name in os.listdir(self.img_dir) if name.endswith(('png', 'jpeg', 'jpg', 'tif'))], key=lambda x: int(x.split('.')[0].split('_')[1]))
            # Macula and optic disc location
            self.od_pos_df = pd.read_csv(od_pos_dir).dropna(subset=['X - Coordinate', 'Y - Coordinate']).dropna(axis=1)
            self.m_pos_df = pd.read_csv(m_pos_dir).dropna(subset=['X - Coordinate', 'Y - Coordinate']).dropna(axis=1)

        self.a_img = None
        self.ratio = [1, 1]

    @property
    def curr_shape(self):
        if self.resize_shape:
            return self.resize_shape
        else:
            if self.a_img is None:
                self.a_img = Image.open(os.path.join(self.img_dir, self.img_name_lst[0]))
            return self.a_img.size
            
    def __len__(self):
        return len(self.img_name_lst)
    
    # @profile
    def __getitem__(self, idx:int):
        '''
        Arguments:
            - idx [int]: the index of desired image
        
        Returns:
            - img [np.array]: image of selected index
            - position [list(tuple)]: the ocular structure {'od': [(od_x, od_y)], 'm': [(m_x, m_y)], 'both': [(od_x, od_y), (m_x, m_y)]}
        '''
        if self.train:
            curr_name = self.img_name_lst[idx].split('.')[0]
            curr_od_row = self.od_pos_df[self.od_pos_df['Image No'] == curr_name]
            od_x, od_y = int(curr_od_row['X - Coordinate'].values[0]), int(curr_od_row['Y - Coordinate'].values[0])
            curr_m_row = self.m_pos_df[self.m_pos_df['Image No'] == curr_name]
            m_x, m_y = int(curr_m_row['X - Coordinate'].values[0]), int(curr_m_row['Y - Coordinate'].values[0])
            img = Image.open(os.path.join(self.img_dir, self.img_name_lst[idx]))
        else:
            curr_name = self.img_name_lst[idx].split('.')[0]
            curr_od_row = self.od_pos_df[self.od_pos_df['Image No'] == curr_name]
            od_x, od_y = int(curr_od_row['X - Coordinate'].values[0]), int(curr_od_row['Y - Coordinate'].values[0])
            curr_m_row = self.m_pos_df[self.m_pos_df['Image No'] == curr_name]
            m_x, m_y = int(curr_m_row['X - Coordinate'].values[0]), int(curr_m_row['Y - Coordinate'].values[0])
            img = Image.open(os.path.join(self.img_dir, self.img_name_lst[idx]))

        if self.resize_shape:
            img_shape = img.size
            self.ratio[0], self.ratio[1] = self.resize_shape[0] / img_shape[0], self.resize_shape[1] / img_shape[1]
            od_x, od_y = int(od_x * self.resize_shape[0] / img_shape[0]),  int(od_y * self.resize_shape[1] / img_shape[1])
            m_x, m_y = int(m_x * self.resize_shape[0] / img_shape[0]),  int(m_y * self.resize_shape[1] / img_shape[1])
            img = img.resize(self.resize_shape)

        img = np.array(img)
        
        if self.clahe_bool:
            img = do_CLAHE(img)

        if self.return_type == 'both':
            return img, [(od_x, od_y), (m_x, m_y)]
        elif self.return_type == 'od':
            return img, [(od_x, od_y)]
        elif self.return_type == 'm':
            return img, [(m_x, m_y)]
        

class Background_dataset(Dataset):
    # @profile
    def __init__(self, dataset, num_generate:int=-1, pos_shape:tuple=(350, 350), clahe_bool:bool=False, task:str='object'):
        '''
        Arguments:
            - dataset [IDRiD_dataset]: the dataset of IDRiD
            - pos_shape [tuple]: the shape of positive sample (width, height)
            - num_generate [int]: number of sampling data
        '''
        self.dataset = dataset
        self.pos_shape = pos_shape
        self.num_generate = len(self.dataset) if num_generate < 0 else num_generate
        self.transform_img_dict = {}
        self.gen_dataset = []
        transforms = v2.Compose([
            v2.ToPILImage(),
            v2.RandomResizedCrop(size=self.dataset.curr_shape, scale=(0.2, 0.8))
        ])
        for _ in tqdm(range(self.num_generate)):
            # random image
            idx = np.random.randint(0, len(self.dataset), size=1)[0]
            # generate all background image
            if idx not in self.transform_img_dict.keys():
                img, pos = self.dataset[idx]
                new_img = img.copy()
                thresh = skf.threshold_isodata(cv2.cvtColor(new_img, cv2.COLOR_RGB2GRAY))
                mean_val = [new_img[:, :, idx][new_img[:, :, idx] >= thresh].mean() for idx in range(new_img.shape[2])]
                for pos_idx in range(len(pos)):
                    new_img[pos[pos_idx][1]-pos_shape[0]//2:pos[pos_idx][1]+pos_shape[0]//2, pos[pos_idx][0]-pos_shape[1]//2:pos[pos_idx][0]+pos_shape[1]//2] = mean_val
                self.transform_img_dict[idx] = new_img
            else:
                new_img = self.transform_img_dict[idx]
            # Transform image
            gen_img = transforms(new_img)
            gen_img = np.array(gen_img)
            if clahe_bool:
                gen_img = do_CLAHE(gen_img)
            self.gen_dataset.append(gen_img)

        del self.transform_img_dict
        gc.collect()

    def __len__(self):
        return len(self.gen_dataset)

    def __getitem__(self, idx):
        return self.gen_dataset[idx]
    
if __name__ == '__main__':
    # standard_size = (1280, 1280)
    # dataset = IDRiD_dataset(train=True, resize_shape=standard_size)
    # func(20, dataset)
    pass