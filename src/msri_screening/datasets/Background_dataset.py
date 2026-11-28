import cv2
import numpy as np
import skimage.filters as skf

from tqdm import tqdm
from torch.utils.data import Dataset
from torchvision.transforms import v2

from ._utils import do_CLAHE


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
        for _ in tqdm(range(self.num_generate), desc="Background generating:"):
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

    def __len__(self):
        return len(self.gen_dataset)

    def __getitem__(self, idx):
        return self.gen_dataset[idx]
