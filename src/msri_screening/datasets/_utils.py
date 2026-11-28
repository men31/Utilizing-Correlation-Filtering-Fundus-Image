import cv2
import numpy as np
import skimage.filters as skf
from torchvision.transforms import v2


def do_CLAHE(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clip_val = lab[:, :, 0].size / 256 * (1 + 3 / 100 * (3 - 1))
    clahe_operator = cv2.createCLAHE(clipLimit=clip_val, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe_operator.apply(lab[:, :, 0])
    clahe_img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return clahe_img


def make_background(img, pos, pos_shape: tuple = (350, 350), clahe_bool: bool = False):
    transforms = v2.Compose(
        [v2.ToPILImage(), v2.RandomResizedCrop(size=img.shape[:2], scale=(0.2, 0.8))]
    )
    new_img = img.copy()
    thresh = skf.threshold_isodata(cv2.cvtColor(new_img, cv2.COLOR_RGB2GRAY))
    mean_val = [
        new_img[:, :, idx][new_img[:, :, idx] >= thresh].mean()
        for idx in range(new_img.shape[2])
    ]
    for pos_idx in range(len(pos)):
        new_img[
            pos[pos_idx][1] - pos_shape[0] // 2 : pos[pos_idx][1] + pos_shape[0] // 2,
            pos[pos_idx][0] - pos_shape[1] // 2 : pos[pos_idx][0] + pos_shape[1] // 2,
        ] = mean_val
    gen_img = transforms(new_img)
    gen_img = np.array(gen_img)
    if clahe_bool:
        gen_img = do_CLAHE(gen_img)

    return gen_img
