import os, sys
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image
from tqdm import tqdm
import seaborn as sns
from sklearn.metrics import (
    precision_recall_curve,
    auc,
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)

from IDRiD_dataset import IDRiD_dataset, Background_dataset
from Custom_dataset import Custom_dataset

# from model import OD_Macula_detection
# from model_2 import *
# from utils.metrics import *

from msri_screening import rulebase_screening

# if sys.platform == "darwin":
#     print("[+] MacOS")
#     pred_dir = r"/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/IDRiD_ocular_detection/Prediction_results"
#     result_dir = r"/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/IDRiD_ocular_detection/Results"
#     fig_dir = r"/Users/namtipyass/Downloads/Pee/AjAof_works/Thesis/4_Results"
# elif sys.platform == "win32":
#     print("[+] Window")
#     pred_dir = r"D:\Aj_Aof_Work\OCT_Disease\raw_image_scanning_2\DR_Template_matching_4_IDRIDdataset\IDRiD_ocular_detection\Prediction_results"
#     result_dir = r"D:\Aj_Aof_Work\OCT_Disease\raw_image_scanning_2\DR_Template_matching_4_IDRIDdataset\IDRiD_ocular_detection\Results"
# else:
#     print("[-] NOT FOUND THIS OPERATION NAME:", sys.platform)


def main():
    standard_size = (1280, 1280)
    dataset = Custom_dataset(resize_shape=standard_size, balancing=False)
    actual_lst = dataset.label
    actual_arr = np.array(actual_lst)

    plt.rcParams["font.size"] = 20
    opti_template = cv2.cvtColor(
        cv2.imread(r"./Optimal_templates/od_200_300_sampling_20.png"), cv2.COLOR_BGR2RGB
    )
    m_template = cv2.cvtColor(
        cv2.imread(r"./Optimal_templates/m_200_200_sampling_35.png"), cv2.COLOR_BGR2RGB
    )
    template = {"OD": opti_template, "M": m_template}

    gt_lst = []
    pred_lst = []
    for idx in tqdm(range(len(dataset)), desc="Computing:"):
        img, label = dataset[idx]
        pred = rulebase_screening(img, template)
        pred_lst.append(pred)
        gt_lst.append(label)

    print("Prediction result")
    print(classification_report(gt_lst, pred_lst))
    print("Precision score:", precision_score(gt_lst, pred_lst, average="binary"))
    print("Recall score:", recall_score(gt_lst, pred_lst, average="binary"))
    print("F1 binary score:", f1_score(gt_lst, pred_lst, average="binary"))


if __name__ == "__main__":
    main()
