from typing import Optional
import os
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import auc
from joblib import Parallel, delayed
from tqdm import tqdm

from msri_screening.models import GeneralDetection
from msri_screening.metrics import bb_intersection_over_union, make_PR_curve
from ._utils import create_bbox


# def evaluation_scan_positive_score(ocular_info, num_eval:int=10, start_lst:int=0):
#     '''
#     Agruments:
#         - ocular_info [dict]: the ocular structure information, containing {'OD or M': {'dataset', 'template'}}
#     '''
#     ocular_prob = {}
#     for ocular_name in ocular_info.keys():
#         prob_val = []
#         iou_val = []
#         gt_pos_val = []
#         pred_pos_val = []
#         dataset = ocular_info[ocular_name]['dataset']
#         template = ocular_info[ocular_name]['template']
#         detection = GeneralDetection()
#         if num_eval < 0:
#             num_eval = len(dataset)
#         for idx in tqdm(range(num_eval), desc=f'[{ocular_name}] Evaluate template on positive'):
#             img, [pos] = dataset[idx + start_lst]
#             x = {'image': img, 'template': template}
#             pred = detection(x)
#             gt_bbox = create_bbox(pos, (template.shape[1], template.shape[0]))
#             pred_bbox = pred['bbox']
#             iou = bb_intersection_over_union(gt_bbox, pred_bbox)
#             iou_val.append(iou)
#             prob_val.append(pred['conf'])
#             gt_pos_val.append(pos)
#             pred_pos_val.append(pred['pos'])
#         gt_pos_val = np.array(gt_pos_val)
#         pred_pos_val = np.array(pred_pos_val)
#         ocular_prob[ocular_name] = {'prob':np.array(prob_val), 'iou':np.array(iou_val),
#                                     'gt_x': gt_pos_val[:, 0], 'gt_y': gt_pos_val[:, 1],
#                                     'pred_x': pred_pos_val[:, 0], 'pred_y': pred_pos_val[:, 1]}
#     return ocular_prob


# def evaluation_scan_backgorund_score(ocular_info, num_eval:int=10, start_lst:int=0):
#     '''
#     Agruments:
#         - ocular_info [dict]: the ocular structure information, containing {'OD or M': {'dataset', 'template'}}
#     '''
#     ocular_prob = {}
#     for ocular_name in ocular_info.keys():
#         prob_val = []
#         background_dataset = ocular_info[ocular_name]['dataset']
#         template = ocular_info[ocular_name]['template']
#         detection = GeneralDetection()
#         if num_eval < 0:
#             num_eval = len(background_dataset)
#         for idx in tqdm(range(num_eval), desc=f'[{ocular_name}] Evaluate template on background'):
#             img  = background_dataset[idx + start_lst]
#             x = {'image': img, 'template': template}
#             pred = detection(x)
#             prob_val.append(pred['conf'])
#         ocular_prob[ocular_name] = {'prob':np.array(prob_val)}
#     return ocular_prob

# def _evaluate_template_performance(dataset, background_dataset, template, iou_threshold=0.5):
#     ocular_name = dataset.return_type.upper()
#     ocular_info = {ocular_name: {'dataset': dataset, 'template': template}}
#     positive_prob = evaluation_scan_positive_score(ocular_info, num_eval=-1)
#     background_info = {ocular_name: {'dataset': background_dataset, 'template': template}}
#     negative_prob = evaluation_scan_backgorund_score(background_info, num_eval=-1)
#     PR = make_PR_curve(positive_prob, negative_prob, num=100, iou_threshold=iou_threshold, raw_PR=False)
#     x = PR[ocular_name]['recall']
#     y = PR[ocular_name]['precision']
#     ap = auc(x, y)

#     return ap


# def evaluate_template_performance(dataset, background_dataset, templates=None, template_dir:Optional[str]=None, iou_threshold=0.5, return_df:bool=True):
#     if templates is None:
#         template_name_lst = [os.path.join(template_dir, name) for name in os.listdir(template_dir) if name.endswith(('.png', '.jpeg', '.jpg', '.tiff'))]
#         templates = [cv2.cvtColor(cv2.imread(a_name), cv2.COLOR_BGR2RGB) for a_name in template_name_lst]
#     ocular_name = dataset.return_type.upper()
#     ap_score_lst = []
#     for a_template in tqdm(templates, desc=f'[{ocular_name}] Evaluate template performance'):
#         ap_score = _evaluate_template_performance(dataset, background_dataset, a_template, iou_threshold)
#         ap_score_lst.append(ap_score)

#     if return_df:
#         df = pd.DataFrame({f'AP@{iou_threshold}': ap_score_lst})
#         return df
#     else:
#         return ap_score_lst


def evaluation_scan_positive_score(ocular_info, num_eval: int = 10, start_lst: int = 0):
    ocular_prob = {}
    for ocular_name, info in ocular_info.items():
        dataset, template = info["dataset"], info["template"]
        detection = GeneralDetection()
        if num_eval < 0:
            num_eval = len(dataset)

        def process(idx):
            img, [pos] = dataset[idx + start_lst]
            pred = detection({"image": img, "template": template})
            gt_bbox = create_bbox(pos, template.shape[1::-1])
            return (
                pred["conf"],
                bb_intersection_over_union(gt_bbox, pred["bbox"]),
                pos,
                pred["pos"],
            )

        results = Parallel(n_jobs=-1)(
            delayed(process)(idx) for idx in tqdm(range(num_eval), desc=f'[{ocular_name}] Evaluate template on positive')
        )
        prob_val, iou_val, gt_pos_val, pred_pos_val = zip(*results)
        gt_pos_val = np.array(gt_pos_val)
        pred_pos_val = np.array(pred_pos_val)
        ocular_prob[ocular_name] = {
            "prob": np.array(prob_val),
            "iou": np.array(iou_val),
            "gt_x": gt_pos_val[:, 0],
            "gt_y": gt_pos_val[:, 1],
            "pred_x": pred_pos_val[:, 0],
            "pred_y": pred_pos_val[:, 1],
        }
    return ocular_prob


def evaluation_scan_backgorund_score(
    ocular_info, num_eval: int = 10, start_lst: int = 0
):
    ocular_prob = {}
    for ocular_name, info in ocular_info.items():
        dataset, template = info["dataset"], info["template"]
        detection = GeneralDetection()
        if num_eval < 0:
            num_eval = len(dataset)

        def process(idx):
            return detection({"image": dataset[idx + start_lst], "template": template})[
                "conf"
            ]

        prob_val = Parallel(n_jobs=-1)(
            delayed(process)(idx) for idx in tqdm(range(num_eval), desc=f'[{ocular_name}] Evaluate template on background')
        )
        ocular_prob[ocular_name] = {"prob": np.array(prob_val)}
    return ocular_prob


def _evaluate_template_performance(
    dataset, background_dataset, template, iou_threshold=0.5
):
    ocular_name = dataset.return_type.upper()
    positive_prob = evaluation_scan_positive_score(
        {ocular_name: {"dataset": dataset, "template": template}}, num_eval=-1
    )
    negative_prob = evaluation_scan_backgorund_score(
        {ocular_name: {"dataset": background_dataset, "template": template}},
        num_eval=-1,
    )
    PR = make_PR_curve(
        positive_prob, negative_prob, num=100, iou_threshold=iou_threshold, raw_PR=False
    )
    return auc(PR[ocular_name]["recall"], PR[ocular_name]["precision"])


def evaluate_template_performance(
    dataset,
    background_dataset,
    templates=None,
    template_dir: Optional[str] = None,
    iou_threshold=0.5,
    return_df: bool = True,
):
    if templates is None:
        template_files = [
            os.path.join(template_dir, name)
            for name in os.listdir(template_dir)
            if name.lower().endswith(("png", "jpeg", "jpg", "tiff"))
        ]
        templates = [
            cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in template_files
        ]
    ocular_name = dataset.return_type.upper()
    ap_score_lst = [
        _evaluate_template_performance(dataset, background_dataset, tmpl, iou_threshold)
        for tmpl in tqdm(
            templates, desc=f"[{ocular_name}] Evaluate template performance"
        )
    ]
    
    return (
        pd.DataFrame({f"AP@{iou_threshold}": ap_score_lst})
        if return_df
        else ap_score_lst
    )

