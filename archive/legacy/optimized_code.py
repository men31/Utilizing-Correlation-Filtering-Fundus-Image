from typing import Union, Optional
from itertools import product
from tqdm import tqdm
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import os
import random
from sklearn.metrics import auc
from joblib import Parallel, delayed

from msri_screening.models import GeneralDetection
from msri_screening.metrics import bb_intersection_over_union, make_PR_curve
from msri_screening.template_creation._utils import create_bbox
from msri_screening.datasets import Background_dataset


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
            delayed(process)(idx) for idx in tqdm(range(num_eval))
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
            delayed(process)(idx) for idx in tqdm(range(num_eval))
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


class TemplateCreationGridSearch:
    def __init__(
        self,
        min_size: int = 100,
        max_size: int = 450,
        step_size: int = 50,
        min_sample: int = 5,
        max_sample: int = 55,
        step_sample: int = 5,
    ):
        """
        Args:
            dataset: Dataset to sample and it has to return the image and the position of OD and Macular in format of (img, (pos)).
            min_size: Minimum size of the template.
            max_size: Maximum size of the template.
        """
        self.min_size = min_size
        self.max_size = max_size
        self.step_size = step_size
        self.min_sample = min_sample
        self.max_sample = max_sample
        self.step_sample = step_sample
        self.num_sampling = np.arange(
            self.min_sample, self.max_sample, self.step_sample
        )
        self.size_lst = list(
            product(np.arange(self.min_size, self.max_size, self.step_size), repeat=2)
        )

    def grid_create(self, dataset):
        template_stock = {}
        used_idx = set()
        pbar = tqdm(
            total=len(self.size_lst) * len(self.num_sampling), desc="Template Creation"
        )
        for a_size in self.size_lst:
            for a_sampling in self.num_sampling:
                acc_template = None
                count = 0
                while count < a_sampling:
                    num = random.choice(
                        [i for i in range(len(dataset)) if i not in used_idx]
                    )
                    used_idx.add(num)
                    img, pos = dataset[num]
                    try:
                        tmpl = create_template(img.copy(), pos[0], a_size)
                        acc_template = (
                            tmpl / 255.0
                            if acc_template is None
                            else acc_template + tmpl / 255.0
                        )
                        count += 1
                    except Exception as e:
                        print(f"Error creating template for index {num}: {e}")
                acc_template = (acc_template / a_sampling * 255).astype(np.uint8)
                template_stock[len(template_stock)] = {
                    "size": a_size,
                    "sampling": a_sampling,
                    "template": acc_template,
                }
                pbar.update(1)
                pbar.set_postfix(
                    size=a_size, sampling=a_sampling, total=len(template_stock)
                )
        pbar.close()
        return template_stock

    def __call__(
        self,
        dataset: Dataset,
        template_dir: Optional[str] = None,
        iou_threshold: float = 0.5,
    ):
        template_dir = template_dir or os.path.join(
            os.path.dirname(__file__), "Optimal_templates"
        )
        os.makedirs(template_dir, exist_ok=True)

        template_stock = self.grid_create(dataset)
        background_dataset = Background_dataset(dataset, num_generate=-1)
        templates = [info["template"] for info in template_stock.values()]
        ap_scores = evaluate_template_performance(
            dataset, background_dataset, templates, iou_threshold, return_df=False
        )

        results_df = pd.DataFrame(
            {
                "template_num": list(template_stock.keys()),
                "size": [info["size"] for info in template_stock.values()],
                "sampling": [info["sampling"] for info in template_stock.values()],
                f"AP@{iou_threshold}": ap_scores,
            }
        )

        best_idx = results_df.sort_values(f"AP@{iou_threshold}").iloc[0]["template_num"]
        best_template_info = template_stock[best_idx]
        best_template = cv2.cvtColor(best_template_info["template"], cv2.COLOR_RGB2BGR)
        plt.imshow(best_template[:, :, ::-1])
        plt.title(
            f"Num sampling: {best_template_info['sampling']}, Size: {best_template_info['size']}, AP@{iou_threshold}: {results_df.loc[results_df['template_num'] == best_idx, f'AP@{iou_threshold}'].values[0]:.3f}"
        )
        plt.show()

        filename_base = f"{dataset.return_type}_size_{best_template_info['size']}_sampling_{best_template_info['sampling']}"
        cv2.imwrite(
            os.path.join(template_dir, f"{filename_base}.png"),
            best_template[:, :, ::-1],
        )
        results_df.to_csv(
            os.path.join(template_dir, f"{filename_base}.csv"), index=False
        )


def create_template(img: np.ndarray, pos: Union[tuple, list], size: Union[tuple, list]):
    x0, y0 = int(pos[0] - size[0] // 2), int(pos[1] - size[1] // 2)
    x1, y1 = x0 + size[0], y0 + size[1]
    return img[y0:y1, x0:x1].copy()
