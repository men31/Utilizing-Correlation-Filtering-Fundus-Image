from typing import Union, Optional
from itertools import permutations, product
from tqdm import tqdm
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2

import os, sys
import random

from msri_screening.datasets import Background_dataset
from ._evaluations import evaluate_template_performance
from msri_screening.visualization import plot_heatmap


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
        self.size_lst = list(
            product(
                np.arange(self.min_size, self.max_size, self.step_size),
                np.arange(self.min_size, self.max_size, self.step_size),
            )
        )
        self.num_sampling = np.arange(min_sample, max_sample, step_sample)

    def grid_create(self, dataset):
        completed_idx = []
        working_idx = np.arange(0, len(dataset))
        template_stock = {}
        template_num = 0
        pbar = tqdm(
            total=len(self.size_lst) * len(self.num_sampling), desc="Template Creation"
        )
        for a_size in self.size_lst:
            for a_sampling in self.num_sampling:

                acc_template = 0
                sampling_count = 0
                while sampling_count < a_sampling:
                    while True:
                        num = random.choice(working_idx)
                        if num not in completed_idx:
                            completed_idx.append(num)
                            break
                    img, pos = dataset[num]
                    try:
                        a_template = create_template(img.copy(), pos[0], a_size)
                        acc_template = acc_template + a_template / 255.0
                        sampling_count += 1
                    except Exception as e:
                        print(f"Error creating template for index {num}: {e}")
                        continue
                    # if type(acc_template) is not int:
                    #     print(num, acc_template.shape, a_template.shape)
                acc_template /= a_sampling
                acc_template = (acc_template * 255).astype(np.uint8)
                template_stock[template_num] = {
                    "size": a_size,
                    "sampling": a_sampling,
                    "template": acc_template,
                }
                template_num += 1
                pbar.update(1)
                pbar.set_postfix(
                    size=a_size,
                    sampling=a_sampling,
                    template_num=template_num,
                )
        pbar.close()

        return template_stock

    def __call__(self, dataset: Dataset, template_dir: Optional[str] = None, iou_threshold:float=0.5, plot_results:bool=False):
        # Create the template directory if it doesn't exist
        if template_dir is None:
            template_dir = os.path.join(os.path.dirname(__file__), "Optimal_templates")
            if not os.path.exists(template_dir):
                os.makedirs(template_dir)
        else:
            if not os.path.exists(template_dir):
                os.makedirs(template_dir)

        # Create the template
        template_stock = self.grid_create(dataset)

        # Initialize the evaluation score
        templates = []
        size_lst, sampling_lst, template_num_lst = [], [], []
        for template_num, template_info in template_stock.items():
            size_lst.append(template_info["size"])
            sampling_lst.append(template_info["sampling"])
            templates.append(template_info["template"])
            template_num_lst.append(template_num)

        # Evaluate the template
        background_dataset = Background_dataset(dataset, num_generate=-1)
        ap_score_lst = evaluate_template_performance(
            dataset,
            background_dataset,
            templates=templates,
            iou_threshold=iou_threshold,
            return_df=False,
        )

        evaluate_df = pd.DataFrame({
            "template_num": template_num_lst,
            "size": size_lst,
            "sampling": sampling_lst,
            f"AP@{iou_threshold}": ap_score_lst,
        })

        # Determine the best template
        best_template_idx = evaluate_df.sort_values(f"AP@{iou_threshold}", ascending=False)["template_num"].values[0]
        best_template_info = template_stock[best_template_idx]
        best_size = best_template_info["size"]
        best_sampling = best_template_info["sampling"]
        best_template = best_template_info["template"]
        best_template = cv2.cvtColor(best_template, cv2.COLOR_RGB2BGR)

        # Save the template and information
        cv2.imwrite(os.path.join(template_dir, f'{dataset.return_type}_size_{best_size}_sampling_{best_sampling}.png'), best_template)
        evaluate_df.to_csv(os.path.join(template_dir, f'{dataset.return_type}_size_{best_size}_sampling_{best_sampling}.csv'), index=False)
        
        # Plot the results
        if plot_results:
            plt.figure()
            plt.imshow(best_template[:, :, ::-1])
            plt.title(f'Num sampling: {best_sampling}, Size: {best_size}, AP@{iou_threshold}: {evaluate_df[f"AP@{iou_threshold}"].values[0]:.3f}')
            plt.show()

        plot_df = evaluate_df.copy()[["size", "sampling", f"AP@{iou_threshold}"]]
        plot_heatmap(plot_df, save_path=template_dir)
        


def create_template(img: np.ndarray, pos: Union[tuple, list], size: Union[tuple, list]):
    template_top_left = (int(pos[0] - size[0] // 2), int(pos[1] - size[1] // 2))
    template_bottom_right = (int(pos[0] + size[0] // 2), int(pos[1] + size[1] // 2))
    a_template = img[
        template_top_left[1] : template_bottom_right[1],
        template_top_left[0] : template_bottom_right[0],
    ].copy()
    return a_template
