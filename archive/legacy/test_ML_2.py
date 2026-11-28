from typing import List, Dict, Tuple, Iterable, Union
import os, sys
import pickle

import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# from sklearn.metrics import precision_recall_curve, auc, accuracy_score, f1_score, classification_report, confusion_matrix

# from IDRiD_dataset import IDRiD_dataset, Background_dataset
# from Custom_dataset import Custom_dataset
from msri_screening.datasets import Custom_dataset, Hospital_dataset

from msri_screening.ML import (
    feature_extraction,
    build_gbm_pipelines,
    build_sklearn_pipelines,
    train_evaluate_models,
)

import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)


def suggestion_folder_name(curr_name: str, count: int = 1) -> str:
    new_name = f"{curr_name}_{count}"
    if os.path.exists(new_name):
        count += 1
        return suggestion_folder_name(curr_name, count)
    else:
        return new_name


# if sys.platform == "darwin":
#     print("[+] MacOS")
#     # pred_dir = r'/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/IDRiD_ocular_detection/Prediction_results'
#     # result_dir = r'/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/IDRiD_ocular_detection/Results'
#     # fig_dir = r'/Users/namtipyass/Downloads/Pee/AjAof_works/Thesis/4_Results'
#     result_dir = "ML_on_screening"
#     result_dir = suggestion_folder_name(result_dir)
#     os.makedirs(result_dir, exist_ok=True)
# elif sys.platform == "win32":
#     print("[+] Window")
#     pred_dir = r"D:\Aj_Aof_Work\OCT_Disease\raw_image_scanning_2\DR_Template_matching_4_IDRIDdataset\IDRiD_ocular_detection\Prediction_results"
#     result_dir = r"D:\Aj_Aof_Work\OCT_Disease\raw_image_scanning_2\DR_Template_matching_4_IDRIDdataset\IDRiD_ocular_detection\Results"
# else:
#     print("[-] NOT FOUND THIS OPERATION NAME:", sys.platform)
result_dir = "ML_on_screening"
result_dir = suggestion_folder_name(result_dir)
os.makedirs(result_dir, exist_ok=True)


def main():
    standard_size = (1280, 1280)
    # data_dir = r"/Users/namtipyass/Downloads/Pee/AjAof_works/Fovea_OD_detection/Dataset/Hospital_2_dataset"
    # dataset = Hospital_dataset(img_dir=data_dir, resize_shape=standard_size, balancing=False)
    dataset = Custom_dataset(resize_shape=standard_size, balancing=False)
    actual_lst = dataset.label
    # actual_arr = np.array(actual_lst)

    # plt.rcParams['font.size'] = 20
    opti_template = cv2.cvtColor(
        cv2.imread(r"./Optimal_templates/od_200_300_sampling_20.png"), cv2.COLOR_BGR2RGB
    )
    m_template = cv2.cvtColor(
        cv2.imread(r"./Optimal_templates/m_200_200_sampling_35.png"), cv2.COLOR_BGR2RGB
    )
    template = {"OD": opti_template, "M": m_template}

    # Load X and y
    X, y = [], []
    for idx in tqdm(range(len(dataset)), desc="Get X and y:"):
        img, label = dataset[idx]
        X.append(img)
        y.append(label)
    X = np.array(X)
    y = np.array(y)

    # Feature extraction
    X = feature_extraction(X, template, roi=True, n_jobs=-1)
    print(X.head())

    report_str = " "
    report_lst = []
    report_keys = ["Model", "Test Size", "CV F1", "Test F1"]
    for test_size in np.linspace(0.1, 0.9, 9):
        # for test_size in [0.1, 0.2]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )

        pipeline = build_sklearn_pipelines(random_state=42)
        # pipeline = build_gbm_pipelines(random_state=42)
        pipeline.update(build_gbm_pipelines(random_state=42))
        results_dict, best_model_result = train_evaluate_models(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            pipeline=pipeline,
        )

        print("\n===== Summary =====")
        print(f"  Test size: {test_size}")
        report_str += "\n===== Summary ====="
        report_str += f"\n  Test size: {test_size}"
        for name, res in results_dict.items():
            print(f"\n{name}")
            print(f"  CV  F1 : {res.cv_f1:.3f}")
            print(f"  Test F1: {res.test_f1:.3f}")
            print(f"  Params : {res.best_params}")
            report_str += f"\n{name}"
            report_str += f"\n  CV  F1 : {res.cv_f1:.3f}"
            report_str += f"\n  Test F1: {res.test_f1:.3f}"
            report_str += f"\n  Params : {res.best_params} \n"
            report_str += "----------------" * 15
            report_lst.append([name, test_size, res.cv_f1, res.test_f1])

        print("\n===== Best Overall (by CV F1) =====")
        print(best_model_result.best_estimator)
        print("Optimal hyper‑parameters:", best_model_result.best_params)

        report_str += "\n===== Best Overall (by CV F1) ====="
        report_str += f"\n{best_model_result.best_estimator}"
        report_str += f"\nOptimal hyper‑parameters: {best_model_result.best_params}\n"
        report_str += "=================" * 15

        print("=================" * 15)

        # Save the variables result_dict and best_model_result to a pickle file
        with open(
            os.path.join(result_dir, f"model_results_test_{test_size}.pkl"), "wb"
        ) as file:
            pickle.dump(
                {"result_dict": results_dict, "best_model_result": best_model_result},
                file,
            )

        # Save the report string to a text file
        with open(
            os.path.join(result_dir, f"model_report_test_{test_size}.txt"), "w"
        ) as file:
            file.write(report_str)

    # Save the report as a CSV file
    report_df = pd.DataFrame(report_lst, columns=report_keys)
    report_df.to_csv(
        os.path.join(result_dir, "model_performance_report.csv"), index=False
    )

    # Save the report string to a text file
    with open(os.path.join(result_dir, "overall_report.txt"), "w") as file:
        file.write(report_str)


if __name__ == "__main__":
    main()
