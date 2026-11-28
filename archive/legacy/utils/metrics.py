import numpy as np
from tqdm import tqdm
from typing import Union, Optional


def approx_integrate(x, y):
    dx = x[:-1] - x[1:]
    dy = y[:-1] + y[1:]

    return np.sum(dx*dy/2) 

# matrices
def bb_intersection_over_union(boxA, boxB):
	# determine the (x, y)-coordinates of the intersection rectangle
	xA = max(boxA[0][0], boxB[0][0])
	yA = max(boxA[0][1], boxB[0][1])
	xB = min(boxA[1][0], boxB[1][0])
	yB = min(boxA[1][1], boxB[1][1])
	# compute the area of intersection rectangle
	interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
	# compute the area of both the prediction and ground-truth
	# rectangles
	boxAArea = (boxA[1][0] - boxA[0][0] + 1) * (boxA[1][1] - boxA[0][1] + 1)
	boxBArea = (boxB[1][0] - boxB[0][0] + 1) * (boxB[1][1] - boxB[0][1] + 1)
	# compute the intersection over union by taking the intersection
	# area and dividing it by the sum of prediction + ground-truth
	# areas - the interesection area
	iou = interArea / (float(boxAArea + boxBArea - interArea) + 1e-9)
	# return the intersection over union value
	return iou

def euclidean_distance(centerA, centerB, ratio=(1, 1)):

	return np.sqrt(((centerA[0] - centerB[0])/ratio[0])**2 + ((centerA[1] - centerB[1])/ratio[1])**2)

def make_confusion_matrix(positive_pred, negative_pred):
    '''
    Arguments:
        - positive_pred [np.array]: the prediction of ocular structure detection {1: ocular_detectable, 0:background}
        - negative_pred [np.array]: the prediction of background detection {1: background, 0: detectable}
    
    Return:
        -confusion_matrix_dict [dict]: the confusion matrix, containing {TP, FN, TN, FP}
    '''
    TP = positive_pred.sum()
    FN = len(positive_pred) - TP
    TN = negative_pred.sum()
    FP = len(negative_pred) - TN

    return {'TP': TP, 'FN': FN, 'TN':TN, 'FP':FP}

def positive_prob2pred(prob_val, iou_val, threshold=0.6, iou_threshold=0.4):
    pred = (prob_val >= threshold).astype(int) & (iou_val >= iou_threshold).astype(int)
    return pred

def background_prob2pred(prob_val, threshold=0.6):
    pred = (prob_val < threshold).astype(int)
    return pred

def make_ROC(positive_prob, negative_prob, num:int=30, iou_threshold:float=0.4, 
             roc_type:str='each', get_threshold:bool=False):
    '''
    Arguments:
        - roc_type [str]: select 'each' for separable calculating each class and 'all' for calculating all class at once {'each', 'all'}
    '''
    ROC = {}
    for idx, threshold in tqdm(enumerate(np.linspace(0, 1, num))):
        positive_pred = {key: positive_prob2pred(val['prob'], val['iou'], threshold=threshold, iou_threshold=iou_threshold) for key, val in positive_prob.items()}
        negative_pred = {key: background_prob2pred(val['prob'], threshold=threshold) for key, val in negative_prob.items()}
        if roc_type == 'each':
            positve_pred_work = positive_pred.copy()
            negative_pred_work = negative_pred.copy()
        elif roc_type == 'all':
            positve_pred_work, negative_pred_work = {}, {}
            positve_pred_work['All'] = np.all(list(positive_pred.values()), axis=0)
            negative_pred_work['All'] = np.any(list(negative_pred.values()), axis=0)
        else:
            print('[-] NOT FOUND ROC TYPE:', roc_type)

        for key in positve_pred_work.keys():
            cm = make_confusion_matrix(positve_pred_work[key], negative_pred_work[key])
            tpr = cm['TP']/(cm['TP']+cm['FN'])
            fpr = cm['FP']/(cm['FP']+cm['TN'])
            if key not in ROC.keys():
                ROC[key] = {'FPR': np.zeros(num), 'TPR': np.zeros(num)}
            ROC[key]['TPR'][idx] = tpr
            ROC[key]['FPR'][idx] = fpr
    if get_threshold:
        ROC['threshold'] = np.linspace(0, 1, num)
    return ROC      

def make_PR_curve(positive_prob, negative_prob, num:int=30, iou_threshold:float=0.4, plot_type:str='each', 
                  get_threshold:bool=False, raw_PR:bool=False):
    '''
    Arguments:
        - plot_type [str]: select 'each' for separable calculating each class and 'all' for calculating all class at once {'each', 'all'}
    '''
    PR = {}
    for ocular_name in positive_prob.keys():
        PR[ocular_name] = {'precision': np.zeros(num), 'recall': np.zeros(num)}
        positive_result = positive_prob[ocular_name]
        negative_reuslt = negative_prob[ocular_name]
        for idx, threshold in tqdm(enumerate(np.linspace(0, 1, num)[::-1])):
            positive_pred = ((positive_result['prob'] >= threshold) & (positive_result['iou'] >= iou_threshold)).astype(int)
            negative_pred = (negative_reuslt['prob'] < threshold).astype(int)
            cm = make_confusion_matrix(positive_pred, negative_pred)
            if cm['TP']+cm['FN'] > 0:
                recall = cm['TP']/(cm['TP']+cm['FN'])
            else:
                recall = 1
            if cm['TP']+cm['FP'] > 0:
                precision = cm['TP']/(cm['TP']+cm['FP'])
            else:
                precision = 1
            PR[ocular_name]['recall'][idx] = recall
            PR[ocular_name]['precision'][idx] = precision
        PR[ocular_name]['recall'] = np.append(PR[ocular_name]['recall'], recall)
        PR[ocular_name]['precision'] = np.append(PR[ocular_name]['precision'], 0)
        if not raw_PR:
            recall_levels = np.linspace(0, 1, 11)
            interpolated_precision = np.interp(recall_levels, PR[ocular_name]['recall'], PR[ocular_name]['precision'])
            PR[ocular_name]['precision'] = interpolated_precision
            PR[ocular_name]['recall'] = recall_levels
    if get_threshold:
        PR['threshold'] = np.linspace(0, 1, num)
    
    return PR

def make_PR_curve2(positive_prob, num:int=30, iou_threshold:float=0.4, plot_type:str='each', 
                  get_threshold:bool=False, raw_PR:bool=False):
    '''
    To compute and make the PR-curve axis for ocular part. Notably, this 'make_PR_curve2' is more standard than the 1st version 

    Arguments:
        - plot_type [str]: select 'each' for separable calculating each class and 'all' for calculating all class at once {'each', 'all'}
    '''
    PR = {}
    for ocular_name in positive_prob.keys():
        PR[ocular_name] = {'precision': np.zeros(num), 'recall': np.zeros(num)}
        positive_result = positive_prob[ocular_name]
        for idx, threshold in tqdm(enumerate(np.linspace(0, 1, num)[::-1])):
            positive_pred = ((positive_result['prob'] >= threshold) & (positive_result['iou'] >= iou_threshold)).astype(int)
        sort_prob_idx = np.argsort(positive_result['prob'])[::-1]
        TP = positive_pred[sort_prob_idx]
        FP = np.abs(positive_pred[sort_prob_idx] - 1)
        cum_TP = np.cumsum(TP)
        cum_FP = np.cumsum(FP)
        precision = cum_TP / (cum_TP + cum_FP)
        recall = cum_TP / len(cum_TP)
        PR[ocular_name]['recall'] = recall
        PR[ocular_name]['precision'] = precision
        PR[ocular_name]['recall'] = np.append(PR[ocular_name]['recall'], recall[-1])
        PR[ocular_name]['precision'] = np.append(PR[ocular_name]['precision'], 0)
        if not raw_PR:
            recall_levels = np.linspace(0, 1, 11)
            interpolated_precision = np.interp(recall_levels, PR[ocular_name]['recall'], PR[ocular_name]['precision'])
            PR[ocular_name]['precision'] = interpolated_precision
            PR[ocular_name]['recall'] = recall_levels
    if get_threshold:
        PR['threshold'] = np.linspace(0, 1, num)

    return PR


def make_R_score(positive_prob, r_ratio:Union[int, float]=1, return_area_bool:bool=False):
    x, y = positive_prob['pred_x'], positive_prob['pred_y']
    h, k = positive_prob['gt_x'], positive_prob['gt_y']
    a, b = positive_prob['diameter_x'], positive_prob['diameter_y']

    area = ((x-h)/(a*r_ratio))**2 + ((y-k)/(b*r_ratio))**2
    score = (area <= 1).to_numpy().astype(int).sum() / len(res_df)

    if return_area_bool:
        return score, area <= 1
    return score
