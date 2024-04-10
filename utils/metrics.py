from sklearn.metrics import confusion_matrix, mean_absolute_percentage_error
import numpy as np


def compute_pos_recall(y_true:np.ndarray, y_pred:np.ndarray):
    _, _, fn, tp = confusion_matrix(y_true=y_true, y_pred=y_pred).ravel()
    return tp / (fn + tp)


def compute_precision(y_true:np.ndarray, y_pred:np.ndarray):
    _, fp, _, tp = confusion_matrix(y_true=y_true, y_pred=y_pred).ravel()
    return tp / (tp + fp)


def compute_IoU(labels:np.ndarray, preds:np.ndarray):
    intersect = sum(labels.astype(np.int8) & preds.astype(np.int8))
    union = sum(labels.astype(np.int8) | preds.astype(np.int8))

    return round(intersect / union, 4)


def compute_mape(labels:np.ndarray, preds:np.ndarray):
    return mean_absolute_percentage_error(labels, preds)


def compute_soft_mape(labels:np.ndarray, preds:np.ndarray):
    abs_error = np.abs(labels-preds)
    # too avoid extremely large error caused by extremely small absolute target value
    labels[np.abs(labels)<1e-2]=1e-2
    soft_mape = np.mean(np.abs(abs_error/labels))

    return soft_mape
