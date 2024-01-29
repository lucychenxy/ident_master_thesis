from sklearn.metrics import confusion_matrix
import numpy as np


def compute_pos_recall(y_true, y_pred):
    _, _, fn, tp = confusion_matrix(y_true=y_true, y_pred=y_pred).ravel()
    return tp / (fn + tp)


def compute_precision(y_true, y_pred):
    _, fp, _, tp = confusion_matrix(y_true=y_true, y_pred=y_pred).ravel()
    return tp / (tp + fp)

def compute_IoU(labels, preds):
    intersect = sum(labels.astype(np.int8) & preds.astype(np.int8))
    union = sum(labels.astype(np.int8) | preds.astype(np.int8))

    return round(intersect / union, 4)
