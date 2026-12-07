import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from gmolprop.utils.utils import get_mol_w


def standardize(y, mean, std):
    return (y - mean) / std


def reverse_standardize(y, mean, std):
    """Used to reverse the standardization to get correct values.

    Parameters:
    y (torch.tensor): Standardized value
    std (float): Standard deviation of dataset
    mean (float): Mean value of dataset

    Returns:
    torch.tensor: Original values after reversing standardization
    """
    return y * std + mean


def log_transform(y):
    return torch.log(y)


def reverse_log_transform(y):
    return torch.exp(y)


def split_data(
    dataset,
    train_fraction=0.8,
    vali_fraction=0.1,
    test_fraction=0.1,
    weight_based_split=False,
    smiles_list=None,
):
    if (train_fraction + vali_fraction + test_fraction) != 1:
        msg = 'Dataset train/vali/test fractions do not add up to 1.'
        raise ValueError(msg)

    # dataset info
    data_len = len(dataset)
    idxs = list(range(data_len))

    if weight_based_split and smiles_list is not None:
        print(f'Train fraction: {train_fraction}, Test fraction: {test_fraction}')
        if smiles_list is None:
            msg = 'For weight-based splitting, a list of SMILES is required.'
            raise ValueError(msg)

        # Directly calculate molecular weights here
        weights = [get_mol_w(smiles) for smiles in smiles_list]
        num_bins = 3  # TODO: add as parameter
        min_w = min(weights)
        bin_size = (max(weights) - min(weights)) / num_bins
        weight_classes = []
        for w in weights:
            for b in range(num_bins):
                if (w > min_w + bin_size * b) and (w <= min_w + bin_size * (b + 1)):
                    weight_classes.append(b)
                    break
                if np.isclose(w, min_w):
                    weight_classes.append(0)
                    break
                if np.isclose(w, min_w + bin_size * num_bins):
                    weight_classes.append(num_bins - 1)
                    break
        assert len(weight_classes) == len(weights)

        # TODO: check if distribution if similar
        # Split sorted indices
        test_idxs, vali_idxs = [], []
        if test_fraction > 0:
            idxs, test_idxs = train_test_split(
                idxs, stratify=weight_classes, test_size=test_fraction
            )
        non_test_weight_classes = [
            wc for wc_idx, wc in enumerate(weight_classes) if wc_idx in idxs
        ]
        if vali_fraction > 0:
            idxs, vali_idxs = train_test_split(
                idxs,
                stratify=non_test_weight_classes,
                test_size=vali_fraction / (1 - test_fraction),
            )
        train_idxs = idxs

    else:
        # Original random split logic
        # test split
        test_len = int(data_len * test_fraction)
        test_idxs = idxs[:test_len]
        not_test_idxs = idxs[test_len:]

        # train, vali split
        vali_len = int(len(not_test_idxs) * vali_fraction / (1 - test_fraction))
        vali_idxs = not_test_idxs[:vali_len]
        train_idxs = not_test_idxs[vali_len:]

    # sanity check idxs
    for i in test_idxs:
        if i in train_idxs or i in vali_idxs:
            msg = 'Test data in training or validation set.'
            raise ValueError(msg)
    for i in vali_idxs:
        if i in train_idxs or i in test_idxs:
            msg = 'Vali data in training or test set.'
            raise ValueError(msg)
    for i in train_idxs:
        if i in test_idxs or i in vali_idxs:
            msg = 'Training data in test or validation set.'
            raise ValueError(msg)

    # splitting data according to indices
    train_set = dataset[train_idxs].copy()
    vali_set = dataset[vali_idxs].copy() if vali_fraction > 0 else None
    test_set = dataset[test_idxs].copy() if test_fraction > 0 else None

    # sanity check length
    if vali_fraction > 0 and test_fraction > 0:
        if len(train_set) + len(vali_set) + len(test_set) != len(dataset):
            msg = f'Number of data points in training {len(train_set)} + validation {len(vali_set)} + test set {len(test_set)} does not equal raw dataset. Something went wrong during splitting the data.'
            raise ValueError(msg)
    elif vali_fraction > 0:
        if len(train_set) + len(vali_set) != len(dataset):
            msg = f'Number of data points in training {len(train_set)} + validation {len(vali_set)} does not equal raw dataset. Something went wrong during splitting the data.'
            raise ValueError(msg)
    elif test_fraction > 0:
        if len(train_set) + len(test_set) != len(dataset):
            msg = f'Number of data points in training {len(train_set)} + test {len(test_set)} does not equal raw dataset. Something went wrong during splitting the data.'
            raise ValueError(msg)

    return train_set, vali_set, test_set


def remove_outliers(df: pd.DataFrame, columns: list[str], std_devs: int = 1):
    """Remove outliers from a dataframe based on the number of standard deviations.

    Args:
        df : pd.DataFrame
            Dataframe to remove outliers from.
        columns : List[str]
            List of columns to remove outliers from.
        std_devs : int, optional
            Number of standard deviations to use as a threshold, by default 1

    Returns:
        pd.DataFrame
            Dataframe with outliers removed.

    """
    for col in columns:
        mean = df[col].mean()
        std = df[col].std()
        tmp_lower_bound = mean - std_devs * std
        tmp_upper_bound = mean + std_devs * std
        df = df[(df[col] >= tmp_lower_bound) & (df[col] <= tmp_upper_bound)]

    return df
