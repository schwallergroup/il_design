"""Evaluate the IL_article ensembles on their test sets (out-of-fold predictions).

    python analysis_IL_article.py

For each of the three splits (random, group, IL) the script reads the test predictions of the
ten ensembles, data/04_models/IL_article_<split><i>/Ensemble/<run>/results/Test.csv. Every
data point is predicted by the ensemble that did not see it in training. It writes, next to
this file:

IL_article_predictions.csv   one row per data point: experimental ln(gamma_infinity) and, per
                             split, the test fold, the prediction and the standard deviation
                             between the ten networks of the ensemble
IL_article_metrics.csv       MAE, RMSE, R2 and Spearman correlation per split and fold, and
                             for all test points of a split together (fold "all")
parity_plot_IL_article_<split>.png / .pdf
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
INPUT = DATA / '03_model_input' / 'IL_article'
MODELS = DATA / '04_models'
NUM_FOLDS = 10
# split name -> (model folder prefix, split folder prefix, plot title)
SPLITS = {
    'random': ('IL_article_', 'split_', 'Random split'),
    'group': ('IL_article_group_', 'split_group_', 'Group split'),
    'IL': ('IL_article_ILsplit_', 'split_IL_', 'IL split'),
}


def metrics(y_true, y_pred):
    error = y_pred - y_true
    return {
        'n': len(y_true),
        'MAE': np.abs(error).mean(),
        'RMSE': np.sqrt((error ** 2).mean()),
        'R2': r2_score(y_true, y_pred),
        'Spearman': spearmanr(y_true, y_pred)[0],
    }


def read_test_predictions(model_prefix, split_prefix, fold):
    """Test predictions of one ensemble, with the data_id of every row."""
    runs = [r for r in (MODELS / f'{model_prefix}{fold}' / 'Ensemble').iterdir() if r.is_dir()]
    if len(runs) != 1:
        raise FileNotFoundError(f'{model_prefix}{fold}: expected one ensemble run, found {len(runs)}')
    pred = pd.read_csv(runs[0] / 'results' / 'Test.csv')
    test = pd.read_csv(INPUT / f'{split_prefix}{fold}' / 'Test' / 'raw' / 'raw.csv')
    # the predictions are stored in the order of the test file
    same_rows = len(pred) == len(test) and (pred['SMILES_IL'].values == test['SMILES_IL'].values).all() and (
        pred['Solute_Smiles'].values == test['Solute_Smiles'].values).all()
    if not same_rows:
        raise ValueError(f'{model_prefix}{fold}: Test.csv does not match the test file of the split')
    return pd.DataFrame({
        'data_id': test['data_id'].values,
        'fold': fold,
        'real': pred['Real_Ln_IDAC_Exp'].values,
        'pred': pred['Pred_Ln_IDAC_Exp'].values,
        'std': pred['Pred_Ln_IDAC_Exp_std'].values,
    })


def parity_plot(y_true, y_pred, m, title, path):
    low, high = round(min(y_true), 0) - 0.5, round(max(y_true), 0) + 1
    plt.figure(figsize=(8, 8))
    plt.plot([low, high], [low, high], color='black', ls='--', zorder=0)
    plt.scatter(y_true, y_pred, alpha=0.5, zorder=1)
    plt.xlim(low, high)
    plt.ylim(low, high)
    plt.xlabel(r'Experimental $\ln$($\gamma^\infty$(T))', fontsize=12)
    plt.ylabel(r'Predicted $\ln$($\gamma^\infty$(T))', fontsize=12)
    plt.title(title)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    text = '\n'.join((f"MAE: {m['MAE']:.3f}", f"RMSE: {m['RMSE']:.3f}", f"R²: {m['R2']:.3f}",
                      f"Spearman: {m['Spearman']:.3f}"))
    plt.text(0.05, 0.95, text, transform=plt.gca().transAxes, fontsize=12, verticalalignment='top',
             bbox={'boxstyle': 'round', 'facecolor': 'white'})
    plt.grid()
    plt.tight_layout()
    plt.savefig(path.with_suffix('.png'), dpi=600)
    plt.savefig(path.with_suffix('.pdf'), metadata={'CreationDate': None})  # no time stamp: same file on every run
    plt.close()


data = pd.read_csv(INPUT / 'raw.csv')
table = data[['data_id', 'CATION', 'ANION', 'SMILES_IL', 'Solute_Name', 'Solute_Smiles', 'T/K', 'Ln_IDAC_Exp']].copy()
rows = []
for name, (model_prefix, split_prefix, title) in SPLITS.items():
    oof = pd.concat([read_test_predictions(model_prefix, split_prefix, i) for i in range(1, NUM_FOLDS + 1)])
    if oof['data_id'].duplicated().any():
        raise ValueError(f'{name} split: a data point is in more than one test set')
    for fold, part in oof.groupby('fold'):
        rows.append({'split': name, 'fold': fold, **metrics(part['real'].values, part['pred'].values)})
    pooled = metrics(oof['real'].values, oof['pred'].values)
    rows.append({'split': name, 'fold': 'all', **pooled})
    parity_plot(oof['real'].values, oof['pred'].values, pooled, title, HERE / f'parity_plot_IL_article_{name}')

    oof = oof.set_index('data_id')
    table[f'fold_{name}'] = table['data_id'].map(oof['fold']).astype('Int64')
    table[f'Ln_IDAC_pred_{name}'] = table['data_id'].map(oof['pred'])
    table[f'Ln_IDAC_std_{name}'] = table['data_id'].map(oof['std'])
    print(f"{name:6s} split: {pooled['n']} test points of {len(table)}, MAE {pooled['MAE']:.4f}, "
          f"RMSE {pooled['RMSE']:.4f}, R2 {pooled['R2']:.4f}, Spearman {pooled['Spearman']:.4f}")

table.to_csv(HERE / 'IL_article_predictions.csv', index=False)
pd.DataFrame(rows).to_csv(HERE / 'IL_article_metrics.csv', index=False, float_format='%.6f')
print('written to', HERE)
