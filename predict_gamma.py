"""Predict ln(gamma_infinity) of solutes in ionic liquids with the IL_article GNN ensembles.

Usage (from any directory, in an environment with torch, PyTorch Geometric and RDKit; see env.yaml):
    python predict_gamma.py input.csv [output.csv] [--partition N]

input.csv needs the columns Cation_SMILES, Anion_SMILES, Solute_SMILES and T_K (temperature in K).
Without --partition, the ten ensembles IL_article_1..10 (10 networks each, 100 networks in total) are
averaged and the spread between networks is reported. With --partition N, only ensemble IL_article_N
(10 networks) is used.

The temperature is normalized as in training, (T - T_min) / (T_max - T_min). T_min and T_max are read
from the training file of each loaded ensemble (283.15 K and 448.15 K for the IL_article models).
Outside the temperature range of the training data the network extrapolates; a warning is printed.
The model weights are Git LFS files: run `git lfs pull` first.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
GMOL = os.path.join(ROOT, 'gmolprop')
sys.path.append(os.path.join(GMOL, 'src'))  # fallback if gmolprop is not pip-installed

from torch_geometric.loader import DataLoader
from gmolprop.predict_api import EnsemblePredictor
from gmolprop.pyg_molgraph import MolgraphDatalist
from gmolprop.utils import analyze_mol_data
from gmolprop import inference

REQUIRED_COLUMNS = ['Cation_SMILES', 'Anion_SMILES', 'Solute_SMILES', 'T_K']
N_PARTITIONS = 10
T_COLUMN = 'T/K'  # temperature column of the training files


def temperature_normalization(ens: EnsemblePredictor) -> tuple[float, float, float, float]:
    """Read the temperature normalization of an ensemble from its training file.

    The training file is the one named in the model config (Data.path, relative to gmolprop/).
    It holds the temperature in K and the normalized temperature that the networks were
    trained on, (T - T_min) / (T_max - T_min).

    Parameters
    ----------
    ens : EnsemblePredictor
        Loaded ensemble.

    Returns
    -------
    t_min, t_span, t_low, t_high : float
        T_min and T_max - T_min of the normalization, and the lowest and highest temperature
        in the training file (the range covered by the training data).

    Raises
    ------
    ValueError
        If the normalized temperature in the training file is not (T - T_min) / (T_max - T_min).
    """
    cfg = ens.get_model_cfg()
    train_file = Path(cfg.Data.path, 'raw', 'raw.csv')
    tn_column = cfg.Data.extra_input_columns[0][0]
    train = pd.read_csv(train_file, usecols=[T_COLUMN, tn_column], sep=cfg.Data.csv_separator)
    t, tn = train[T_COLUMN].to_numpy(float), train[tn_column].to_numpy(float)
    low, high = tn.argmin(), tn.argmax()
    t_span = (t[high] - t[low]) / (tn[high] - tn[low])
    t_min = t[low] - tn[low] * t_span
    if np.abs((t - t_min) / t_span - tn).max() > 1e-6:
        raise ValueError(f'{train_file}: {tn_column} is not a linear normalization of {T_COLUMN}')
    return float(t_min), float(t_span), float(t.min()), float(t.max())


def ensemble(p: int) -> EnsemblePredictor:
    """Load the ensemble IL_article_p.

    Relative to the current directory, which must be gmolprop/.

    Parameters
    ----------
    p : int
        Partition number, 1..10.

    Returns
    -------
    EnsemblePredictor
        The ten networks of the partition.

    Raises
    ------
    FileNotFoundError
        If Ensemble/ does not contain exactly one run directory (files such as
        .DS_Store are ignored). Missing model weights (Git LFS pointer files, see the
        module docstring) raise a different error when the ensemble is loaded.
    """
    d = Path('data', '04_models', f'IL_article_{p}', 'Ensemble')
    runs = [r for r in d.iterdir() if r.is_dir()]
    if len(runs) != 1:
        raise FileNotFoundError(f'{d} must contain exactly one run directory, found {len(runs)}')
    return EnsemblePredictor(ensemble_path=str(runs[0]))


def predict(ens: EnsemblePredictor, smiles: list[list[str]], tnorm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predict ln(gamma_infinity) with one ensemble.

    Parameters
    ----------
    ens : EnsemblePredictor
        Ensemble to use.
    smiles : list of [str, str]
        Per point, the IL (cation.anion) and the solute SMILES.
    tnorm : numpy.ndarray
        Normalized temperature per point, see temperature_normalization().

    Returns
    -------
    mean, std : numpy.ndarray
        Ensemble mean and standard deviation between its networks, one value per point.
    """
    cfg = ens.get_model_cfg()
    gen = MolgraphDatalist(args=cfg.Data, mol_features=analyze_mol_data.get_mol_features_from_cfg(cfg),
                           without_target=True)
    dl = gen.get_datalist(smiles_list=smiles, extra_input_list=[list(tnorm)])
    fb = [f'x_{i}' for i in range(len(cfg.Data.smiles_columns))]
    loader = DataLoader(dl, batch_size=512, follow_batch=fb)
    mean, std, _, _ = inference.infer_ensemble(model_list=ens.model_list, cfg=ens.get_cfg(), dataloader=loader)
    return mean.view(-1).numpy(), std.view(-1).numpy()


def default_output_path(input_path: Path) -> Path:
    """Return <stem>_pred.csv next to the input; this never equals the input path.

    Parameters
    ----------
    input_path : pathlib.Path
        Path of the input file.

    Returns
    -------
    pathlib.Path
        Output path in the same directory.
    """
    return input_path.with_name(f'{input_path.stem}_pred.csv')


def read_input(input_path: Path) -> pd.DataFrame:
    """Read the input table and check it.

    Parameters
    ----------
    input_path : pathlib.Path
        CSV file with the columns Cation_SMILES, Anion_SMILES, Solute_SMILES and T_K.

    Returns
    -------
    pandas.DataFrame
        The input table.

    Raises
    ------
    ValueError
        If a required column is missing, or T_K contains missing or non-numeric values.
    """
    pts = pd.read_csv(input_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in pts.columns]
    if missing:
        raise ValueError(f'{input_path} lacks the required columns {missing}; found {list(pts.columns)}')
    t_numeric = pd.to_numeric(pts.T_K, errors='coerce')
    not_numeric = pts.T_K[t_numeric.isna() & pts.T_K.notna()]
    if len(not_numeric):
        raise ValueError(
            f'{input_path}: T_K must be a number in K, found {not_numeric.unique().tolist()[:5]}'
        )
    n_nan = int(pts.T_K.isna().sum())
    if n_nan:
        raise ValueError(f'{input_path}: T_K is missing or not a number in {n_nan} rows')
    return pts


def run(input_path: Path, output_path: Path, partition: int | None) -> None:
    """Predict for all rows of the input file and write the output file.

    Parameters
    ----------
    input_path : pathlib.Path
        Input CSV file.
    output_path : pathlib.Path
        Output CSV file; the input columns plus the predictions.
    partition : int or None
        Use only ensemble IL_article_<partition>; None uses all ten.
    """
    pts = read_input(input_path)
    smiles = [[f'{c}.{a}', s] for c, a, s in zip(pts.Cation_SMILES, pts.Anion_SMILES, pts.Solute_SMILES)]
    temperature = pts.T_K.to_numpy(float)

    os.chdir(GMOL)  # the paths in the ensemble configs are relative to gmolprop/
    ensembles = [partition] if partition else list(range(1, N_PARTITIONS + 1))
    means, stds, t_lows, t_highs = [], [], [], []
    for p in ensembles:
        ens = ensemble(p)
        t_min, t_span, t_low, t_high = temperature_normalization(ens)
        m, s = predict(ens, smiles, (temperature - t_min) / t_span)
        means.append(m)
        stds.append(s)
        t_lows.append(t_low)
        t_highs.append(t_high)
    means, stds = np.array(means), np.array(stds)
    t_low, t_high = max(t_lows), min(t_highs)  # range covered by the training data of every ensemble used
    outside = (temperature < t_low) | (temperature > t_high)
    if outside.any():
        print(f'warning: {outside.sum()} points outside {t_low}-{t_high} K; the network extrapolates')

    pts['ln_gamma_pred'] = means.mean(0)
    if partition:
        pts['std_between_networks'] = stds[0]
        pts['ensemble'] = f'IL_article_{partition}'
    else:
        # spread over the 100 networks: variance within each ensemble plus spread between the ensemble means
        pts['std_between_networks'] = np.sqrt((stds ** 2).mean(0) + means.var(0))
        pts['ensemble'] = 'IL_article_1..10'
    pts['gamma_pred'] = np.exp(pts.ln_gamma_pred)
    pts.to_csv(output_path, index=False)
    print(pts[['Solute_SMILES', 'T_K', 'ln_gamma_pred', 'std_between_networks']].round(4).to_string(index=False))
    print('written to', output_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Parameters
    ----------
    argv : list of str, optional
        Arguments without the program name; defaults to sys.argv[1:].

    Returns
    -------
    argparse.Namespace
        Attributes input, output (resolved paths) and partition.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', help='input CSV file')
    parser.add_argument('output', nargs='?', help='output CSV file (default: <input stem>_pred.csv)')
    parser.add_argument('--partition', type=int, choices=range(1, N_PARTITIONS + 1), metavar='N',
                        help=f'use only ensemble IL_article_N, N = 1..{N_PARTITIONS}')
    args = parser.parse_args(argv)
    args.input = Path(args.input).resolve()
    args.output = Path(args.output).resolve() if args.output else default_output_path(args.input)
    # samefile also catches case-insensitive file systems and hard links, which resolve() does not
    if args.output == args.input or (
        args.output.exists() and args.input.exists() and args.output.samefile(args.input)
    ):
        parser.error('output file must differ from the input file')
    return args


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point.

    Parameters
    ----------
    argv : list of str, optional
        Arguments without the program name; defaults to sys.argv[1:].
    """
    args = parse_args(argv)
    run(args.input, args.output, args.partition)


if __name__ == '__main__':
    main()
