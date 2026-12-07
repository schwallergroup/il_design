import json
import os
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from deepdiff import DeepHash
from omegaconf import OmegaConf
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.model_selection import train_test_split


def seed_everything(seed: int, full_deterministic: bool = False) -> None:
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    if full_deterministic:
        torch.backends.cudnn.benchmark = False
        torch.cuda.manual_seed_all(seed)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(mode=True)
        torch.utils.deterministic.fill_uninitialized_memory = True
        torch.set_deterministic_debug_mode('error')


def check_model_path(model_path):
    # Check model path
    checked_model_path = None
    if os.path.isfile(model_path):
        checked_model_path = model_path
    elif os.path.isdir(model_path):
        if os.path.isfile(os.path.join(model_path, 'model.pt')):
            checked_model_path = os.path.join(model_path, 'model.pt')
        else:
            msg = f'No model file found at {model_path}. Please provide a valid path.'
            raise FileNotFoundError(msg)
    else:
        msg = f'No model file found at {model_path}. Please provide a valid path.'
        raise FileNotFoundError(msg)
    return checked_model_path


def load_config(config_path=None, model_path=None):
    ## Path
    if config_path is None:
        if model_path is None:
            msg = 'No config path provided.'
            raise ValueError(msg)
        model_dir = os.path.dirname(model_path)
        config_path = os.path.join(model_dir, 'config.yaml')
        if not os.path.isfile(config_path):
            msg = f'No config file found at {config_path}. Please provide a valid path.'
            raise FileNotFoundError(msg)
    elif os.path.isdir(config_path):
        if os.path.isfile(os.path.join(config_path, 'config.yaml')):
            config_path = os.path.join(config_path, 'config.yaml')
        else:
            msg = f'No config file found at {config_path}. Please provide a valid path.'
            raise FileNotFoundError(msg)
    elif not os.path.isfile(config_path):
        msg = f'No config file found at {config_path}. Please provide a valid path.'
        raise FileNotFoundError(msg)
    with open(config_path) as c_f:
        return OmegaConf.load(c_f)


def json_convert_tensor_tolist(x):
    if hasattr(x, 'tolist'):
        return x.tolist()
    raise TypeError(x)


def save_results_to_csv(
    args, save_dir_results, results, sort=True, real_values=True
) -> None:
    # Model results
    for tmp_results_name, tmp_results in results['Prediction_results'].items():
        tmp_data_dir = {
            'mol_id': tmp_results['mol_ids'],
        }
        for s_i, s_name in enumerate(args.Data.smiles_columns):
            tmp_data_dir[s_name] = tmp_results['SMILES'][s_i]
        if args.Data.extra_input_columns is not None:
            extra_column_counter = 0
            for extra_columns_per_target in args.Data.extra_input_columns:
                for extra_column in extra_columns_per_target:
                    if extra_column not in ['None', None]:
                        tmp_data_dir[extra_column] = tmp_results['extra_input'][
                            :, extra_column_counter
                        ]
                        extra_column_counter += 1
        for t_i, t_name in enumerate(args.Data.targets_to_train):
            if real_values:
                tmp_data_dir[f'Real_{t_name}'] = tmp_results['real_values'][:, t_i]
            tmp_data_dir[f'Pred_{t_name}'] = tmp_results['predictions'][:, t_i]
            if (
                args.task_type == 'classification'
            ):  # save raw predictions by GNN (used for classification as predictions provides class probabilities)
                tmp_data_dir[f'Probability_{t_name}'] = tmp_results['raw_predictions'][
                    :, t_i
                ]
            if (
                'stds' in tmp_results
            ):  # save standard deviation if provided in results, e.g., for ensemble
                tmp_data_dir[f'Pred_{t_name}_std'] = tmp_results['stds'][:, t_i]

        # AD results
        if 'AD_results' in results:
            if tmp_results_name in results['AD_results']:
                tmp_ad_results = results['AD_results'][tmp_results_name]
                tmp_data_dir['Validity'] = tmp_ad_results['validity']

        df_tmp = pd.DataFrame(tmp_data_dir)
        if sort:
            df_tmp = df_tmp.reindex(
                index=df_tmp['mol_id']
                .str.rsplit('_')
                .str[-1]
                .astype(int)
                .sort_values()
                .index
            )
        df_tmp.to_csv(
            os.path.join(save_dir_results, f'{tmp_results_name}.csv'), index=False
        )


def save_results_metrics(args, save_dir_results, results) -> None:
    result_metrics = {
        'targets': list(args.Data.targets_to_train),
    }
    for tmp_results_name, tmp_results in results['Prediction_results'].items():
        write_metrics_to_txt(
            metric_dicts=tmp_results['metrics'],
            args=args,
            path=os.path.join(save_dir_results, f'{tmp_results_name}_metrics.txt'),
        )
        result_metrics[f'{tmp_results_name} metric'] = tmp_results['metrics']
        if 'AD_results' in results:
            result_metrics[f'{tmp_results_name} AD metric'] = results['AD_results'][
                tmp_results_name
            ]['metrics']
    with open(os.path.join(save_dir_results, 'result_metrics.json'), 'w') as rm:
        json.dump(result_metrics, rm, default=json_convert_tensor_tolist)


def save_results(args, results, save_dir_results=None) -> None:
    if save_dir_results is None:
        save_dir_results = Path.cwd() / args.Result_analysis.save_dir_results
    save_dir_results.mkdir(parents=True, exist_ok=True)
    # TODO: save config
    if args.Result_analysis.pred_to_csv:
        save_results_to_csv(args, save_dir_results, results)
    if args.Result_analysis.save_result_metric:
        save_results_metrics(args, save_dir_results, results)


def write_metrics_to_txt(metric_dicts, args, path) -> None:
    with open(path, 'w') as fp:
        for metric_name, metric in metric_dicts.items():
            if metric_name in ['confusion_matrix']:
                continue  # catch metrics which cannot be expressed in one value # TODO: need to change this?
            fp.write(f'\n\n### {metric_name} ###')
            for t_i, t in enumerate(args.Data.targets_to_train):
                if isinstance(metric, dict):
                    fp.write('{:<20s}'.format(f'\n\t{t}:'))
                    fp.writelines(
                        '{:<20s}{:<20s}'.format(
                            f'\n\t\t{k}:', f'{v.unsqueeze(-1)[t_i].item():.7f}'
                        )
                        for k, v in metric.items()
                    )
                else:
                    fp.write('{:<20s}'.format(f'\n\t{t}:'))
                    fp.write(
                        '{:<20s}'.format(f'{metric.unsqueeze(-1)[t_i].item():.7f}')
                    )


def read_data_to_df(path, data_args, without_target=False):
    """Converts a .csv file into a DataFrame.

    Parameters:
        path (str): Path of the .csv file.
        data_args (Namespace): Parameters of the data.

    Returns:
        pd.DataFrame: DataFrame converted from a .csv file.
    """
    # get dataframe of SMILES and target values
    cols = []
    cols += data_get_input_cols(data_args=data_args)
    output_cols = data_get_output_cols(data_args=data_args)
    if (output_cols is not None) and (not without_target):
        cols += output_cols
    df = pd.read_csv(path, usecols=cols, sep=data_args.csv_separator, engine='python')
    target_column = data_args.target_columns[0]
    if target_column in df:
        df[target_column] = df[target_column].apply(
            convert_to_float
        )  # added this to be able to handle , as decimal separator
    return df


def get_all_smiles_from_df(df, smiles_columns):
    """Converts the smiles column in the DataFrame to a list.

    Parameters:
        df (pd.DataFrame): Converted dataframe from the .csv file.
        smiles_columns (list): List of smiles columns.

    Returns:
        list: Flattend list of smiles columns.
    """
    smiles_list = [df[smiles_column].to_list() for smiles_column in smiles_columns]
    return [s for sub_smiles_list in smiles_list for s in sub_smiles_list]


def data_get_input_cols(data_args):
    cols = []
    cols += data_args.smiles_columns
    if data_args.extra_input_columns is not None:
        cols += [
            add_col
            for add_cols_prop_i in data_args.extra_input_columns
            for add_col in add_cols_prop_i
            if add_col is not None
        ]
    return list(cols)


def data_get_output_cols(data_args):
    if data_args.target_columns is not None:
        return list(data_args.target_columns)
    return None


def get_mol_w(smiles):
    """Calculate the molecular weight of a compound based on its SMILES representation.

    Parameters:
        smiles (str): The SMILES representation of the compound.

    Returns:
        float: The molecular weight of the compound.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        msg = f'Invalid SMILES representation: {smiles}'
        raise ValueError(msg)
    return Descriptors.MolWt(mol)


def get_dict_hash(d):
    return DeepHash(d)[d]


def custom_color_list(scheme, opacity=None):
    color_list = None
    if scheme in ['RWTH']:
        # custom color schemces from RWTH Aachen
        if opacity is None or opacity in [100, '100']:
            color_list = [
                '#00549F',
                '#CC071E',
                '#57AB27',
                '#F6A800',
                '#006165',
                '#FFED00',
                '#7A6FAC',
                '#0098A1',
                '#E30066',
            ]
        elif opacity in [75, '75']:
            color_list = [
                '#407FB7',
                '#D85C41',
                '#8DC060',
                '#FABE50',
                '#2D7F83',
                '#FFF055',
                '#9B91C1',
                '#00B1B7',
                '#E96088',
            ]
    if color_list is not None:
        return color_list
    msg = f'Color list with scheme {scheme} and opacity {opacity} not implemented.'
    raise ValueError(msg)


def get_latest_single_model_folder(path: Path):
    if not path.is_dir():
        return None
    pathes = [p for p in path.glob('*/') if is_single_model_folder(p)]
    return max(pathes, key=os.path.getmtime).resolve()


def is_single_model_folder(path: Path) -> bool:
    is_ensemble = r'.+_model_\d+_seed_\d+$'
    return not re.search(is_ensemble, str(path)) and (path / 'model.pt').is_file()


def convert_to_float(value):
    """Function to convert a string using , as decimal separator to float."""
    if isinstance(value, str) and ',' in value:
        value = value.replace(',', '.')
        return float(value)
    return value


def perform_train_test_split(
    overall_dataset_path,
    model_name,
    split_scenario,
    smiles_columheader=None,
    temperature_columnheader=None,
) -> None:  # noqa: D417
    """Function to create train test splits, takes file path of original dataset and stores train and test set respectively.

    Args:
        overall_dataset_path: Complete File path to overall dataset
        model_name: Name of model to be trained, needs to exist as folder in 03_model_input
        split_scenario: either random, tempExt (Temperature extrapolate) or molExt (Molecule extrapolate)

    """
    if split_scenario not in ['random', 'tempExt', 'molExt']:
        msg = 'split_scenario must be one of following three: random, tempExt or molExt'
        raise ValueError(msg)

    df_input = pd.read_csv(overall_dataset_path, on_bad_lines='warn', sep=';')

    if split_scenario == 'random':
        train_df, test_df = train_test_split(df_input, test_size=0.2, random_state=42)

    elif split_scenario == 'tempExt':
        if smiles_columheader is None and temperature_columnheader is None:
            msg = 'String of column header names need to be provided'
            raise ValueError(msg)
        percentiles = df_input.groupby(smiles_columheader)[
            temperature_columnheader
        ].quantile(0.8)

        def assign_train_test(row) -> str:
            category = row[smiles_columheader]
            percentile_value = percentiles[category]
            if row[temperature_columnheader] > percentile_value:
                return 'test'
            return 'train'

        # Apply the function to each row to create a new 'split' column
        df_input['split'] = df_input.apply(assign_train_test, axis=1)

        # Split the dataframe into train and test sets
        train_df = df_input[df_input['split'] == 'train']
        test_df = df_input[df_input['split'] == 'test']

        # Drop the 'split' column as it's no longer needed
        train_df = train_df.drop(columns='split')
        test_df = test_df.drop(columns='split')

    elif split_scenario == 'molExt':
        if smiles_columheader is None:
            msg = 'String of column header names need to be provided'
            raise ValueError(msg)
        # train - test split by smiles (extrapolation to unseen molecules)
        unique_smiles = df_input[smiles_columheader].unique()
        train_smiles, test_smiles = train_test_split(
            unique_smiles, test_size=0.2, random_state=42
        )
        train_df = df_input[df_input[smiles_columheader].isin(train_smiles)]
        test_df = df_input[df_input[smiles_columheader].isin(test_smiles)]

    index = overall_dataset_path.find('data')
    if index != -1:  # Ensure the keyword exists in the string
        # Slice the string up to and including the keyword
        new_path = overall_dataset_path[: index + len('data')]

    save_path_test = new_path + '/03_model_input/' + model_name + '/Test/raw/raw.csv'
    save_path_train = new_path + '/03_model_input/' + model_name + '/Train/raw/raw.csv'

    save_directory_test = new_path + '/03_model_input/' + model_name + '/Test/raw'
    save_directory_train = new_path + '/03_model_input/' + model_name + '/Train/raw'

    os.makedirs(save_directory_test, exist_ok=True)  # noqa: PTH103
    os.makedirs(save_directory_train, exist_ok=True)  # noqa: PTH103

    train_df.to_csv(save_path_train, sep=';')
    test_df.to_csv(save_path_test, sep=';')
