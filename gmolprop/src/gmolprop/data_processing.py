import json
from abc import ABC

import torch
from torch.utils.data import ConcatDataset
from torch_geometric.data import InMemoryDataset
from torch_geometric.loader import DataLoader

from .utils import data_transform
from .utils.utils import json_convert_tensor_tolist


class PyGDataModule(ABC):
    """PyG DataModule that splits the dataset into three sets train, val and test.

    Args:
        dataset (torch.utils.data.Dataset): Dataset to be splitted.
        config (Config): Contains the parameters defined in defaultconfig.yaml.
    """

    raw_dataset: InMemoryDataset = None
    processed_dataset: InMemoryDataset = None

    train_dataset: InMemoryDataset = None
    val_dataset: InMemoryDataset = None
    test_dataset: InMemoryDataset = None

    def __init__(
        self,
        dataset,
        config,
        val_dataset=None,
        test_dataset=None,
        shuffle=True,
        split=True,
    ) -> None:
        super().__init__()
        self.config = config.Data
        self.raw_dataset = dataset
        self.raw_val_dataset = val_dataset
        self.raw_test_dataset = test_dataset
        self.is_shuffled = False

        # Follow batch
        self.follow_batch = [f'x_{i}' for i in range(len(self.config.smiles_columns))]
        self.__mask_targets()
        self.num_targets = self.raw_dataset.y[0].shape[0]
        self.processed_dataset = self.__transform_targets(self.raw_dataset.copy())
        if val_dataset:
            self.val_dataset = self.__transform_targets(val_dataset.copy())
            if self.raw_dataset.mol_features != self.raw_val_dataset.mol_features:
                msg = 'Mol features of train and val set differ.'
                raise ValueError(msg)
        if test_dataset:
            self.test_dataset = self.__transform_targets(test_dataset.copy())
            if self.raw_dataset.mol_features != self.raw_test_dataset.mol_features:
                msg = 'Mol features of train and test set differ.'
                raise ValueError(msg)
        self.mol_features = self.raw_dataset.mol_features

        # TODO: check weight_based with shuffling
        if shuffle:
            self.processed_dataset = self.processed_dataset.shuffle()
            self.is_shuffled = True

        if split:
            # Data split
            # Determine if weight-based splitting is configured
            weight_based_split = self.config.weight_based_split
            # Generate smiles_list if weight-based splitting is enabled
            smiles_list = None
            if weight_based_split:
                smiles_list = [data.smiles_mol_0 for data in self.processed_dataset]
            # Determine if weight-based splitting is configured

            if (val_dataset is not None) and (test_dataset is not None):
                self.train_dataset = self.processed_dataset
                # If val_dataset and test_dataset are provided, no splitting is needed
            elif (val_dataset is None) and (test_dataset is None):
                sum_fractions = (
                    self.config.train_fraction
                    + self.config.val_fraction
                    + self.config.test_fraction
                )
                if sum_fractions != 1:
                    msg = f'Sum of data split fraction is not 1 ({sum_fractions})'
                    raise ValueError(msg)
                self.train_dataset, self.val_dataset, self.test_dataset = (
                    data_transform.split_data(
                        dataset=self.processed_dataset,
                        train_fraction=self.config.train_fraction,
                        vali_fraction=self.config.val_fraction,
                        test_fraction=self.config.test_fraction,
                        weight_based_split=weight_based_split,
                        smiles_list=smiles_list,
                    )
                )
            elif val_dataset is None:
                sum_fractions = self.config.train_fraction + self.config.val_fraction
                if sum_fractions != 1:
                    msg = f'Sum of data split fraction is not 1 ({sum_fractions})'
                    raise ValueError(msg)
                self.train_dataset, self.val_dataset, _ = data_transform.split_data(
                    dataset=self.processed_dataset,
                    train_fraction=self.config.train_fraction,
                    vali_fraction=self.config.val_fraction,
                    test_fraction=0,
                    weight_based_split=weight_based_split,
                    smiles_list=smiles_list,
                )
            elif test_dataset is None:
                print(
                    'Warning: Validation set but not test set is defined. Training set is randomly split into training and test set.'
                )
                sum_fractions = self.config.train_fraction + self.config.test_fraction
                if sum_fractions != 1:
                    msg = f'Sum of data split fraction is not 1 ({sum_fractions})'
                    raise ValueError(msg)
                self.train_dataset, _, self.test_dataset = data_transform.split_data(
                    dataset=self.processed_dataset,
                    train_fraction=self.config.train_fraction,
                    test_fraction=self.config.test_fraction,
                    weight_based_split=weight_based_split,
                    smiles_list=smiles_list,
                )
        else:
            self.train_dataset = self.processed_dataset

        # Target data statistics
        if self.config.task_type == 'regression':
            train_stats = self.__calculate_continuous_stats(
                self.train_dataset.data.y, scores=['mean', 'std', 'min', 'max']
            )
            if self.val_dataset:
                val_stats = self.__calculate_continuous_stats(
                    self.val_dataset.data.y, scores=['mean', 'std', 'min', 'max']
                )
            else:
                val_stats = None
            if self.test_dataset:
                test_stats = self.__calculate_continuous_stats(
                    self.test_dataset.data.y, scores=['mean', 'std', 'min', 'max']
                )
            else:
                test_stats = None
        elif self.config.task_type == 'classification':
            train_stats = self.__calculate_classification_stats(
                self.train_dataset.data.y, scores=['class_distribution']
            )
            if self.val_dataset:
                val_stats = self.__calculate_continuous_stats(
                    self.val_dataset.data.y, scores=['mean', 'std', 'min', 'max']
                )
            else:
                val_stats = None
            val_stats = self.__calculate_classification_stats(self.val_dataset.data.y)
            if self.test_dataset:
                test_stats = self.__calculate_classification_stats(
                    self.test_dataset.data.y
                )
            else:
                test_stats = None
        self.data_statistics = {
            'Train': train_stats,
            'Val': val_stats,
            'Test': test_stats,
        }

        # Normalization for targets
        # Note that for classification target data transformation is not expected
        self.target_norm_subtrahent = torch.zeros(self.num_targets)
        self.target_norm_denumerator = torch.ones(self.num_targets)
        if self.config.targets_transformation is not None:
            if len(self.config.targets_transformation) != 0:
                if self.num_targets != len(self.config.targets_transformation):
                    msg = f'Num targets {self.num_targets} does not match the count of target transformations {self.config.targets_transformation}'
                    raise ValueError(msg)
                if self.config.task_type == 'regression':
                    for target_idx, target_transf in enumerate(
                        self.config.targets_transformation
                    ):
                        if target_transf is not None:
                            if 'norm' in target_transf:
                                # Data should be normalized on train data statistics only
                                if self.config.target_norm_subtrahent is not None:
                                    self.target_norm_subtrahent[target_idx] = (
                                        self.config.target_norm_subtrahent[target_idx]
                                    )
                                else:
                                    self.target_norm_subtrahent[target_idx] = (
                                        self.data_statistics['Train']['mean'][
                                            target_idx
                                        ]
                                    )

                                if self.config.target_norm_denumerator is not None:
                                    self.target_norm_denumerator[target_idx] = (
                                        self.config.target_norm_denumerator[target_idx]
                                    )
                                else:
                                    self.target_norm_denumerator[target_idx] = (
                                        self.data_statistics['Train']['std'][target_idx]
                                    )
                            else:
                                msg = f'Transformation {target_transf} is not implemented yet.'
                                raise NotImplementedError(msg)

                    self.__normalize_targets()
                elif any(t_t is not None for t_t in self.config.targets_transformation):
                    msg = f'Transformation {self.config.targets_transformation} for classification is not implemented yet.'
                    raise NotImplementedError(msg)

        # Normalization for descriptors
        # Note that for classification target data transformation is not expected
        self.descriptor_norm_subtrahent = torch.zeros(
            len(self.config.graph_descriptors)
        )
        self.descriptor_norm_denumerator = torch.ones(
            len(self.config.graph_descriptors)
        )
        if self.config.descriptor_transformation is not None:
            if len(self.config.descriptor_transformation) != 0:
                if len(self.config.graph_descriptors) != len(
                    self.config.descriptor_transformation
                ):
                    msg = f'Num descirptor {self.num_targets} does not match the count of target transformations {self.config.targets_transformation}'
                    raise ValueError(msg)
                descriptor_data = torch.cat(
                    [
                        self.train_dataset.data[f'graph_descriptor_{s_idx}']
                        for s_idx in range(len(self.config.smiles_columns))
                    ],
                    dim=0,
                )
                for descriptor_idx, descriptor_transf in enumerate(
                    self.config.descriptor_transformation
                ):
                    if descriptor_transf is not None:
                        if 'norm' in descriptor_transf:
                            # Data should be normalized on train data statistics only
                            if self.config.descriptor_norm_subtrahent is not None:
                                self.descriptor_norm_subtrahent[descriptor_idx] = (
                                    self.config.descriptor_norm_subtrahent[
                                        descriptor_idx
                                    ]
                                )
                            else:
                                self.descriptor_norm_subtrahent[descriptor_idx] = (
                                    self.__calculate_continuous_stats(
                                        descriptor_data[:, descriptor_idx].view(-1, 1),
                                        scores=['mean'],
                                    )['mean'][0]
                                )

                            if self.config.descriptor_norm_denumerator is not None:
                                self.descriptor_norm_denumerator[descriptor_idx] = (
                                    self.config.descriptor_norm_denumerator[
                                        descriptor_idx
                                    ]
                                )
                            else:
                                self.descriptor_norm_denumerator[descriptor_idx] = (
                                    self.__calculate_continuous_stats(
                                        descriptor_data[:, descriptor_idx].view(-1, 1),
                                        scores=['std'],
                                    )['std'][0]
                                )
                        else:
                            msg = f'Transformation {descriptor_transf} is not implemented yet.'
                            raise NotImplementedError(msg)

            self.__normalize_descriptor()

        # Data info
        self.num_node_features = self.train_dataset.x_0[0].shape[0]
        self.num_edge_features = self.train_dataset.edge_attr_0[0].shape[0]
        self.num_targets = self.train_dataset.y[0].shape[0]

        if config.verbose:
            print(f'\n---> Dataset from {self.config.path}')
            if config.Data.val_path:
                print(f'---> Validation dataset from {self.config.val_path}')
            if config.Data.test_path:
                print(f'---> Test dataset from {self.config.test_path}')
            print(f'\n---> Train on targets: {self.config.targets_to_train}')
            if config.task_type == 'regression':
                print(
                    f'---> Values used for target normalization -> Subtrahent: {self.target_norm_subtrahent}, Denumerator: {self.target_norm_denumerator}'
                )
            train_set_len = len(self.train_dataset)
            val_set_len = len(self.val_dataset) if self.val_dataset is not None else 0
            test_set_len = (
                len(self.test_dataset) if self.test_dataset is not None else 0
            )
            print(
                f'---> Training data #: {train_set_len}, Validation data #: {val_set_len}, Test set: {test_set_len} (random seed - {config.random_seed})'
            )
            print(
                f'---> Training is based on {self.num_node_features!s} atom features and {self.num_edge_features!s} edge features and {len(self.config.graph_descriptors)!s} descriptors for a molecule.'
            )
            if len(self.config.graph_descriptors) > 0:
                print(
                    f'---> Values used for normalization of descriptors - > Subtrahent {self.descriptor_norm_subtrahent}, Denumerator {self.descriptor_norm_denumerator}.'
                )
            torch.set_printoptions(profile='full')
            # print(f"---> Active node features indices: {torch.max(self.train_dataset.data.x,dim=0).values.tolist()}")
            # print(f"---> Active edge features indices: {torch.max(self.train_dataset.data.edge_attr, dim=0).values.tolist()}")
            print('\n---> Train data stats: ')
            print(
                json.dumps(
                    self.data_statistics['Train'],
                    indent=4,
                    default=json_convert_tensor_tolist,
                )
            )
            print('---> Validation data stats: ')
            print(
                json.dumps(
                    self.data_statistics['Val'],
                    indent=4,
                    default=json_convert_tensor_tolist,
                )
            )
            print('---> Test data stats: ')
            print(
                json.dumps(
                    self.data_statistics['Test'],
                    indent=4,
                    default=json_convert_tensor_tolist,
                )
            )
            print('\n... finished loading of dataset and data preprocessing.')

    def update_config_w_data_features(self, config):
        """Adds num node and edge features to the config.

        Parameters:
            config (Config): Config file that is updated.

        Returns:
            Config: Updated config file.
        """
        config.save_dir = str(
            config.save_dir
        )  # avoid changing hash in save_dir due to updated config (cf. omegaconf_resolvers hash)
        config.Model.num_input_smiles = len(self.config['smiles_columns'])
        config.Model.num_node_features = self.num_node_features
        config.Model.num_edge_features = self.num_edge_features
        config.Model.input_featurization_atom = self.mol_features['atom'].to_yaml()
        config.Model.input_featurization_bond = self.mol_features['bond'].to_yaml()
        if (
            any(
                self.target_norm_subtrahent
                != torch.zeros(self.target_norm_subtrahent.shape[0])
            )
            or any(
                self.target_norm_denumerator
                != torch.ones(self.target_norm_denumerator.shape[0])
            )
            != 1
        ):
            config.Model.output_norm_subtrahent = self.target_norm_subtrahent.tolist()
            config.Model.output_norm_denumerator = self.target_norm_denumerator.tolist()
        if (
            any(
                self.descriptor_norm_subtrahent
                != torch.zeros(self.descriptor_norm_subtrahent.shape[0])
            )
            or any(
                self.descriptor_norm_denumerator
                != torch.ones(self.descriptor_norm_denumerator.shape[0])
            )
            != 1
        ):
            config.Model.descriptor_norm_subtrahent = (
                self.descriptor_norm_subtrahent.tolist()
            )
            config.Model.descriptor_norm_denumerator = (
                self.descriptor_norm_denumerator.tolist()
            )
        return config

    def __mask_targets(self) -> None:
        # Select target columns to be trained on
        if (self.config.targets_to_train is not None) and (
            self.config.targets_to_train != self.config.target_columns
        ):
            target_mask = []
            for target_v in self.config.target_columns:
                if target_v in self.config.targets_to_train:
                    target_mask.append(True)
                else:
                    target_mask.append(False)
            self.raw_dataset.data.y = self.raw_dataset.data.y[:, target_mask]

    def __transform_targets(self, dataset):
        # General data transformation
        if self.config.targets_transformation is not None:
            for target_idx, target_transf in enumerate(
                self.config.targets_transformation
            ):
                if target_transf is not None and 'log' in target_transf:
                    dataset.data.y[:, target_idx] = data_transform.log_transform(
                        self.dataset.data.y[:, target_idx]
                    )
                    self.config.targets_to_train[target_idx] += '-log'
        return dataset

    def __calculate_continuous_stats(self, dataset_attr, scores=None):
        if scores is None:
            scores = ['mean', 'std']
        stats_dict = {}
        for target_idx in range(dataset_attr.shape[1]):
            target_i_data_y = dataset_attr[:, target_idx]
            target_i_data_y = target_i_data_y[torch.isfinite(target_i_data_y)]
            if target_i_data_y.shape[0] == 0:
                return None
            # Filter data (if data point is not avilable in real data, it should have "inf" as value)
            if 'mean' in scores:
                if target_idx == 0:
                    stats_dict['mean'] = torch.tensor([])
                stats_dict['mean'] = torch.cat(
                    (stats_dict['mean'], torch.mean(target_i_data_y).view(-1))
                )
            if 'std' in scores:
                if target_idx == 0:
                    stats_dict['std'] = torch.tensor([])
                stats_dict['std'] = torch.cat(
                    (stats_dict['std'], torch.std(target_i_data_y).view(-1))
                )
            if 'min' in scores:
                if target_idx == 0:
                    stats_dict['min'] = torch.tensor([])
                stats_dict['min'] = torch.cat(
                    (stats_dict['min'], torch.min(target_i_data_y).view(-1))
                )
            if 'max' in scores:
                if target_idx == 0:
                    stats_dict['max'] = torch.tensor([])
                stats_dict['max'] = torch.cat(
                    (
                        stats_dict['max'],
                        torch.max(
                            target_i_data_y[torch.isfinite(target_i_data_y)]
                        ).view(-1),
                    )
                )

        return stats_dict

    def __calculate_classification_stats(self, dataset_attr, scores=None):
        if scores is None:
            scores = ['class_distribution']
        stats_dict = {}
        for target_idx in range(dataset_attr.shape[1]):
            target_i_data_y = dataset_attr[:, target_idx]
            target_i_data_y = target_i_data_y[torch.isfinite(target_i_data_y)]
            if target_i_data_y.shape[0] == 0:
                return None
            if 'class_distribution' in scores:
                if target_idx == 0:
                    stats_dict['class_distribution'] = []
                # iterate through all classes
                for class_v in range(int(torch.max(target_i_data_y).item()) + 1):
                    if class_v == 0:
                        stats_dict['class_distribution'].append(torch.tensor([]))
                    stats_dict['class_distribution'][target_idx] = torch.cat(
                        (
                            stats_dict['class_distribution'][target_idx],
                            torch.sum(target_i_data_y == class_v).view(-1),
                        )
                    )

        return stats_dict

    def __normalize_targets(self) -> None:
        # Specific data transformation (Standardization should not include target values from test set)
        for target_idx, target_transf in enumerate(self.config.targets_transformation):
            if target_transf is not None:
                if 'norm' in target_transf:
                    self.train_dataset.data.y[:, target_idx] = (
                        data_transform.standardize(
                            self.train_dataset.data.y[:, target_idx],
                            self.target_norm_subtrahent[target_idx],
                            self.target_norm_denumerator[target_idx],
                        )
                    )
                    if self.val_dataset:
                        self.val_dataset.data.y[:, target_idx] = (
                            data_transform.standardize(
                                self.val_dataset.data.y[:, target_idx],
                                self.target_norm_subtrahent[target_idx],
                                self.target_norm_denumerator[target_idx],
                            )
                        )
                    if self.test_dataset:
                        self.test_dataset.data.y[:, target_idx] = (
                            data_transform.standardize(
                                self.test_dataset.data.y[:, target_idx],
                                self.target_norm_subtrahent[target_idx],
                                self.target_norm_denumerator[target_idx],
                            )
                        )
                else:
                    msg = f'{target_transf} not implemented yet.'
                    raise NotImplementedError(msg)

    def __normalize_descriptor(self) -> None:
        # Specific data transformation (Standardization should not include descriptor values from test set)
        for descriptor_idx, descriptor_transf in enumerate(
            self.config.descriptor_transformation
        ):
            if descriptor_transf is not None:
                if 'norm' in descriptor_transf:
                    for s_idx in range(len(self.config.smiles_columns)):
                        self.train_dataset.data[f'graph_descriptor_{s_idx}'][
                            :, descriptor_idx
                        ] = data_transform.standardize(
                            self.train_dataset.data[f'graph_descriptor_{s_idx}'][
                                :, descriptor_idx
                            ],
                            self.descriptor_norm_subtrahent[descriptor_idx],
                            self.descriptor_norm_denumerator[descriptor_idx],
                        )
                        if self.val_dataset:
                            self.val_dataset.data[f'graph_descriptor_{s_idx}'][
                                :, descriptor_idx
                            ] = data_transform.standardize(
                                self.val_dataset.data[f'graph_descriptor_{s_idx}'][
                                    :, descriptor_idx
                                ],
                                self.descriptor_norm_subtrahent[descriptor_idx],
                                self.descriptor_norm_denumerator[descriptor_idx],
                            )
                        if self.test_dataset:
                            self.test_dataset.data[f'graph_descriptor_{s_idx}'][
                                :, descriptor_idx
                            ] = data_transform.standardize(
                                self.test_dataset.data[f'graph_descriptor_{s_idx}'][
                                    :, descriptor_idx
                                ],
                                self.descriptor_norm_subtrahent[descriptor_idx],
                                self.descriptor_norm_denumerator[descriptor_idx],
                            )
                else:
                    msg = f'{descriptor_transf} not implemented yet.'
                    raise NotImplementedError(msg)

    def get_raw_dataloader(self, batch_size=64):
        return DataLoader(
            self.raw_dataset, batch_size=batch_size, follow_batch=self.follow_batch
        )

    def get_train_dataloader(self, batch_size=64, seed=None, shuffle=True):
        if shuffle is True and seed is None:
            print('Warning: Train dataloader is shuffled but not seed provided.')
        return DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=True,
            worker_init_fn=seed,
            follow_batch=self.follow_batch,
        )

    def get_val_dataloader(self, batch_size=64):
        if self.val_dataset is None:
            return None
        return DataLoader(
            self.val_dataset, batch_size=batch_size, follow_batch=self.follow_batch
        )

    def get_test_dataloader(self, batch_size=64):
        if self.test_dataset is None:
            return None
        return DataLoader(
            self.test_dataset, batch_size=batch_size, follow_batch=self.follow_batch
        )

    def get_joint_dataloader(
        self,
        use_traindata=True,
        use_valdata=True,
        use_testdata=True,
        unique_index=False,
    ):
        """Extracts data from the initial datamodule for usage in explainability."""
        if not any([use_traindata, use_valdata, use_testdata]):
            msg = 'Nothing to join. All use_<*>data arguments are set to False.'
            raise ValueError(msg)

        dataset = self.train_dataset if use_traindata else None
        val_dataset = self.val_dataset if use_valdata else None
        test_dataset = self.test_dataset if use_testdata else None

        if unique_index:
            for ds, idx_add in zip(
                [dataset, val_dataset, test_dataset],
                ['train', 'val', 'test'],
                strict=False,
            ):
                if ds is not None:
                    ds.data.idx = [idx + f'_{idx_add}' for idx in ds.data.idx]

        explainability_dataset = ConcatDataset(
            [i for i in [dataset, val_dataset, test_dataset] if i is not None]
        )
        return DataLoader(
            explainability_dataset, batch_size=1, follow_batch=self.follow_batch
        )
