"""Contains custom OmegaConf resolvers, import this in your main script so hydra can load the config properly."""

import os

from omegaconf import OmegaConf

from gmolprop.utils.utils import get_dict_hash


def get_pre_transform(
    conv_type,
    num_input_smiles,
    multi_graph_layer,
    multi_graph_self_interaction,
    multi_graph_intra_features,
    multi_graph_inter_features,
):
    transforms = []  # first entry: transform name, second entry: args
    if conv_type == 'DMPNN':
        transforms.append({'name': 'dmpnn_transform', 'args': None})
    if num_input_smiles > 1 and multi_graph_layer == 'GNN':
        transforms.append(
            {
                'name': 'multi_graph_transform',
                'args': {
                    'self_interaction': multi_graph_self_interaction,
                    'intra_features': multi_graph_intra_features,
                    'inter_features': multi_graph_inter_features,
                },
            }
        )
    if len(transforms) == 0:
        return None
    return transforms


OmegaConf.register_new_resolver('dirname', lambda file: os.path.dirname(file))
OmegaConf.register_new_resolver('len', lambda lst: len(lst))
OmegaConf.register_new_resolver(
    'default_metric', lambda x: 'mse' if x == 'regression' else 'log_loss'
)
OmegaConf.register_new_resolver(
    'default_extra_metrics',
    lambda x: ['r2', 'mae']
    if x == 'regression'
    else ['balanced_accuracy', 'sensitivity', 'specificity'],
)
OmegaConf.register_new_resolver(
    'pre_transform',
    lambda conv_type,
    num_input_smiles,
    multi_graph_layer,
    multi_graph_self_interaction,
    multi_graph_intra_features,
    multi_graph_inter_features: get_pre_transform(
        conv_type,
        num_input_smiles,
        multi_graph_layer,
        multi_graph_self_interaction,
        multi_graph_intra_features,
        multi_graph_inter_features,
    ),
)
OmegaConf.register_new_resolver(
    'hash',
    lambda data, model, train, transf_learn: get_dict_hash(
        {**data, **model, **train, **transf_learn}
    )
    if transf_learn.active
    else get_dict_hash({**data, **model, **train}),
)
OmegaConf.register_new_resolver(
    'hash_expl',
    lambda data_path, hyperparameter: get_dict_hash(
        {'data_path': data_path, **hyperparameter}
    ),
)
