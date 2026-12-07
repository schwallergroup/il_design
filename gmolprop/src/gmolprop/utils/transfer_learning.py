import torch


def load_pretrained_params(model, pre_model_path):
    """Loads pretrained parameters to model.

    Parameters:
        model (torch.nn.Module): Model used in training.
        pre_model_path (str): Path of the pretrained model (if existent).

    Returns:
        torch.nn.Module: Model to which the parameters are loaded. Returns original model, if error occurs.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        model.load_state_dict(torch.load(pre_model_path, map_location=device))
        print(f'Pre-trained model loaded from {pre_model_path}')
    except Exception as e:
        print(f'Error loading the pre-trained model: {e}')
    return model


def freeze(model, args):
    """Freezes MPNN part of GNN. Processing on fingerprint is still updated.

    Parameters:
        model (torch.nn.Module): Model used in training process.
        args: Parameters defined below Transfer_learning in defaultconfig.yaml.

    Returns:
        model (torch.nn.Module): Model used in training process.
    """
    if args.freeze_mol_embedding:
        for param_name, param in model.named_parameters():
            # Freeze everything
            param.requires_grad = False
            # Unfreeze all layers not in mpnn part
            # if param_name[0:4] != "mpnn":
            if 'mpnn' not in param_name:
                param.requires_grad = True
    return model


def update_data_transformation_cfg(cfg, pre_cfg):
    if len(set(pre_cfg.Data.targets_transformation) - {'norm', 'None', None}) == 0:
        cfg.Data.targets_transformation = pre_cfg.Data.targets_transformation
        cfg.Data.target_norm_subtrahent = pre_cfg.Model.output_norm_subtrahent
        cfg.Data.target_norm_denumerator = pre_cfg.Model.output_norm_denumerator
    else:
        msg = 'Preloading target data transformation other than norm is not implemented yet.'
        raise NotImplementedError(msg)

    if pre_cfg.Data.graph_descriptors != cfg.Data.graph_descriptors:
        msg = f'Different graph descriptors were used in pretrainined ({pre_cfg.Data.graph_descriptors}) than specified for fine tuning ({cfg.Data.graph_descriptors}) which causes inconsistent model architectures. Please adjust the fine tuning config.'
        raise ValueError(msg)
    if len(set(pre_cfg.Data.descriptor_transformation) - {'norm', 'None', None}) == 0:
        cfg.Data.descriptor_transformation = pre_cfg.Data.descriptor_transformation
        cfg.Data.descriptor_norm_subtrahent = pre_cfg.Model.descriptor_norm_subtrahent
        cfg.Data.descriptor_norm_denumerator = pre_cfg.Model.descriptor_norm_denumerator
    else:
        msg = 'Preloading descriptor data transformation other than norm is not implemented yet.'
        raise NotImplementedError(msg)
    return cfg
