import os
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from gmolprop import inference
from gmolprop.models.graph_neural_network import GNN
from gmolprop.pyg_molgraph import MolgraphDatalist
from gmolprop.utils import (
    analyze_mol_data,
    omegaconf_resolvers,  # noqa: F401
    utils,
)

model_catalog = {'GNN': GNN}


def resolve_model_path(model_path, ensemble_path):
    """Resolve a model path from an ensemble config, independent of the working directory.

    The ensemble configs list model paths such as ``./data/04_models/<model>/GNN/...``, which
    are relative to the gmolprop project directory. That directory contains the ensemble
    (``<project>/data/04_models/<model>/Ensemble/<run>``), so it is derived from the ensemble path.

    Parameters
    ----------
    model_path : str
        Model path from ``Ensemble.model_source_list``.
    ensemble_path : str
        Path of the ensemble run directory.

    Returns
    -------
    str
        The path inside the project directory if it exists there, otherwise ``model_path``
        unchanged (absolute paths and paths relative to the working directory keep working).
    """
    parents = Path(ensemble_path).resolve().parents
    if os.path.isabs(model_path) or len(parents) < 5:
        return model_path
    candidate = parents[4] / model_path
    return str(candidate) if candidate.exists() else model_path

class EnsemblePredictor:

    def __init__(
            self,
            ensemble_path,
            model_list=None
    ):
        self.path = ensemble_path
        self.model_list=model_list if not model_list is None else []
        self.cfg = None
        super().__init__()

        self.model_path_list = []
        if ensemble_path is None:
            msg = 'No <ensemble_path> path provided.'
            raise ValueError(msg)
        else:
            ensemble_cfg = utils.load_config(config_path=self.path)
            self.cfg = ensemble_cfg
            self.model_path_list = ensemble_cfg.Ensemble.model_source_list
            # not possible to provide custom cfg path for enesemble (should be in same dir)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_cfg = None
        for model_idx, model_path in enumerate(self.model_path_list):
            # Check model path
            #model_path = os.path.join("gmolprop", model_path)
            model_path = utils.check_model_path(resolve_model_path(model_path, ensemble_path))
            # Get config
            cfg = utils.load_config(model_path=model_path, config_path=None)
            if self.model_cfg is None:
                self.model_cfg = cfg
            # Setup model
            model = model_catalog[cfg.Model.type](**dict(cfg.Model))
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.to(device)
            self.model_list.append(model)

    def get_cfg(self):
        return self.cfg

    def get_model_cfg(self):
        return self.model_cfg

    def predict(self, datalist):
        ## Get data loader
        follow_batch = [f'x_{i}' for i in range(len(self.model_cfg.Data.smiles_columns))]
        dataloader = DataLoader(
            datalist, batch_size=self.model_cfg.Training.val_batch_size, follow_batch=follow_batch
        )
        prediction_mean, prediction_std, raw_prediction_mean, raw_prediction_std = (
            inference.infer_ensemble(
                dataloader=dataloader, model_list=self.model_list, cfg=self.cfg
            )
        )
        return prediction_mean


if __name__ == '__main__':
    model_path = "data/04_models/IL_AC/Ensemble/2025-06-27_10-52-29"
    smiles_list = [["CCC", "CCO"]]
    extra_input_list = [273]
    GNNPredictor = EnsemblePredictor(ensemble_path=model_path)
    cfg = GNNPredictor.get_model_cfg()
    ## Extract mol featurization from cfg
    mol_features = analyze_mol_data.get_mol_features_from_cfg(cfg)
    Datalist_generator = MolgraphDatalist(args=cfg.Data, mol_features=mol_features, without_target=True)
    datalist = Datalist_generator.get_datalist(smiles_list=smiles_list, extra_input_list=extra_input_list)
    print(GNNPredictor.predict(datalist))
