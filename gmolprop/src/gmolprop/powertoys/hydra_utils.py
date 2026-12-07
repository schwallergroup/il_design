"""Extends the Hydra (hydra-core) package."""

import threading
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from gmolprop.powertoys.pathlib_utils import get_latest_folder
from gmolprop.training_type import TrainingType

lock = threading.Lock()


def compose_hydra_config(config_name: str, config_path: Path) -> DictConfig:
    with lock:  # fixes multithreading issues due to concurrent request from web service
        config_path = config_path.absolute()
        with initialize_config_dir(config_dir=str(config_path)):
            cfg = compose(config_name=config_name)
    return cfg


def get_latest_model_path_by_cfg(
    training_type: TrainingType, cfg: DictConfig, models_path: Path
) -> Path:
    path = models_path / cfg.task_name
    match training_type:
        case TrainingType.SINGLE_MODEL:
            path /= 'GNN'
        case TrainingType.ENSEMBLE_MODEL:
            path /= 'Ensemble'
        case _:
            msg = f'Unknown TrainingType.{training_type.name}'
            raise NotImplementedError(msg)
    return get_latest_folder(path)


def get_latest_model_path(
    training_type: TrainingType, config_name: str, config_path: Path, models_path: Path
) -> Path:
    cfg = compose_hydra_config(config_name, config_path)
    return get_latest_model_path_by_cfg(training_type, cfg, models_path)
