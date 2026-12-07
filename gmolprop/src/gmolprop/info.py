"""Collects and prints some info regarding python and package version und cuda availability."""

import logging
import os
import pprint
import socket
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import sklearn
import torch
import torch_geometric
import torch_scatter
import torch_sparse
import wandb

CPU_ONLY = False


def get_active_conda_env() -> str:
    """Returns the active conda environment."""
    return Path(sys.exec_prefix).parts[-1]


def is_pixi() -> bool:
    """Returns 'True' if environment is a pixi environment, 'False' otherwise."""
    return Path(sys.prefix).parts[-3] == '.pixi'


def get_info() -> object:
    """Generate an object which contains info values."""
    if CPU_ONLY:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''  # disable cuda support in torch

    return {
        'os': {
            'cwd': Path.cwd(),
        },
        'sys': {
            'version': sys.version,
            'executable': sys.executable,
            'platform': sys.platform,
        },
        'socket': {
            'hostname': socket.gethostname(),
        },
        'conda': {
            'environment': get_active_conda_env(),
            'is_pixi': is_pixi(),
        },
        'torch': {
            'cpu': (
                torch.cpu.is_available() if hasattr(torch.cpu, 'is_available') else None
            ),
            'cuda': {
                'is_available': torch.cuda.is_available(),
                'architectures': torch.cuda.get_arch_list(),
                'device_count': torch.cuda.device_count(),
            },
            'version': {
                'torch': torch.__version__,
                'cuda': torch.version.cuda,
                'cudnn:': torch.backends.cudnn.version(),
                'debug': torch.version.debug,
                'git_version': torch.version.git_version,
            },
            'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        },
        'package_versions': {
            'pandas': pd.__version__,
            'sklearn': sklearn.__version__,
            'torch': torch.__version__,
            'torch_geometric': torch_geometric.__version__,
            'torch_scatter': torch_scatter.__version__,
            'torch_sparse': torch_sparse.__version__,
            'wandb': wandb.__version__,
        },
    }


def log_info_values(log: Callable[[object, object], None]) -> None:
    """Log some info values to a provided logging.Logger.

    Args:
        log (Callable): An instance of logging.Logger to log the info values.

    """
    info = get_info()

    pp = pprint.PrettyPrinter(indent=2, width=120, sort_dicts=False)
    log(pp.pformat(info))


def create_console_logger() -> logging.Logger:
    """Create a logger with level 'INFO' which logs to stdout.

    Returns:
        logging.Logger: The created logger.

    """
    log = logging.getLogger(__name__)
    log.setLevel(logging.INFO)
    log.addHandler(logging.StreamHandler(sys.stdout))
    return log


if __name__ == '__main__':
    log = create_console_logger()
    log_info_values(log.info)
