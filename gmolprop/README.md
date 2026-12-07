# **GMoLprop**: Graph machine learning based molecular property prediction

This is the GitLab project for the GNN tool for *molecular and mixture property prediction* which is

- a [research project](https://chemengml.org/research-projects) of the [SPP 2331 - Machine Learning in Chemical Engineering](https://chemengml.org/)
- developed at [AVT.SVT](https://www.avt.rwth-aachen.de/cms/avt/forschung/~ioaf/systemverfahrenstechnik/) ([RWTH Aachen University](https://www.rwth-aachen.de/))
- maintained by [Jan Pavšek](https://www.avt.rwth-aachen.de/cms/AVT/Die-AVT/Team/AlleMitarbeiter/~bkwtsi/Pavsek-Jan/) and [René Görgen](https://www.avt.rwth-aachen.de/cms/AVT/Die-AVT/Team/AlleMitarbeiter/~bhojiz/Goergen-Rene/).

Thank you for using the *beta* version of this repository! If you encounter any issues, have concerns or comments, please communicate them by sending an email to <molprop@avt.rwth-aachen.de>.

![Model_structure](docs/images/GNN_structure.png)

## Applications

### For the code used in the following work, please switch to the tag [v0.1.0](https://git.rwth-aachen.de/avt-svt/public/gmolprop/-/tree/v0.1.0?ref_type=tags) on the [`release`](https://git.rwth-aachen.de/avt-svt/public/gmolprop/-/tree/release?ref_type=heads) branch

* Pavšek, J., Mitsos, A., Dahmen, M., Tan, T. X. & Rittig, J. G. (2025) **[DeepEOSNet: capturing the dependency on thermodynamic state in property prediction tasks](https://arxiv.org/abs/2509.17018)**. arXiv preprint arXiv:2509.17018

### For the code used in the following work on federated learning, please switch to the [`fed_learn`](https://git.rwth-aachen.de/avt-svt/public/gmolprop/-/tree/fed_learn?ref_type=heads) branch:

* Rittig, J. G. & Kortmann, C., (2025). **[Federated Learning from Molecules to Processes: A Perspective](https://arxiv.org/abs/2506.18525)**. arXiv preprint arXiv:2506.18525

### For the code used in the following applications, please switch to the [`main`](https://git.rwth-aachen.de/avt-svt/public/gmolprop/-/tree/main?ref_type=heads) branch:

* Schweidtmann, A. M., Rittig, J. G., König, A., Grohe, M., Mitsos, A., & Dahmen, M. (2020). **[Graph neural networks for prediction of fuel ignition quality](https://doi.org/10.1021/acs.energyfuels.0c01533)**. Energy & fuels, 34(9), 11395-11407.

* Rittig, J. G., Gao, Q., Dahmen, M., Mitsos, A., & Schweidtmann, A. M. (2022). **[Graph neural networks for the prediction of molecular structure-property relationships](https://doi.org/10.48550/arXiv.2208.04852)**. arXiv preprint arXiv:2208.04852.

* Rittig, J. G., Ritzert, M., Schweidtmann, A. M., Winkler, S., Weber, J. M., Morsch, P., Heufer, A., Grohe, M., Mitsos, A, & Dahmen, M. (2023). **[Graph machine learning for design of high‐octane fuels](https://doi.org/10.1002/aic.17971)**. AIChE Journal, 69(4), e17971.

* Rittig, J. G., Ben Hicham, K., Schweidtmann, A. M., Dahmen, M., & Mitsos, A. (2023). **[Graph neural networks for temperature-dependent activity coefficient prediction of solutes in ionic liquids](https://doi.org/10.1016/j.compchemeng.2023.108153)**. Computers & Chemical Engineering, 171, 108153.

* Rittig, J. G., Felton, K. C., Lapkin, A. A., & Mitsos, A. (2023). **[Gibbs–Duhem-informed neural networks for binary activity coefficient prediction](https://doi.org/10.1039/D3DD00103B)**. Digital Discovery.

* Schweidtmann, A. M., Rittig, J. G., Weber, J. M., Grohe, M., Dahmen, M., Leonhard, K., & Mitsos, A. (2023). **[Physical pooling functions in graph neural networks for molecular property prediction](https://doi.org/10.1016/j.compchemeng.2023.108202)**. Computers & Chemical Engineering, 172, 108202.


## Installation

### Required packages

The code is built upon following Python (Conda) packages, which must be installed before executing it:

| Package Name                          | Website Link                                             | GitHub Link                                              |
|----------------------------------------|---------------------------------------------------------|----------------------------------------------------------|
| PyTorch                               | [pytorch.org](https://pytorch.org/)                     | [GitHub](https://github.com/pytorch/pytorch)             |
| PyG (PyTorch Geometric)                | [pyg.org](https://pyg.org/)                             | [GitHub](https://github.com/rusty1s/pytorch_geometric)   |
| PyTorch Scatter                        | [pytorch-scatter.readthedocs.io](https://pytorch-scatter.readthedocs.io/) | [GitHub](https://github.com/rusty1s/pytorch_scatter)     |
| PyTorch Sparse                         | [pytorch_sparse (GitHub)](https://github.com/rusty1s/pytorch_sparse) | [GitHub](https://github.com/rusty1s/pytorch_sparse)      |
| RDKit: Open-Source Cheminformatics     | [rdkit.org](https://www.rdkit.org/)                     | [GitHub](https://github.com/rdkit/rdkit)                 |
| Weights & Biases (wandb, W&B)          | [wandb.ai](https://wandb.ai)                            | [GitHub](https://github.com/wandb/wandb)                                                        |
| Hydra                                  | [hydra.cc](https://hydra.cc/)                           | [GitHub](https://github.com/facebookresearch/hydra)      |

### Pixi by prefix.dev

We recommend setting up a [Pixi](https://pixi.sh/) environment using the two provided Pixi project/manifest files

  - `pixi.toml` (defines the desired specifications and constraints for a minimal set of direct dependencies) and
  - `pixi.lock` (captures the resolved concrete package versions of all direct dependencies and their subpackages).

This ensures a reproducible and consistent setup for all required dependencies.

In this project, [Pixi](https://pixi.sh/) entirely replaces [Conda](https://docs.conda.io/projects/conda) for package, dependency, and environment management tasks. All environment management, dependency installation, and related workflows are handled via *Pixi*. As a result, Conda-specific files such as *env.yml* or *environment.yml* are no longer provided or maintained.

#### Installation

Install [Pixi by prefix.dev](https://pixi.sh/) according to its [Installation](https://pixi.sh/latest/installation/) section:

| Platform         | Installation Command                                                                              |
|------------------|---------------------------------------------------------------------------------------------------|
| Linux & macOS    | `curl -fsSL https://pixi.sh/install.sh \| sh`                                                      |
| Windows          | `powershell -ExecutionPolicy ByPass -c "irm -useb https://pixi.sh/install.ps1 \| iex"`             |

#### Environments

The provided pixi project configuration consists of five environments for the platforms **win-64** and **linux-64**:

| Environment | win-64 | linux-64 | Description                                     |
|-------------|--------|----------|-------------------------------------------------|
| **default**     | ✅     | ✅       | Contains different package managment tools: *conda*, *mamba*, *micromamba* and *pip* which are utilized in tests and during development. |
| **cpu**         | ✅     | ✅       | A CPU-only environment for running workloads without GPU acceleration across Windows and Linux. |
| **cpu-dev**     | ✅     | ✅       | CPU environment based on the environment **cpu**, configured for development; includes additional packages for development like [pytest](https://docs.pytest.org/) or [ruff](https://docs.astral.sh/ruff/). |
| **cuda**        | ❓     | ✅       | GPU-accelerated environment using NVIDIA CUDA on Linux systems; not tested on Windows; works also on CPU. |
| **cuda-dev**    | ❓     | ✅       | GPU-accelerated environment based on the environment **cuda**, configured for development; includes additional packages for development like [pytest](https://docs.pytest.org/) or [ruff](https://docs.astral.sh/ruff/). |

Packages in these environments are obtained exclusively through the **conda-forge** channel, deliberately  avoiding packages from the "defaults" channel to address licensing concerns.

### Clone this repository

After the installation of *Pixi*, **clone** this [git](https://git-scm.com/) repository from GitLab:

- `git clone` the git repository
  - **Clone with SSH**: `git clone git@git.rwth-aachen.de:<path>/<to>/<group>/<project_name>.git` **or**
  - **Clone with HTTPS**: `git clone https://git.rwth-aachen.de/<path>/<to>/<group>/<project_name>.git`
  - ℹ️ Replace the URL with the repository you want to clone. Click the `Code` button on the top-right of this page to copy the URL for cloning with **HTTPS** or **SSH**.
- Change directory (`cd`) to the cloned git project folder: `cd <project_name>`

### (optional) VSCode

To run and debug the code in VSCode follow these steps:

- Open [VSCode](https://code.visualstudio.com/).
- Install the [Python extension(s)](https://marketplace.visualstudio.com/items?itemName=ms-python.python).
- `File` -> `Open folder...` -> Select the git project folder `<project_name>`
- Install the desired environment in a terminal: `pixi install -e <environment>`
    - Replace `<environment>` with the name of the environment you want to use (see the [table above](#environments) for available environments).  
- Select the Python interpreter from the previously installed *Pixi* environment:
    - `Ctrl`+`Shift`+`P` -> `Python: Select Interpreter` -> e.g.: `Python 3.13.5 ('cuda-dev': Pixi) /rwthfs/rz/cluster/home/ab123456/gmolprop/develop/....`

## File and Folder structure

This repository contains following files and folders (⚠️ incomplete!):

- [.vscode/](.vscode): Project-specific [VSCode](https://code.visualstudio.com/) settings, recommended extensions, and launch configurations to streamline development.
- [configs/](configs): [Hydra](https://hydra.cc/) configuration files that manage experiment settings; each corresponds to datasets located in the [data](data) directory. 
- [data/](data): Contains directories for all datasets, model outputs, and results analyses used or generated by the project.
- [doc/](doc): Source files for [Sphinx](https://www.sphinx-doc.org/) documentation, enabling automated API and project documentation builds.
- [logs/](logs): Log files from runs on high-performance computing systems (HPC); see the execution script [train.sh](train.sh) for details.
- [notebooks/](notebooks): Collection of Jupyter notebooks.
- [src/](src): Source package root; contains the single top-level import package `gmolprop`
  - [gmolprop/](src/gmolprop): Core library source code.
    - [utils/](src/gmolprop/utils): General-purpose utility functions reused throughout the codebase.
- [gitlab-ci/](gitlab-ci): GitLab CI/CD pipeline configuration files defining the automated build and test workflows, referenced by the main configuration file [.gitlab-ci.yml](.gitlab-ci.yml).
- [tests/](tests]): Test suite executable with [PyTest](https://docs.pytest.org/) to verify code correctness and stability.
- [.gitlab-ci.yml](.gitlab-ci.yml): Main configuration file for the GitLab CI/CD pipeline.
- [train.sh](train.sh): A [Slurm](https://slurm.schedmd.com/) batch script for model training, submitted to the Slurm workload manager using the [sbatch](https://slurm.schedmd.com/sbatch.html) command.

## Usage

⚠️ Before executing any of the commands below, make sure your desired Pixi environment ([see above](#environments)) is activated:

    pixi shell -e <environment>

With **CUDA-support** to run on a GPU, e.g. on a High-Performance-Cluster (HPC):

    pixi shell -e cuda-dev

Or **CPU-ONLY**, e.g. for local testing without CUDA/GPU:

    pixi shell -e cpu-dev

The provided environments directly include the `gmolprop` package (installed in editable mode) which offers functionality for both `train` and `predict`.

### Training

For **training** the GNN model(s), please install the required environment ([see above](#environments)) and then execute following steps:

* Add your data set in csv-format to `data/03_model_input/<your_data_folder>/Train/raw.csv` (optional: add `/Val/raw.csv` and/or `/Test/raw.csv`).
* Set up your configuration in `configs/<config_name>.yaml` (note that `defaultconfig.yaml` contains default settings). 
* Start training your models with:

  For training a **single** GNN model:

      python -m gmolprop.train_single_model --config-name <config_name>

  Or for training an **ensemble** of GNN models:

      python -m gmolprop.train_ensemble_model --config-name <config_name>


Additionally, you may use one of the following provided data sets to replace `<config_name>`: 

- **BioDeg**
- **IL_AC**
- **IQT_MON_RON**
- **Tb**

For the following config files, the dataset is confidential and therefore not provided:

- **Vapor_pressure_NIST**
- **Vapor_pressure_NIST_sTpm**
- **MolarVolumeMix_NIST**

### Prediction

For making **predictions** using a pre-trained GNN model, simply run the `prediction.py` script  in the repository with the desired parameters.

For predicting a molecular property with a **single** GNN model:

    python -m gmolprop.predict --SMILES <SMILES_string> --model_path <model_path>

Or for prediciting a molecular property with an **ensemble** of GNN models:

    python -m gmolprop.predict --SMILES <SMILES_string> --ensemble_path <ensemble_path>

### Tests

Multiple tests are provided which can simply be executed by calling:

    pytest

## Authors and acknowledgment

We appreciate everyone who has contributed to the project; without their support, it would not have been possible.

- The [DFG (Deutsche Forschungsgemeinschaft)](https://www.dfg.de/en) who funded the project 466417970 –
within the Priority Programme [SPP 2331 - Machine Learning in Chemical Engineering](https://chemengml.org/).
- [Jan Rittig](mailto:jan.rittig@rwth-aachen.de) who implemented the original version of [GMoLprop](https://git.rwth-aachen.de/avt-svt/public/gmolprop/-/tree/main?ref_type=heads) (the original version is accessible in the `main` branch)

### RWTH High-Performance Computing (HPC) cluster **CLAIX**

Computations were performed with computing resources granted by [RWTH Aachen University](https://www.rwth-aachen.de/).

### RWTH GitLab

We appreciate the provisioning and support of the [GitLab platform](https://git.rwth-aachen.de/) of the [RWTH Aachen University](https://www.rwth-aachen.de/).


## How to cite this work

Please cite our works if you use this code:

Overview and tutorial:

```
@misc{Rittig.2022,
 author = {Rittig, Jan G. and Gao, Qinghe and Dahmen, Manuel and Mitsos, Alexander and Schweidtmann, Artur M.},
 title = {Graph neural networks for the prediction of molecular structure-property relationships},
 year = {2022},
 howpublished = {arXiv preprint arXiv:2208.04852},
}
```

Please also refer to the corresponding packages that we use:

Pytorch Geomteric (PyG):

```
@inproceedings{Fey/Lenssen/2019,
  title={Fast Graph Representation Learning with {PyTorch Geometric}},
  author={Fey, Matthias and Lenssen, Jan E.},
  booktitle={ICLR Workshop on Representation Learning on Graphs and Manifolds},
  year={2019},
}
```

RDKit:

```
@misc{rdkit,
 author = {{Greg Landrum}},
 title = {RDKit: Open-Source Cheminformatics},
 url = {http://www.rdkit.org}
}
```
