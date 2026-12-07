# il_design

Graph neural network (GNN) ensembles that predict the activity coefficient at infinite dilution of a solute in an ionic liquid, ln γ∞, as a function of temperature.

This repository belongs to the article

> M. L. Alcantara, J. Fabian, J. G. Rittig, R. P. Soares, P. Schwaller, F. H. B. Sosa, J. A. P. Coutinho, *Predicting infinite-dilution activity coefficients in ionic liquids: The successes and failures of COSMO-RS, COSMO-SAC and a graph neural network*. The journal reference and the DOI will be added on publication.

It holds the GNN that was retrained for the article: the training data, the cross-validation splits, the trained networks and the code to predict, evaluate and retrain. The data set, its sources and curation, and the discussion of the results are in the article. [`MODEL_CARD.md`](MODEL_CARD.md) summarizes the model and its limits.

## Installation

The network weights are stored with Git LFS.

```bash
git lfs install
git clone https://github.com/schwallergroup/il_design.git
cd il_design
conda env create -f env.yaml
conda activate il_design
pip install -e gmolprop
```

`env.yaml` installs the CPU builds (macOS arm64 and Linux x86_64). For CUDA on Linux, follow the comment at the top of `env.yaml`.

## Predict

```bash
python predict_gamma.py examples/predict_gamma_input.csv predictions.csv
```

The input file needs the columns `Cation_SMILES`, `Anion_SMILES`, `Solute_SMILES` and `T_K` (temperature in K). The output adds `ln_gamma_pred`, `std_between_networks`, `ensemble` and `gamma_pred`. For the example input it should match `examples/predict_gamma_output.csv` to about 1e-4.

By default the ten ensembles of the random split are averaged. `--partition N` uses only ensemble N. The script warns for temperatures outside the range of the training data.

## Data, splits and models

Everything is in `gmolprop/data/`.

- `03_model_input/IL_article/raw.csv`: the training data, one row per measurement. It has the SMILES and names of the ionic liquid and the solute, the temperature, γ∞ (`IDAC`), ln γ∞ (`Ln_IDAC_Exp`, the training target) and the number of the literature source (`Ref_id`).
- `03_model_input/IL_article/split*/`: the Train and Test file of every fold. `split.py` shows how the folds were made. The published folders are the reference, since a re-run can give a different group split.
- `04_models/`: one ensemble of ten networks per split and fold.
- `06_analysis/`: the evaluation script and its outputs (test predictions, metrics per fold, parity plots).

Three 10-fold splits are used:

| Split | Held out | Split folders | Models | Config |
|---|---|---|---|---|
| random | rows at random | `split_<i>` | `IL_article_<i>` | `configs/IL_article.yaml` |
| group | ionic liquid-solute pairs, with all their temperatures | `split_group_<i>` | `IL_article_group_<i>` | `configs/IL_article_group.yaml` |
| IL | ionic liquids, with all their solutes and temperatures | `split_IL_<i>` | `IL_article_ILsplit_<i>` | `configs/IL_article_ILsplit.yaml` |

## Results

Test errors in ln γ∞ over all test points of a split. Every point is predicted by the ensemble that did not see it in training.

| Split | MAE | RMSE | R² |
|---|---|---|---|
| random | 0.047 | 0.109 | 0.996 |
| group | 0.084 | 0.183 | 0.990 |
| IL | 0.269 | 0.418 | 0.946 |

In the IL split, the three ionic liquids that contain Al, Sb or Si are never in a test set, so that every training set contains every atom type. To recompute the table and the other outputs:

```bash
python gmolprop/data/06_analysis/analysis_IL_article.py
```

## Retrain

```bash
cd gmolprop
python -m gmolprop.train_ensemble_model --config-name IL_article Data.split=1
```

`--config-name` selects the split (see the table above) and `Data.split` the fold (1 to 10). A new run is written to `data/04_models/<model>/Ensemble/<timestamp>`. `predict_gamma.py` and the evaluation script expect one run per model folder, so move the published run away before using a retrained one.

## License

MIT, see [`LICENSE`](LICENSE). `gmolprop/` is a copy of the [GMoLprop](https://git.rwth-aachen.de/avt-svt/public/gmolprop) framework in the state used for this work. The framework (everything there except `configs/IL_article*.yaml` and `data/`) keeps its Eclipse Public License 2.0, see [`gmolprop/LICENSE`](gmolprop/LICENSE).

## Citation

Please cite the article above. The GNN approach was first published in: J. G. Rittig, K. Ben Hicham, A. M. Schweidtmann, M. Dahmen, A. Mitsos, Graph neural networks for temperature-dependent activity coefficient prediction of solutes in ionic liquids, Comput. Chem. Eng. 171, 108153 (2023).

## Contact

- Models and code: Jan G. Rittig, jan.rittig@epfl.ch
- Article: Filipe H. B. Sosa (corresponding author), filipesosa@ua.pt
