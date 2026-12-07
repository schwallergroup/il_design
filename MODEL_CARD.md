# Model card

GNN ensembles for ln γ∞, the natural logarithm of the activity coefficient at infinite dilution of a solute in an ionic liquid. The data and the results are described in the article, see [`README.md`](README.md).

## Model
- Inputs: SMILES of the cation, the anion and the solute, and the temperature. Output: ln γ∞.
- The ionic liquid (`cation.anion`) and the solute are two molecular graphs. Each graph passes through three `GINEConv` message-passing steps with a gated recurrent unit and is summed to one vector. The two vectors and the normalized temperature go through three linear layers. The settings are in `gmolprop/configs/IL_article.yaml`.
- An ensemble is ten networks with different random seeds. The prediction is their mean.

## Training and evaluation
- Training data: experimental γ∞ from the literature, `gmolprop/data/03_model_input/IL_article/raw.csv`. The article describes the sources and the curation.
- 10-fold cross-validation with three splits: random, by ionic liquid-solute pair (group) and by ionic liquid (IL). One ensemble is trained per split and fold. The test errors are in `README.md`.

## Use and limits
- Default prediction: `predict_gamma.py` averages the ten ensembles of the random split. A system from the training data is known to nine of these ten ensembles, so its prediction is not a test prediction.
- Temperature: 283.15 K to 448.15 K, the range of the training data. The script warns outside it.
- Chemistry: the networks are tested for known systems at other temperatures (random split), for new ionic liquid-solute pairs (group split) and for new ionic liquids (IL split). They are not tested for solutes or structural groups that are absent from the training data. Large errors are possible there (see the article), and the script cannot detect such cases.
- Atom types in the ionic liquids of the training data: C, N, O, S, F, B, P, Cl and Br, and Si, Al and Sb in one ionic liquid each.
- Doubly charged cations: give the cation and one anion, as in the training data.
- `std_between_networks` is the standard deviation of the predictions of the networks. It shows how much they disagree and is not a calibrated uncertainty.

## License and citation
See `README.md`.
