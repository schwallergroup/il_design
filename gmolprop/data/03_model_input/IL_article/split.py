"""Create the three 10-fold splits of the data set raw.csv.

    python split.py [output directory]        # default: regenerated_splits/ next to this file

random split   split_<i>        the rows are assigned to ten folds at random
group split    split_group_<i>  all temperatures of an ionic liquid-solute pair are in the same fold
IL split       split_IL_<i>     all rows of an ionic liquid are in the same fold

Fold i is the test set of split i, the other nine folds are its training set.

The split folders next to this file are the ones the published models were trained and tested
on. The script writes to a separate directory by default, so it does not replace them.
A re-run reproduces the random split and the IL split. The group split can come out
differently: GroupKFold sorts the pairs by their number of rows, and the order of equally large
pairs depends on the installed numpy and scikit-learn versions. Use the published split
folders to reproduce the article.
"""
import random
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / 'regenerated_splits'
NUM_FOLDS = 10
COLUMNS = ['data_id', 'SMILES_IL', 'Solute_Smiles', 'CATION', 'ANION', 'Solute_Name', 'x_cation', 'x_anion',
           'T/K', 'IDAC', 'Ln_IDAC_Exp', 'normalized_T']


def canonicalize_smiles(smiles):
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


def get_atom_types(smiles):
    return {atom.GetSymbol() for atom in Chem.MolFromSmiles(smiles).GetAtoms()}


def write_split(name, df_train, df_test):
    for part, df_part in [('Train', df_train), ('Test', df_test)]:
        folder = OUT / name / part / 'raw'
        folder.mkdir(parents=True, exist_ok=True)
        df_part[COLUMNS].to_csv(folder / 'raw.csv', index=False)


# set seed for reproducibility
random.seed(42)

df = pd.read_csv(HERE / 'raw.csv')
df['normalized_T'] = (df['T/K'] - df['T/K'].min()) / (df['T/K'].max() - df['T/K'].min())
df['SMILES_IL'] = df['SMILES_IL'].apply(canonicalize_smiles)
df['Solute_Smiles'] = df['Solute_Smiles'].apply(canonicalize_smiles)

# drop duplicates (same ionic liquid, solute and temperature), keep the first occurrence
duplicates = df.duplicated(subset=['SMILES_IL', 'Solute_Smiles', 'normalized_T'])
print(duplicates.sum(), 'duplicates found')
df = df[~duplicates]
print(df.shape[0], 'rows after removing duplicates')

# ---------------------------------------------------------------- random split
numbers = [i for i in range(1, NUM_FOLDS + 1) for _ in range(df.shape[0] // NUM_FOLDS)]
numbers += [i for i in range(1, (df.shape[0] % NUM_FOLDS) + 1)]
random.shuffle(numbers)
df['Test_id'] = numbers
for i in range(1, NUM_FOLDS + 1):
    write_split(f'split_{i}', df[df['Test_id'] != i], df[df['Test_id'] == i])
print('random split written')

# ---------------------------------------------------------------- group split
# no ionic liquid-solute pair is in both the training and the test set
pairs = df['SMILES_IL'] + df['Solute_Smiles']
gkf = GroupKFold(n_splits=NUM_FOLDS)
for i, (train_index, test_index) in enumerate(gkf.split(df, df['normalized_T'], pairs)):
    df_train, df_test = df.iloc[train_index], df.iloc[test_index]
    common = set(pairs.iloc[train_index]) & set(pairs.iloc[test_index])
    assert not common, f'group split {i + 1}: {len(common)} pairs in both training and test set'
    write_split(f'split_group_{i + 1}', df_train, df_test)
print('group split written')

# ---------------------------------------------------------------- IL split
# No ionic liquid is in both the training and the test set, and every training set contains
# every atom type. Ionic liquids with an atom type that occurs in fewer than ten ionic liquids
# are therefore never in a test set; they stay in all training sets.
random.seed(42)

unique_ils = list(df['SMILES_IL'].unique())
random.shuffle(unique_ils)
il_to_atoms = {il: get_atom_types(il) for il in unique_ils}
all_atom_types = set().union(*il_to_atoms.values())
atom_to_ils = {atom: [il for il in unique_ils if atom in il_to_atoms[il]] for atom in all_atom_types}
print('atom types in the ionic liquids:', {atom: len(atom_to_ils[atom]) for atom in sorted(all_atom_types)})

ultra_rare_atoms = {atom for atom in all_atom_types if len(atom_to_ils[atom]) < NUM_FOLDS}
protected_ils = {il for atom in ultra_rare_atoms for il in atom_to_ils[atom]}
testable_ils = [il for il in unique_ils if il not in protected_ils] if protected_ils else unique_ils
print(f'atom types in fewer than {NUM_FOLDS} ionic liquids: {sorted(ultra_rare_atoms)}')
print(f'ionic liquids never in a test set: {len(protected_ils)}, in a test set: {len(testable_ils)}')

random.shuffle(testable_ils)
testable_atom_counts = {}
for il in testable_ils:
    for atom in il_to_atoms[il]:
        testable_atom_counts[atom] = testable_atom_counts.get(atom, 0) + 1
# ionic liquids with a rare atom type (fewer than 2 x folds) are distributed first
rare_atoms = {atom for atom, count in testable_atom_counts.items() if count < NUM_FOLDS * 2}
ils_with_rare = [il for il in testable_ils if any(atom in rare_atoms for atom in il_to_atoms[il])]
ils_without_rare = [il for il in testable_ils if il not in ils_with_rare]

folds = [[] for _ in range(NUM_FOLDS)]
assigned_count = 0
for ils in (ils_with_rare, ils_without_rare):
    random.shuffle(ils)
    for il in ils:
        folds[assigned_count % NUM_FOLDS].append(il)
        assigned_count += 1
assert sorted(il for fold in folds for il in fold) == sorted(testable_ils)

for i in range(NUM_FOLDS):
    test_ils = set(folds[i])
    train_ils = (set(testable_ils) - test_ils) | protected_ils
    df_train, df_test = df[df['SMILES_IL'].isin(train_ils)], df[df['SMILES_IL'].isin(test_ils)]
    assert not set(df_train['SMILES_IL']) & set(df_test['SMILES_IL'])
    missing = all_atom_types - set().union(*(il_to_atoms[il] for il in train_ils))
    assert not missing, f'IL split {i + 1}: atom types {missing} missing in the training set'
    unseen_solutes = set(df_test['Solute_Smiles']) - set(df_train['Solute_Smiles'])
    print(f'IL split {i + 1}: {len(df_train)} training rows, {len(df_test)} test rows, {len(test_ils)} test ionic '
          f'liquids, {len(unseen_solutes)} test solutes not in the training set')
    write_split(f'split_IL_{i + 1}', df_train, df_test)
print('IL split written')
print('all splits written to', OUT)
