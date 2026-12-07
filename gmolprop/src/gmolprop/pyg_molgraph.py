import re
from pathlib import Path

import pandas as pd
import rdkit
import torch
import torch_geometric.transforms as T
from rdkit import Chem
from torch_geometric.data import Data, InMemoryDataset
from torch_sparse import coalesce
from tqdm import tqdm

import gmolprop.utils.utils
from gmolprop.utils import mol_features
from gmolprop.utils.graph_transform import DMPNNTransform, MultiGraphTransform

catalog_pre_transform = {
    'dmpnn_transform': DMPNNTransform,
    'multi_graph_transform': MultiGraphTransform,
}


class MultiGraphData(Data):
    def __init__(self, x_size_dict=None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.x_size_dict = x_size_dict

    def __inc__(self, key, value, *args, **kwargs):
        regex = 'edge_index_[0-9]+$'
        regex_eo = 'eo_index_[0-9]+$'
        regex_mg = 'multi_graph_edge_index'
        if re.match(regex, key):
            id = key.split('_')[-1]
            return self.x_size_dict[f'x_{id}']
        if re.match(regex_eo, key):
            id = key.split('_')[-1]
            return self.eo_x_size_dict[f'x_{id}']
        if re.match(regex_mg, key):
            id = key.split('_')[-1]
            return self.multi_graph_size
        return super().__inc__(key, value, *args, **kwargs)


class MolgraphDatalist(InMemoryDataset):

    def __init__(
        self,
        args=None,
        mol_features=None,
        without_target=False,
        df=None,
        transform=None, 
        pre_transform=None
    ) -> None:
        self.data_args = args
        self.mol_features = mol_features
        self.used_preprocessed_version = True
        self.without_target = without_target
        self.pre_transform_name = self.data_args.pre_transform
        self.graph_descriptors = self.data_args.graph_descriptors
        self.df = df
        if self.pre_transform_name is not None:
            pre_transform_function = T.Compose(
                [
                    catalog_pre_transform[pre_t['name']](**pre_t['args'])
                    if pre_t['args'] is not None
                    else catalog_pre_transform[pre_t['name']]()
                    for pre_t in self.pre_transform_name
                ]
            )
        else:
            pre_transform_function = None
        super().__init__(None, transform, pre_transform=pre_transform_function)
        #self.data, self.slices = self.process()

    def get_datalist(self, smiles_list=None, extra_input_list=None) -> None:
        if not smiles_list is None:
            self.df = pd.DataFrame(smiles_list, columns=self.data_args.smiles_columns)
            if not (extra_input_list is None):
                if not (self.data_args.extra_input_columns is None):
                    for c_idx, add_cols_prop_i in enumerate(self.data_args.extra_input_columns):
                        self.df[add_cols_prop_i] = extra_input_list[c_idx] 
                else:
                    raise ValueError("Extra inputs provided although data_args do not contain any extra input columns.")

        elif self.df is None: 
            raise ValueError("Neither <smiles_list> provided nor <df> defined in initialization.")
        data_list = _generate_datalist(self, in_memory=False)
        if self.pre_transform is not None:
            print('Pre-transforming...')
            data_list = [self.pre_transform(data) for data in data_list]
        return data_list

class PyGMolgraphDataset(InMemoryDataset):
    r"""PyG dataset with attributed molecular graphs.

    Args:
        root (string): Root directory where the dataset should be saved.
    """

    raw_url = ''
    processed_url = ''

    def __init__(
        self,
        root,
        transform=None,
        pre_filter=None,
        args=None,
        mol_features=None,
        without_target=False,
    ) -> None:
        self.data_args = args
        self.mol_features = mol_features
        self.used_preprocessed_version = True
        self.without_target = without_target
        self.pre_transform_name = self.data_args.pre_transform
        self.graph_descriptors = self.data_args.graph_descriptors
        if self.pre_transform_name is not None:
            pre_transform_function = T.Compose(
                [
                    catalog_pre_transform[pre_t['name']](**pre_t['args'])
                    if pre_t['args'] is not None
                    else catalog_pre_transform[pre_t['name']]()
                    for pre_t in self.pre_transform_name
                ]
            )
        else:
            pre_transform_function = None
        super().__init__(
            root=Path.cwd() / root,
            transform=transform,
            pre_transform=pre_transform_function,
            pre_filter=pre_filter,
        )
        if self.used_preprocessed_version is True:
            print(
                '\n---> Preprocessed version of data set is used. If you want to process again, provide a new data set folder or delete the processed files.'
            )
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self) -> str:
        return 'raw.pt' if rdkit is None else 'raw.csv'

    @property
    def processed_dir(self) -> str:
        mol_feature_dict = {
            x: self.mol_features[x].to_dict() for x in self.mol_features
        }
        mol_feature_dict['graph_descriptors'] = self.graph_descriptors
        data_feature_dict = mol_feature_dict
        # Avoid behaviour of PyG to reuse processed data without or with different pre_transform (same applies to filter)
        if self.pre_transform_name is not None:
            data_feature_dict['pre_transform'] = self.pre_transform_name
        data_feature_hash = gmolprop.utils.utils.get_dict_hash(data_feature_dict)
        return self.root / f'processed_{data_feature_hash}'

    @property
    def processed_file_names(self) -> str:
        return 'data.pt'

    def download(self) -> None:
        pass

    def process(self) -> None:
        data_list = _generate_datalist(self, in_memory=True)
        if self.pre_filter is not None:
            print('Pre-filtering...')
            data_list = [data for data in data_list if self.pre_filter(data)]
        if self.pre_transform is not None:
            print('Pre-transforming...')
            data_list = [self.pre_transform(data) for data in data_list]
        self.used_preprocessed_version = False
        torch.save(self.collate(data_list), self.processed_paths[0])

def _generate_datalist(self, in_memory=False):
    r"""Molecule graph dataset based on PyG Data object.

    Returns:
    list of PyG data objects that correspond to attributed molecular graphs with target property labels
    """
    if rdkit is None:
        msg = (
            'Rdkit not installed. Preprocessing without rdkit not implemented yet.'
        )
        raise NotImplementedError(msg)

    # get dataframe of SMILES and target values
    if in_memory:
        df = gmolprop.utils.utils.read_data_to_df(
            path=self.raw_paths[0],
            data_args=self.data_args,
            without_target=self.without_target,
        )
    else:
        df = self.df
    # dir_id = osp.basename(osp.dirname(osp.dirname(self.raw_paths[0])))

    # create PyG Molgraphs for each data point
    data_list = []
    # initiate descriptor calculator
    if self.graph_descriptors is not None:
        descriptor_calculator = mol_features.MolDescriptorCalculator(
            self.graph_descriptors
        )
    for index, row in tqdm(df.iterrows(), total=df.shape[0]):
        # for multiple graphs in one data point (e.g., mixtures)
        (
            dp_xs,
            dp_edge_indices,
            dp_edge_attrs,
            dp_smiles_mols,
            dp_mol_objs,
            dp_graph_descriptors,
        ) = [], [], [], [], [], []
        for smiles_col in self.data_args.smiles_columns:
            # get graph representation with with atom and bond feature vectors
            # TODO: should the atom features be individual for each smiles_column?
            smiles = row[smiles_col]
            x, edge_index, edge_attr, mol_obj = _generate_features(
                atom_features=self.mol_features['atom'],
                bond_features=self.mol_features['bond'],
                smiles=smiles
            )
            if x is None:
                print(
                    f'Warning: Molecule with SMILES {row[smiles_col]} could not be processed! Data point with index {index} is excluded.'
                )
                break
            dp_xs.append(x)
            dp_edge_indices.append(edge_index)
            dp_edge_attrs.append(edge_attr)
            dp_smiles_mols.append(smiles)
            dp_mol_objs.append(mol_obj)
            # get extra descriptors on molecular level
            descr = None
            if self.graph_descriptors is not None:
                descr = descriptor_calculator.calc(smiles=smiles)
            dp_graph_descriptors.append(descr)

        graph_features = None  # TODO: extend to multi-graph inputs
        if self.data_args.extra_input_columns is not None:
            graph_features = torch.tensor(
                [
                    float(row[add_col])
                    for add_cols_prop_i in self.data_args.extra_input_columns
                    for add_col in add_cols_prop_i
                    if add_col is not None
                ]
            ).view(1, -1)

        if not self.without_target:
            y = torch.tensor(
                [
                    float(row[target_col])
                    for target_col in self.data_args.target_columns
                ],
                dtype=torch.float,
            ).view(1, -1)
        else:
            y = None

        x_d = {}
        edge_index_d = {}
        edge_attr_d = {}
        smiles_mol_d = {}
        mol_objs_d = {}
        graph_descriptor_d = {}
        for i, x in enumerate(dp_xs):
            x_d[f'x_{i}'] = x
        for i, e_idx in enumerate(dp_edge_indices):
            edge_index_d[f'edge_index_{i}'] = e_idx
        for i, e_attr in enumerate(dp_edge_attrs):
            edge_attr_d[f'edge_attr_{i}'] = e_attr
        for i, s in enumerate(dp_smiles_mols):
            smiles_mol_d[f'smiles_mol_{i}'] = s
        for i, s in enumerate(dp_mol_objs):
            mol_objs_d[f'mol_obj_{i}'] = s
        for i, d in enumerate(dp_graph_descriptors):
            graph_descriptor_d[f'graph_descriptor_{i}'] = d.view(1, -1)

        x_size_dict = {k: v.size(0) for k, v in x_d.items()}
        data = MultiGraphData(
            x_size_dict=x_size_dict,
            y=y,
            graph_features=graph_features,
            idx=f'{index}',
            **x_d,
            **edge_index_d,
            **edge_attr_d,
            **smiles_mol_d,
            **mol_objs_d,
            **graph_descriptor_d,
        )

        data_list.append(data)

    return data_list

def _generate_features(atom_features, bond_features, smiles):
    smiles = Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
    mol = Chem.rdmolfiles.MolFromSmiles(smiles)
    # TODO: check if MolBlock is needed
    # TODO: sanity check of mol-object needed?
    mol_block = Chem.MolToMolBlock(mol)
    mol = Chem.MolFromMolBlock(mol_block)
    if mol is None:
        print('Invalid molecule (None)')
        return None, None, None, None

    N = mol.GetNumAtoms()

    # atom features
    x = []
    for atom in mol.GetAtoms():
        af = atom_features.calc_features(atom, one_hot=True)
        x.append(af)
    x = torch.stack(x)

    # bond features
    row, col, edge_attr = [], [], []
    for bond in mol.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        row += [start, end]
        col += [end, start]
        bf = bond_features.calc_features(bond, one_hot=True)
        edge_attr.append(bf)
        edge_attr.append(bf)
    # handle special case of molecule having only one atom (add default edge to prevent message passing error)
    if N == 1:
        # initialize edge features to zero if edges do not exist
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)
        num_edge_features = bond_features.get_total_dim()
        edge_attr = torch.zeros((1, num_edge_features))
    else:
        edge_index = torch.tensor([row, col], dtype=torch.long)
        edge_attr = torch.stack(edge_attr)

    edge_index, edge_attr = coalesce(edge_index, edge_attr, N, N)

    return x, edge_index, edge_attr, mol
