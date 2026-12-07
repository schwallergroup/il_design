import copy

import rdkit.Chem.rdMolDescriptors
import torch
from rdkit.Chem import Descriptors, MolFromSmiles
from rdkit.Chem.rdchem import (
    Atom,
    Bond,
    BondStereo,
    BondType,
    ChiralType,
    HybridizationType,
)


# specifcy custom exception
class MolFeaturizationError(Exception):
    pass


# specify custom functions
# rdkit functions which cannot simply be called with <function_name>(atom/bond) for obtaining feature values
def atom_GetNeighbors(atom):
    return len(Atom.GetNeighbors(atom))


def atom_GetTotalNumHs(atom):
    return Atom.GetTotalNumHs(atom, includeNeighbors=True)


feature_dict = {
    'atom': {
        'type': {
            'mapping_dict': {
                'H': 1,
                'He': 2,
                'Li': 3,
                'Be': 4,
                'B': 5,
                'C': 6,
                'N': 7,
                'O': 8,
                'F': 9,
                'Ne': 10,
                'Na': 11,
                'Mg': 12,
                'Al': 13,
                'Si': 14,
                'P': 15,
                'S': 16,
                'Cl': 17,
                'Ar': 18,
                'K': 19,
                'Ca': 20,
                'Sc': 21,
                'Ti': 22,
                'V': 23,
                'Cr': 24,
                'Mn': 25,
                'Fe': 26,
                'Co': 27,
                'Ni': 28,
                'Cu': 29,
                'Zn': 30,
                'Ga': 31,
                'Ge': 32,
                'As': 33,
                'Se': 34,
                'Br': 35,
                'Kr': 36,
                'Rb': 37,
                'Sr': 38,
                'Y': 39,
                'Zr': 40,
                'Nb': 41,
                'Mo': 42,
                'Tc': 43,
                'Ru': 44,
                'Rh': 45,
                'Pd': 46,
                'Ag': 47,
                'Cd': 48,
                'In': 49,
                'Sn': 50,
                'Sb': 51,
                'Te': 52,
                'I': 53,
                'Xe': 54,
                'Cs': 55,
                'Ba': 56,
                'La': 57,
                'Ce': 58,
                'Pr': 59,
                'Nd': 60,
                'Pm': 61,
                'Sm': 62,
                'Eu': 63,
                'Gd': 64,
                'Tb': 65,
                'Dy': 66,
                'Ho': 67,
                'Er': 68,
                'Tm': 69,
                'Yb': 70,
                'Lu': 71,
                'Hf': 72,
                'Ta': 73,
                'W': 74,
                'Re': 75,
                'Os': 76,
                'Ir': 77,
                'Pt': 78,
                'Au': 79,
                'Hg': 80,
                'Tl': 81,
                'Pb': 82,
                'Bi': 83,
                'Po': 84,
                'At': 85,
                'Rn': 86,
                'Fr': 87,
                'Ra': 88,
                'Ac': 89,
                'Th': 90,
                'Pa': 91,
                'U': 92,
                'Np': 93,
                'Pu': 94,
                'Am': 95,
                'Cm': 96,
                'Bk': 97,
                'Cf': 98,
                'Es': 99,
                'Fm': 100,
                'Md': 101,
                'No': 102,
                'Lr': 103,
                'Rf': 104,
                'Db': 105,
                'Sg': 106,
                'Bh': 107,
                'Hs': 108,
                'Mt': 109,
                'Ds': 110,
                'Rg': 111,
                'Cn': 112,
                'Uut': 113,
                'Fl': 114,
                'Uup': 115,
                'Lv': 116,
                'Uus': 117,
                'Uuo': 118,
            },
            'rdkit_func': Atom.GetSymbol,
        },
        'aromatic_1class': {
            'mapping_dict': {False: 0, True: 1},
            'rdkit_func': Atom.GetIsAromatic,
            'is_boolean': True,
        },
        'ring_1class': {
            'mapping_dict': {False: 0, True: 1},
            'rdkit_func': Atom.IsInRing,
            'is_boolean': True,
        },
        'hybridization': {
            'mapping_dict': {
                HybridizationType.UNSPECIFIED: 0,
                HybridizationType.S: 1,
                HybridizationType.SP: 2,
                HybridizationType.SP2: 3,
                HybridizationType.SP3: 4,
                # HybridizationType.SP2D: 5, # used according to RDKit website, but not available
                HybridizationType.SP3D: 6,
                HybridizationType.SP3D2: 7,
                HybridizationType.OTHER: 8,
            },
            'rdkit_func': Atom.GetHybridization,
        },
        'formal_charge': {
            'mapping_dict': {
                -4: 0,  # note that torch requires non-negative values for one-hot encoding
                -3: 1,
                -2: 2,
                -1: 3,
                0: 4,
                1: 5,
                2: 6,
                3: 7,
                4: 8,
                5: 9,
                6: 10,
                7: 11,
                8: 12,
            },
            'rdkit_func': Atom.GetFormalCharge,
        },
        'num_hs': {
            'mapping_dict': {
                0: 0,
                1: 1,
                2: 2,
                3: 3,
                4: 4,
            },
            'rdkit_func': atom_GetTotalNumHs,
        },
        'num_neighbors': {
            'mapping_dict': {
                0: 0,
                1: 1,
                2: 2,
                3: 3,
                4: 4,
                5: 5,
                6: 6,
            },
            'rdkit_func': atom_GetNeighbors,
        },
        'chirality': {
            'mapping_dict': {
                ChiralType.CHI_UNSPECIFIED: 0,
                ChiralType.CHI_TETRAHEDRAL_CW: 1,
                ChiralType.CHI_TETRAHEDRAL_CCW: 2,
                # ChiralType.CHI_TETRAHEDRAL: 3, # used according to RDKit website, but not available
                # ChiralType.CHI_ALLENE: 4, # used according to RDKit website, but not available
                # ChiralType.CHI_SQUAREPLANAR: 5, # used according to RDKit website, but not available
                # ChiralType.CHI_TRIGONALBIPYRAMIDAL: 6, # used according to RDKit website, but not available
                # ChiralType.CHI_OCTAHEDRAL: 7, # used according to RDKit website, but not available
                ChiralType.CHI_OTHER: 8,
            },
            'rdkit_func': Atom.GetChiralTag,
        },
    },
    'bond': {
        'type': {
            'mapping_dict': {
                BondType.SINGLE: 0,
                BondType.DOUBLE: 1,
                BondType.TRIPLE: 2,
                BondType.AROMATIC: 3,
            },
            'rdkit_func': Bond.GetBondType,
        },
        'conj_1class': {
            'mapping_dict': {False: 0, True: 1},
            'rdkit_func': Bond.GetIsConjugated,
            'is_boolean': True,
        },
        'ring_1class': {
            'mapping_dict': {False: 0, True: 1},
            'rdkit_func': Bond.IsInRing,
            'is_boolean': True,
        },
        'stereo': {
            'mapping_dict': {
                BondStereo.STEREONONE: 0,
                BondStereo.STEREOANY: 1,
                BondStereo.STEREOZ: 2,
                BondStereo.STEREOE: 3,
                BondStereo.STEREOCIS: 4,
                BondStereo.STEREOTRANS: 5,
            },
            'rdkit_func': Bond.GetStereo,
        },
    },
}

# Always add feature to both dicts
special_feature_convert_rdkit_to_str = {
    str(HybridizationType.UNSPECIFIED): 'HybridizationType.UNSPECIFIED',
    str(HybridizationType.S): 'HybridizationType.S',
    str(HybridizationType.SP): 'HybridizationType.SP',
    str(HybridizationType.SP2): 'HybridizationType.SP2',
    str(HybridizationType.SP3): 'HybridizationType.SP3',
    str(HybridizationType.SP3D): 'HybridizationType.SP3D',
    str(HybridizationType.SP3D2): 'HybridizationType.SP3D2',
    str(HybridizationType.OTHER): 'HybridizationType.OTHER',
    str(ChiralType.CHI_UNSPECIFIED): 'ChiralType.CHI_UNSPECIFIED',
    str(ChiralType.CHI_TETRAHEDRAL_CW): 'ChiralType.CHI_TETRAHEDRAL_CW',
    str(ChiralType.CHI_TETRAHEDRAL_CCW): 'ChiralType.CHI_TETRAHEDRAL_CCW',
    str(ChiralType.CHI_OTHER): 'ChiralType.CHI_OTHER',
    str(BondType.SINGLE): 'BondType.SINGLE',
    str(BondType.DOUBLE): 'BondType.DOUBLE',
    str(BondType.TRIPLE): 'BondType.TRIPLE',
    str(BondType.AROMATIC): 'BondType.AROMATIC',
    str(BondStereo.STEREONONE): 'BondStereo.STEREONONE',
    str(BondStereo.STEREOANY): 'BondStereo.STEREOANY',
    str(BondStereo.STEREOZ): 'BondStereo.STEREOZ',
    str(BondStereo.STEREOE): 'BondStereo.STEREOE',
    str(BondStereo.STEREOCIS): 'BondStereo.STEREOCIS',
    str(BondStereo.STEREOTRANS): 'BondStereo.STEREOTRANS',
}
# Always add feature to both dicts
special_feature_convert_str_to_rdkit = {
    'HybridizationType.UNSPECIFIED': HybridizationType.UNSPECIFIED,
    'HybridizationType.S': HybridizationType.S,
    'HybridizationType.SP': HybridizationType.SP,
    'HybridizationType.SP2': HybridizationType.SP2,
    'HybridizationType.SP3': HybridizationType.SP3,
    'HybridizationType.SP3D': HybridizationType.SP3D,
    'HybridizationType.SP3D2': HybridizationType.SP3D2,
    'HybridizationType.OTHER': HybridizationType.OTHER,
    'ChiralType.CHI_UNSPECIFIED': ChiralType.CHI_UNSPECIFIED,
    'ChiralType.CHI_TETRAHEDRAL_CW': ChiralType.CHI_TETRAHEDRAL_CW,
    'ChiralType.CHI_TETRAHEDRAL_CCW': ChiralType.CHI_TETRAHEDRAL_CCW,
    'ChiralType.CHI_OTHER': ChiralType.CHI_OTHER,
    'BondType.SINGLE': BondType.SINGLE,
    'BondType.DOUBLE': BondType.DOUBLE,
    'BondType.TRIPLE': BondType.TRIPLE,
    'BondType.AROMATIC': BondType.AROMATIC,
    'BondStereo.STEREONONE': BondStereo.STEREONONE,
    'BondStereo.STEREOANY': BondStereo.STEREOANY,
    'BondStereo.STEREOZ': BondStereo.STEREOZ,
    'BondStereo.STEREOE': BondStereo.STEREOE,
    'BondStereo.STEREOCIS': BondStereo.STEREOCIS,
    'BondStereo.STEREOTRANS': BondStereo.STEREOTRANS,
}

if len(special_feature_convert_rdkit_to_str) != len(
    special_feature_convert_str_to_rdkit
):
    msg = 'Special feature conversion dicts have different number of entries.'
    raise ValueError(msg)
for v in special_feature_convert_rdkit_to_str.values():
    if v not in special_feature_convert_str_to_rdkit:
        msg = f'{v} is not in both special feature conversion dicts.'
        raise ValueError(msg)


class SingleMolFeature:
    """Defines function to get a single molecular feature."""

    def __init__(
        self,
        name,
        rdkit_func,
        has_unknown_key=False,
        is_boolean=False,
        mapping_dict=None,
    ) -> None:
        self.name = name
        self.rdkit_func = rdkit_func
        self.mapping = mapping_dict
        self.mapping_one_hot = {}
        self.is_boolean = (
            is_boolean  # allows to reduce dimension of 1-class feature to 1
        )
        if '1class' in self.name and not self.is_boolean:
            print(
                f'Warning: Feature {self.name} seems to be a 1-class feature but is_boolean is set to false. It is automatically set to true. Change code in Mol_features to adapt this behaviour.'
            )
            self.is_boolean = True
        self.has_unknown_key = has_unknown_key  # allows to get a mapping for keys that were not used to create the feature (useful for transfer learning / prediction in case the training data)
        if self.has_unknown_key and self.is_boolean:
            print(
                f'Warning: feature {self.name} is a boolean feature and therefore cannot have an unknown key -> has_unkown_key is therefore set to false '
            )
            self.has_unknown_key = False
        if self.has_unknown_key:
            self._unknown_key = 'UNKNOWN'
        if self.mapping is None:
            self.mapping = {}
        if self.has_unknown_key and (self._unknown_key not in self.mapping):
            self.mapping[self._unknown_key] = torch.inf
        if len(self.mapping) != 0:
            self._update_one_hot_mapping()

    def _update_one_hot_mapping(self) -> None:
        one_hot_dict = {}
        unique_values = torch.unique(torch.tensor(self.get_values()))
        num_unique_values = unique_values.shape[0]
        for key, value in self.mapping.items():
            if self.is_boolean:
                one_hot_vec = torch.tensor([0]) if key else torch.tensor([1])
            else:
                one_hot_vec = torch.zeros(num_unique_values)
                one_hot_vec[unique_values == value] = 1
                if one_hot_vec.sum().item() != 1:
                    msg = 'One hot vector sum is not 1. Something went wrong.'
                    raise ValueError(msg)
            one_hot_dict[key] = one_hot_vec
        self.mapping_one_hot = one_hot_dict

    def add_single_mapping(self, key, value) -> None:
        if key in self.mapping:
            msg = f'{key} already in feature mapping of {self.name}.'
            raise ValueError(msg)
        if self.is_boolean:
            if key not in [True, False]:
                msg = f'Mol feature {self.name} only accepts boolean keys.'
                raise MolFeaturizationError(msg)
            if len(self.mapping.keys()) == 2:
                msg = f'Mol feature {self.name} is of type boolean and already contains 2 keys.'
                raise MolFeaturizationError(msg)
        if value in self.mapping.values():
            msg = f'{value} already included as target value in feature mapping of {self.name}.'
            raise ValueError(msg)
        self.mapping[key] = value
        self._update_one_hot_mapping()

    def map(self, key, one_hot=False):
        if key not in self.mapping:
            if self.has_unknown_key:
                print(
                    f'Warning: {key} is not in feature mapping of {self.name}. A unknown key class feature is used.'
                )
                key = self._unknown_key
            else:
                msg = f'Value {key} is not included in feature {self.name} yet. Consider adding it first.'
                raise MolFeaturizationError(msg)
        if one_hot:
            return self.mapping_one_hot[key]
        return self.mapping[key]

    def map_reverse(self, value, one_hot=False):
        if not one_hot:
            if value not in self.mapping.values():
                msg = f'Value {value} is not included in feature {self.name} yet. Consider adding it first.'
                raise ValueError(msg)
            return list(self.mapping.keys())[list(self.mapping.values()).index(value)]
        value = value.to('cpu')
        if value.size(0) != self.get_dim():
            msg = f'One hot vector size {value.size(0)} does not match number of feature values {self.get_dim()}.'
            raise ValueError(msg)
        if not ((value.sum().item() == 1) and (value.max().item() == 1)):
            msg = f'{value} is not a one hot vecotr.'
            raise ValueError(msg)
        return list(self.mapping_one_hot.keys())[
            torch.where(
                (
                    torch.stack(list(self.mapping_one_hot.values()), dim=0)
                    == value.unsqueeze(0)
                ).prod(dim=1)
            )[0].item()
        ]

    def get_keys(self):
        return list(self.mapping)

    def get_values(self):
        return list(self.mapping.values())

    def get_rdkit_func(self):
        return self.rdkit_func

    def get_is_boolean(self):
        return self.is_boolean

    def get_dim(self):
        if self.is_boolean:
            return 1
        return len(self.get_keys())

    def calc_key(self, obj):
        return self.rdkit_func(obj)

    def calc_value(self, obj, one_hot=False):
        key = self.calc_key(obj)
        return self.map(key=key, one_hot=one_hot)

    def get_mapping(self):
        return self.mapping

    def get_name(self):
        return self.name

    def set_rdkit_func(self, rdkit_func) -> None:
        self.rdkit_func = rdkit_func

    def set_mapping(self, mapping) -> None:
        self.mapping = mapping

    def set_name(self, name) -> None:
        self.name = name


class MolFeatures:
    """Defines functions to get all molecular features."""

    def __init__(self) -> None:
        self.features = {}

    def __call__(self, name):
        return self.features[name]

    def to_dict(self):
        mol_feature_mapping_dict = {}
        for feat_name, feat in self.features.items():
            mol_feature_mapping_dict[feat_name] = feat.get_mapping()
        return mol_feature_mapping_dict

    def from_dict(self, feat_type, mol_feature_mapping_dict) -> None:
        if self.features != {}:
            print(
                'Warning: Mol features object is not empty. Features are overwritten by loading from dict.'
            )
            self.features = {}
        has_unkown_key = False
        for feat_name, mapping in mol_feature_mapping_dict.items():
            # "UNKNOWN" is placeholder for has_unknown key
            if 'UNKNOWN' in mapping:
                has_unkown_key = True
            self.add_feature(
                name=feat_name,
                rdkit_func=feature_dict[feat_type][feat_name]['rdkit_func'],
                mapping_dict=mapping,
                has_unknown_key=has_unkown_key,
            )

    def to_yaml(self):
        mol_feature_mapping_dict = self.to_dict()
        mol_feature_mapping_yaml = copy.deepcopy(mol_feature_mapping_dict)
        for feat_name, mapping in mol_feature_mapping_dict.items():
            for feat_key in mapping:
                # check if object is compatible with yaml serialization
                # if not: translation dict is required, TODO: check alternative of adding individual tags to yaml
                if type(feat_key) not in [float, int, bool, str, map, type(None)]:
                    yaml_feat_key = special_feature_convert_rdkit_to_str[str(feat_key)]
                    mol_feature_mapping_yaml[str(feat_name)][yaml_feat_key] = (
                        mol_feature_mapping_yaml[feat_name].pop(feat_key)
                    )
        return mol_feature_mapping_yaml

    def from_yaml(self, feat_type, mol_feature_mapping_yaml) -> None:
        mol_feature_mapping_dict = copy.deepcopy(mol_feature_mapping_yaml)
        for feat_name, mapping in mol_feature_mapping_yaml.items():
            for yaml_feat_key in mapping:
                # check if object is in translation dict (see to_yaml())
                if yaml_feat_key in special_feature_convert_str_to_rdkit:
                    feat_key = special_feature_convert_str_to_rdkit[yaml_feat_key]
                    mol_feature_mapping_dict[feat_name][feat_key] = (
                        mol_feature_mapping_dict[feat_name].pop(yaml_feat_key)
                    )
        self.from_dict(
            feat_type=feat_type, mol_feature_mapping_dict=mol_feature_mapping_dict
        )

    def add_feature(
        self,
        name,
        rdkit_func,
        has_unknown_key=False,
        is_boolean=False,
        mapping_dict=None,
    ) -> None:
        if name in self.features:
            msg = f'{name} already in feature mapping.'
            raise MolFeaturizationError(msg)
        new_feature = SingleMolFeature(
            name=name,
            rdkit_func=rdkit_func,
            has_unknown_key=has_unknown_key,
            is_boolean=is_boolean,
            mapping_dict=mapping_dict,
        )
        self.features[name] = new_feature

    def add_feature_value(self, name, key, value, rdkit_func=None) -> None:
        if name not in self.features:
            if rdkit_func is None:
                msg = f'{name} feature is not included in features yet but no `rdkit_func` provided.'
                raise MolFeaturizationError(msg)
            print(
                f'Warning: {name} feature is not included in features yet. It is added now.'
            )
            new_feature = SingleMolFeature(name, {}, rdkit_func)
            self.features[name] = new_feature
        elif rdkit_func is not None:
            msg = f'{name} feature already existing in features but arg `rdkit_func` is not None.'
            raise MolFeaturizationError(msg)
        self.features[name].add_value(key, value)

    def calc_features_raw(self, obj):
        # Returns feature keys without mapping
        feature_dict = {}
        for f in self.get_all_features():
            feature_dict[f.name] = f.calc_key(obj)
        return feature_dict

    def calc_features(self, obj, one_hot=False):
        # Returns feature values by feature mapping (optional: one-hot)
        feature_vec = torch.tensor([])
        for f in self.get_all_features():
            f_vec = f.calc_value(obj, one_hot=one_hot)
            feature_vec = torch.cat([feature_vec, f_vec])
        return feature_vec

    def get_feature(self, name):
        return self.features[name]

    def get_feature_names(self):
        return list(self.features)

    def get_all_features(self):
        return list(self.features.values())

    def get_total_dim(self):
        return sum([f.get_dim() for f in self.get_all_features()])

    def get_feature_indices(self, name):
        feature = self.get_feature(name)
        feature_idx_lower = 0
        for f in self.get_all_features():
            if f == feature:
                feature_idx_upper = feature_idx_lower + self.get_feature(name).get_dim()
                break
            feature_idx_lower += f.get_dim()
        return [feature_idx_lower, feature_idx_upper]

    # TODO: do we need setter methods? for now no reason to change the mapping or values


class AtomFeatures(MolFeatures):
    def __init__(self) -> None:
        super().__init__()
        for feat_name, feat_items in feature_dict['atom'].items():
            self.add_feature(
                name=feat_name,
                **feat_items,
            )


class BondFeatures(MolFeatures):
    def __init__(self) -> None:
        super().__init__()
        for feat_name, feat_items in feature_dict['bond'].items():
            self.add_feature(
                name=feat_name,
                **feat_items,
            )


def _descriptor_intra_HB(mol):
    # From https://github.com/edgarsmdn/GH-GNN/blob/main/scr/models/utilities/mol2graph.py
    # Intra hydrogen-bond acidity and basicity
    return min(
        rdkit.Chem.rdMolDescriptors.CalcNumHBA(mol),
        rdkit.Chem.rdMolDescriptors.CalcNumHBD(mol),
    )


def _descriptor_inter_HB(mol_list):
    # From https://github.com/edgarsmdn/GH-GNN/blob/main/scr/models/utilities/mol2graph.py
    # Inter hydrogen-bond acidity and basicity
    if len(mol_list) != 2:
        msg = f'Interaction can only be calculated between two molecules. {len(mol_list)} molecules are givne.'
        raise ValueError(msg)
    mol_1, mol_2 = mol_list[0], mol_list[1]
    return min(
        rdkit.Chem.rdMolDescriptors.CalcNumHBA(mol_1),
        rdkit.Chem.rdMolDescriptors.CalcNumHBD(mol_2),
    ) + min(
        rdkit.Chem.rdMolDescriptors.CalcNumHBA(mol_2),
        rdkit.Chem.rdMolDescriptors.CalcNumHBD(mol_1),
    )


mol_descriptor_function_dict = {
    'Crippen_logP': Descriptors.MolLogP,
    'TPSA': Descriptors.TPSA,
    'HB': _descriptor_intra_HB,
    'Crippen_MR': Descriptors.MolMR,
}

mix_descriptor_function_dict = {
    'HB': _descriptor_inter_HB,
}


class DescriptorCalculator:
    def __init__(self, function_dict, descriptor_list) -> None:
        self.function_dict = function_dict
        self.descriptor_names = descriptor_list
        self.descriptor_functions = []
        self._get_descriptor_functions()

    def _get_descriptor_functions(self) -> None:
        for d in self.descriptor_names:
            if d not in self.function_dict:
                msg = f'Descriptor {d} is not recognized, i.e., not available in internal descriptor calculation. Please consider adding it first.'
                raise NotImplementedError(msg)
            self.descriptor_functions.append(self.function_dict[d])

    def calc(self, *args) -> None:
        pass


class MolDescriptorCalculator(DescriptorCalculator):
    def __init__(self, descriptor_list) -> None:
        super().__init__(
            function_dict=mol_descriptor_function_dict, descriptor_list=descriptor_list
        )

    def calc(self, smiles):
        mol = MolFromSmiles(smiles)
        return torch.tensor([descr_fct(mol) for descr_fct in self.descriptor_functions])


class MixDescriptorCalculator(DescriptorCalculator):
    def __init__(self, descriptor_list) -> None:
        super().__init__(
            function_dict=mix_descriptor_function_dict, descriptor_list=descriptor_list
        )

    def calc(self, smiles_list):
        mol_list = [MolFromSmiles(s) for s in smiles_list]
        return torch.tensor(
            [descr_fct(mol_list) for descr_fct in self.descriptor_functions]
        )
