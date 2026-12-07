import torch
import torch_sparse.coalesce
from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import coalesce, cumsum, scatter

from .mol_features import MixDescriptorCalculator, MolDescriptorCalculator


class DMPNNTransform(BaseTransform):
    r"""Creates a graph object that allows edge-oriented (eo) message passing as implemented in the DMPNN architecture."""

    def forward(self, data):
        try:
            num_graphs = len(data.x_size_dict)
        except:
            num_graphs = 1
            print(
                'Warning: Pretransform -> Data object does not include information about number of graphs for each object, so it is assummed that only 1 graph is present.'
            )
        # for each graph in data object
        for g_idx in range(num_graphs):
            # TODO: Elements, disconnected structures (e.g., ionic liquids)
            x = data[f'x_{g_idx}']
            N = x.size(0)
            edge_index, edge_attr = (
                data[f'edge_index_{g_idx}'],
                data[f'edge_attr_{g_idx}'],
            )
            edge_index, edge_attr = coalesce(edge_index, edge_attr, num_nodes=N)
            row, col = edge_index

            edge_node_indices = torch.arange(
                row.size(0), dtype=torch.long, device=row.device
            )

            count = scatter(torch.ones_like(row), row, dim=0, dim_size=N, reduce='sum')
            ptr = cumsum(count)
            # from PyG: [i[ptr[col[j]]:ptr[col[j] + 1]] for j in range(col.size(0))]
            ## delete reverse message, i.e. vw should not be input to wv and vice versa
            dlg_cols = []
            for j in range(row.size(0)):
                new_edge_indices = edge_node_indices[ptr[col[j]] : ptr[col[j] + 1]]
                new_col_mask = col[new_edge_indices] != row[j]
                new_edge_indices = new_edge_indices[new_col_mask]
                dlg_cols.append(new_edge_indices)

            dlg_rows = [row.new_full((c.numel(),), j) for j, c in enumerate(dlg_cols)]

            dlg_row, dlg_col = torch.cat(dlg_rows, dim=0), torch.cat(dlg_cols, dim=0)

            edge_index = torch.stack([dlg_row, dlg_col], dim=0)
            if edge_index.size(0) == 0:
                edge_index = torch.tensor([[0], [0]], dtype=torch.long)
            x = torch.cat([x[row], edge_attr], dim=1)
            data[f'eo_x_{g_idx}'] = x
            data[f'eo_index_{g_idx}'] = edge_index
            if g_idx == 0:
                data['eo_x_size_dict'] = {}
            data['eo_x_size_dict'][f'x_{g_idx}'] = x.size(0)
        return data


class MultiGraphTransform(BaseTransform):
    r"""Creates a molecular interaction graph, i.e., nodes correspond to molecules and edges to interactions. Note that this is an complete (undirected) graph."""

    def __init__(
        self, self_interaction=True, intra_features=None, inter_features=None
    ) -> None:
        super().__init__()
        self.self_interaction = self_interaction
        self.intra_features = intra_features
        self.inter_features = inter_features
        if self.inter_features is not None:
            self.inter_calculator = MixDescriptorCalculator(inter_features)
        if self_interaction and (self.intra_features is not None):
            if self.inter_features is None:
                msg = 'No edge features provided for self interaction but for intermolecular interaction, which will result in a dimension error.'
                raise ValueError(msg)
            if len(self.inter_features) != len(self.intra_features):
                msg = f'Number of intra features {len(self.intra_features)} does not match number of inter features {len(self.inter_features)}, which will result in a dimension error.'
                raise ValueError(msg)
            self.intra_calculator = MolDescriptorCalculator(self.intra_features)

    def forward(self, data):
        try:
            num_graphs = len(data.x_size_dict)
        except:
            num_graphs = 1
            print(
                'Warning: Pretransform -> Data object does not include information about number of graphs for each object, so it is assummed that only 1 graph is present.'
            )

        # create nodes (dummy)
        multi_graph_x = torch.zeros(num_graphs)

        # creade edges
        multi_graph_row, multi_graph_col, multi_graph_edge_attr = [], [], []
        # for each graph in data object
        for g_idx_1 in range(num_graphs):
            for g_idx_2 in range(num_graphs):
                # avoid duplicates
                if g_idx_2 < g_idx_1:
                    continue
                tmp_edge_feature = None
                if g_idx_1 == g_idx_2:
                    # self interaction
                    if not self.self_interaction:
                        continue
                    if self.intra_features is not None:
                        tmp_edge_feature = self.intra_calculator.calc(
                            data[f'smiles_mol_{g_idx_1}']
                        )
                # binary mol interaction
                elif self.inter_features is not None:
                    tmp_edge_feature = self.inter_calculator.calc(
                        [data[f'smiles_mol_{g_idx_1}'], data[f'smiles_mol_{g_idx_2}']]
                    )

                multi_graph_row += [g_idx_1, g_idx_2]
                multi_graph_col += [g_idx_2, g_idx_1]
                multi_graph_edge_attr.append(tmp_edge_feature)
                multi_graph_edge_attr.append(tmp_edge_feature)

        multi_graph_edge_index = torch.tensor(
            [multi_graph_row, multi_graph_col], dtype=torch.long
        )
        multi_graph_edge_attr = torch.stack(multi_graph_edge_attr)
        multi_graph_edge_index, multi_graph_edge_attr = torch_sparse.coalesce(
            multi_graph_edge_index, multi_graph_edge_attr, num_graphs, num_graphs
        )

        data['multi_graph_x'] = multi_graph_x
        data['multi_graph_edge_index'] = multi_graph_edge_index
        data['multi_graph_edge_attr'] = multi_graph_edge_attr
        data['multi_graph_size'] = num_graphs

        return data
