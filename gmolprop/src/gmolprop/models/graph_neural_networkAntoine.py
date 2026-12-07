import torch
from torch import nn
from torch.nn import GRU, Linear, Sequential
from torch_geometric.nn import GCNConv, GINEConv, NNConv, Set2Set
from torch_geometric.nn.aggr import SetTransformerAggregation
from torch_scatter import scatter_add, scatter_max, scatter_mean

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class GNN_Antoine(nn.Module):
    def __init__(
        self,
        num_input_smiles=1,
        num_node_features=22,
        num_edge_features=6,
        num_multi_graph_edge_features=0,
        share_embedding=False,
        conv_type='NNConv',
        num_convs=3,
        use_gru=True,
        dim_fingerprint=64,
        pool_type='add',
        activation='LeakyReLU',
        dropout=0.0,
        task_type='regression',
        multi_channel_MLP=False,
        output_norm_subtrahent=None,
        output_norm_denumerator=None,
        multi_graph_layer='cat',
        multi_graph_conv_type=None,
        multi_graph_pool_type=None,
        num_targets=3,  # Antoine parameters
        extra_input_columns=None,
        num_graph_descriptors=0,
        **kwargs,
    ) -> None:
        super().__init__()

        print('\n---> Start init of GNN model.')

        ### Hyperparameters ###
        # architecture
        self.num_input_smiles = num_input_smiles
        # TODO: share MLP (e.g., act coeff.)
        # TODO: graph interaction
        self.num_targets = 3
        print(num_targets)
        self.share_embedding = share_embedding
        self.dim_fingerprint = dim_fingerprint
        self.conv_type = conv_type
        self.num_convs = num_convs
        self.use_gru = use_gru
        self.multi_gru = kwargs.get('multi_gru', False)
        if self.use_gru is False and self.multi_gru:
            msg = 'Error: you try use multiple GRUs but use of GRU is not active.'
            raise ValueError(msg)
        if self.conv_type in ['DMPNN'] and self.multi_gru:
            msg = 'Error: DMPNN uses the same weight matrix in the update step, so multiple layers cannot be implemented.'
            raise ValueError(msg)
        self.pool_type = pool_type
        self.multi_graph_layer = multi_graph_layer
        self.multi_graph_conv_type = multi_graph_conv_type
        self.multi_graph_pool_type = multi_graph_pool_type
        # MLP-prediction
        self.task_type = task_type
        self.num_clases = None
        if self.task_type == 'classification':
            self.num_classes = kwargs.get('num_classes', 2)
        self.dropout = dropout
        self.multi_channel_MLP = multi_channel_MLP
        self.extra_input_columns = extra_input_columns
        self.output_norm_subtrahent = output_norm_subtrahent
        self.output_norm_denumerator = output_norm_denumerator
        # Activation function
        # TODO: add smoooth activations
        if activation == 'LeakyReLU':
            self.act_func = nn.LeakyReLU
        elif activation == 'ReLU':
            self.act_func = nn.ReLU
        elif activation == 'ELU':
            self.act_func = nn.ELU
        else:
            msg = f'Activation function {activation} not implemented'
            raise NotImplementedError(msg)
        # data features
        self.num_node_features = num_node_features
        self.num_edge_features = num_edge_features
        self.num_graph_descriptors = num_graph_descriptors
        self.num_multi_graph_edge_features = num_multi_graph_edge_features

        ### Graph convolutions ###
        num_mpnn_parts = range(1)
        if self.num_input_smiles > 1 and not self.share_embedding:
            num_mpnn_parts = range(self.num_input_smiles)

        # node (and edge) feature dimension adjustment for message passing neural network (mpnn)
        self.mpnn_node_dim_init_lin = None
        self.mpnn_edge_dim_init_lin = None
        if self.conv_type in ['DMPNN']:
            self.mpnn_node_dim_init_lin = nn.ModuleList(
                [
                    torch.nn.Linear(
                        self.num_node_features + self.num_edge_features,
                        self.dim_fingerprint,
                    )
                    for _ in num_mpnn_parts
                ]
            )
            self.mpnn_node_dim_out_lin = nn.ModuleList(
                [
                    torch.nn.Linear(
                        self.num_node_features + self.dim_fingerprint,
                        self.dim_fingerprint,
                    )
                    for _ in num_mpnn_parts
                ]
            )
        else:
            self.mpnn_node_dim_init_lin = nn.ModuleList(
                [
                    torch.nn.Linear(self.num_node_features, self.dim_fingerprint)
                    for _ in num_mpnn_parts
                ]
            )
        if self.conv_type in ['GINEConv']:
            self.mpnn_edge_dim_init_lin = nn.ModuleList(
                [
                    torch.nn.Linear(self.num_edge_features, self.dim_fingerprint)
                    for _ in num_mpnn_parts
                ]
            )

        # message passing neural network (mpnn) layers
        self.mpnn_conv = nn.ModuleList([nn.ModuleList() for _ in num_mpnn_parts])
        self.mpnn_gru = nn.ModuleList([nn.ModuleList() for _ in num_mpnn_parts])
        for mpnn_idx in num_mpnn_parts:
            for _ in range(self.num_convs):
                nn_conv = self._get_message_passing_layer(
                    dim_in=self.dim_fingerprint,
                    dim_out=self.dim_fingerprint,
                    layer_type=self.conv_type,
                    mpnn_idx=mpnn_idx,
                    dim_edge=self.num_edge_features,
                )
                self.mpnn_conv[mpnn_idx].append(nn_conv)
                if self.conv_type in ['DMPNN']:
                    break  # TODO: doublecheck
                if use_gru:
                    gru = GRU(self.dim_fingerprint, self.dim_fingerprint)
                    self.mpnn_gru[mpnn_idx].append(gru)
                    # check if multiple GRUs are to be used
                    if not self.multi_gru:
                        break  # if False: one GRU for multiple processing steps = num_convs

        # special pooling
        dim_channel_in = self.dim_fingerprint  # vector dimension after pooling (does not change for add-, mean-, max-pooling)
        if self.pool_type in 'set2set':
            # set2set layer
            processing_steps = kwargs.get(
                'set2set_processing_steps', 3
            )  # set2set has optional argument of processing steps
            self.set2set = nn.ModuleList(
                [
                    Set2Set(dim_channel_in, processing_steps=processing_steps)
                    for _ in num_mpnn_parts
                ]
            )
            # set2set out
            dim_channel_in = (
                2 * dim_channel_in
            )  # vector dimension doubles through set2set pooling
        elif self.pool_type in ['SetTransformer', 'st', 'ST']:
            # TODO: add kwargs
            self.pool_fct = SetTransformerAggregation(
                channels=dim_channel_in,
                num_seed_points=1,
                num_encoder_blocks=2,
                num_decoder_blocks=2,
                heads=4,
                concat=True,
                layer_norm=False,
                dropout=0.0,
            )
        # TODO: add global attention

        # Multiple graphs per data point
        if self.num_input_smiles > 1:
            if self.multi_graph_layer == 'cat':
                dim_channel_in = self.num_input_smiles * dim_channel_in
            if self.multi_graph_layer == 'GNN':
                if self.multi_graph_conv_type in ['NNConv']:
                    self.mpnn_multi_graph = self._get_message_passing_layer(
                        dim_in=self.dim_fingerprint,
                        dim_out=self.dim_fingerprint,
                        layer_type=self.multi_graph_conv_type,
                        mpnn_idx=mpnn_idx,
                        dim_edge=self.num_multi_graph_edge_features,
                    )
                if self.multi_graph_pool_type == 'cat':
                    dim_channel_in = self.num_input_smiles * dim_channel_in

        # MLP: fingerprint -> property
        self.dropout_layer = nn.Dropout(p=self.dropout)
        num_outputs = self.num_targets
        print('self targets')
        print(self.num_targets)
        print(num_outputs)
        self.num_mlp_channels = 1
        if self.task_type == 'classification' and self.num_classes != 2:
            num_outputs = self.num_classes
        ## extra input dimensions due to graph features
        self.extra_dims_mlp = []
        if self.extra_input_columns is not None:
            if len(self.extra_input_columns) == 1 and self.num_targets > 1:
                # Use the same extra input for all targets
                self.extra_dims_mlp = [
                    len(self.extra_input_columns[0])
                    if self.extra_input_columns[0] is not None
                    else 0
                ] * self.num_targets
            else:
                for t_idx in range(self.num_targets):
                    self.extra_dims_mlp += [
                        len(self.extra_input_columns[t_idx])
                        if self.extra_input_columns[t_idx] is not None
                        else 0
                    ]
        else:
            self.extra_dims_mlp = [0 for _ in range(self.num_targets)]
        if self.multi_channel_MLP:
            print('Im multi channel MLP')
            num_outputs = 1
            self.num_mlp_channels = self.num_targets
        else:
            self.extra_dims_mlp = [sum(self.extra_dims_mlp)]
        self.layers_end = torch.nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(
                        dim_channel_in
                        + self.num_graph_descriptors * self.num_input_smiles,
                        # + self.extra_dims_mlp[mlp_idx], additional  input feature not considered because used in antoine equiation in the end
                        dim_channel_in,
                    ),
                    self.act_func(),
                    self.dropout_layer,
                    nn.Linear(dim_channel_in, int(dim_channel_in / 2)),
                    nn.Sigmoid(),
                    self.dropout_layer,
                    nn.Linear(int(dim_channel_in / 2), num_outputs),
                )
                for mlp_idx in range(self.num_mlp_channels)
            ]
        )

        print('---> Finished init of GNN model.')

    def forward(self, *input, **kwargs):
        """Forward pass
        Args:
            input:
            x_dp: feature vectors of all nodes within one graph, for all graphs
            edge_index_dp: connectivity matrix of graph objects.
        """  # noqa: D205
        latent_mode = kwargs.get('latent_mode', False)

        ### Get data ###
        # Get features for each graph of the data point - so x_dp[0]
        #
        (
            x_dp,
            edge_index_dp,
            edge_attr_dp,
            x_batch_dp,
            x_init_dp,
            eo_col_dp,
            graph_descriptor_dp,
        ) = [], [], [], [], [], [], []
        data = None
        squeeze_y = False

        if len(input) != 1:
            msg = 'Input for forward pass should be a single data batch.'
            raise ValueError(msg)
        data = input[0]

        for i in range(self.num_input_smiles):
            x_batch_dp.append(data[f'x_{i}_batch'])
            graph_descriptor_dp.append(data[f'graph_descriptor_{i}'])
            if self.conv_type in ['DMPNN']:
                x_dp.append(data[f'eo_x_{i}'])
                x_init_dp.append(data[f'x_{i}'])
                edge_index_dp.append(data[f'eo_index_{i}'])
                eo_col_dp.append(data[f'edge_index_{i}'][1])
            else:
                x_dp.append(data[f'x_{i}'])
                edge_index_dp.append(data[f'edge_index_{i}'])
                edge_attr_dp.append(data[f'edge_attr_{i}'])

        ### Message passing & Pooling ###

        graph_reprs = []
        mpnn_counter = 0
        for g_idx in range(len(x_dp)):
            # graph i of data point
            x = x_dp[g_idx]
            edge_index = edge_index_dp[g_idx]
            if self.conv_type in ['DMPNN']:
                x_init = x_init_dp[g_idx]
                edge_attr = None
                col = eo_col_dp[g_idx]
            else:
                edge_attr = edge_attr_dp[g_idx]
            x_batch = x_batch_dp[g_idx]

            out = self.act_func()(
                self.mpnn_node_dim_init_lin[mpnn_counter](x)
            )  # activation and layer wrapped in line
            out_init = out.detach().clone()
            if self.mpnn_edge_dim_init_lin is not None:
                edge_attr = self.mpnn_edge_dim_init_lin[mpnn_counter](edge_attr)
            h = out.unsqueeze(0)
            conv_l_idx = 0
            for i in range(self.num_convs):
                out = self.mpnn_conv[mpnn_counter][conv_l_idx](
                    out, edge_index, edge_attr
                )  # convolutional layer
                if self.conv_type in ['DMPNN']:
                    out = (
                        out_init + out
                    )  # skip connection to initial hidden edge feature vector
                out = self.act_func()(out)
                if self.use_gru:
                    out, h = self.mpnn_gru[mpnn_counter][conv_l_idx](
                        out.unsqueeze(0), h
                    )  # GRU
                out = out.squeeze(0)
                if ((self.use_gru and self.multi_gru) or (not self.use_gru)) and (
                    self.conv_type not in ['DMPNN']
                ):
                    conv_l_idx += 1

            # pooling -> graph embeddings
            x_forward = out  # node embeddings of i
            if self.conv_type in ['DMPNN']:
                m_x = scatter_add(out, col, dim=0)  # summing incoming bond features
                x_forward = torch.cat(
                    [x_init, m_x], dim=1
                )  # skip connection to initial atom features
                x_forward = self.act_func()(
                    self.mpnn_node_dim_out_lin[mpnn_counter](x_forward)
                )

            if 'add' in self.pool_type:
                h = scatter_add(x_forward, x_batch, dim=0)
            elif 'mean' in self.pool_type:
                h = scatter_mean(x_forward, x_batch, dim=0)
            elif 'max' in self.pool_type:
                h = scatter_max(x_forward, x_batch, dim=0)[0]
            elif 'set2set' in self.pool_type:
                h = self.set2set[mpnn_counter](x_forward, x_batch)
            elif self.pool_type in ['SetTransformer', 'st', 'ST']:
                h = self.pool_fct(x_forward, x_batch)
            else:
                raise

            # attach individual (for each molecule) graph descriptors
            if self.num_graph_descriptors > 0:
                h = torch.cat([h, graph_descriptor_dp[g_idx]], dim=1)

            graph_reprs.append(h)

            # next mpnn part
            if (self.num_input_smiles > 1) and (not self.share_embedding):
                mpnn_counter += 1

        # Graph interaction, TODO: add different interactions
        if self.num_input_smiles > 1:
            if self.multi_graph_layer == 'cat':
                h = torch.cat(graph_reprs, dim=1)
            elif self.multi_graph_layer == 'GNN':
                multi_graph_x = torch.cat(
                    list(map(torch.stack, zip(*graph_reprs, strict=False)))
                )
                multi_graph_edge_index = data['multi_graph_edge_index']
                multi_graph_edge_attr = data['multi_graph_edge_attr'].float()
                batch_idx_values = torch.arange(
                    0, data['multi_graph_size'].shape[0], 1
                ).to(device)  # get list of index values
                multi_graph_batch = torch.repeat_interleave(
                    batch_idx_values, data['multi_graph_size']
                )  # repeat each index value according to number of graphs in each multi graph
                multi_graph_x = self.act_func()(
                    self.mpnn_multi_graph(
                        multi_graph_x, multi_graph_edge_index, multi_graph_edge_attr
                    )
                )
                if 'add' in self.multi_graph_pool_type:
                    h = scatter_add(multi_graph_x, multi_graph_batch, dim=0)
                elif 'mean' in self.multi_graph_pool_type:
                    h = scatter_mean(multi_graph_x, multi_graph_batch, dim=0)
                elif (
                    'cat' in self.multi_graph_pool_type
                ):  # note that permutation invariance is not preserved and the same number of graphs per data point is assumed
                    h = multi_graph_x.view(data['multi_graph_size'].shape[0], -1)
                elif 'no_pooling' in self.multi_graph_pool_type:
                    h = multi_graph_x
                else:
                    msg = f'Type {self.multi_graph_pool_type} not implemented for multi graph pooling.'
                    raise NotImplementedError(msg)
        else:
            h = graph_reprs[0]

        # return molecular/mixture fingerprints
        if latent_mode:
            return h

        ### MLP-prediction ###
        y = torch.tensor([]).to(device)
        if self.extra_input_columns is not None:
            extra_graph_features = data.graph_features
        if self.multi_channel_MLP:  # for multi channel MLP
            for mlp_channel_idx in range(len(self.layers_end)):
                mlp_i_extra_dims = self.extra_dims_mlp[mlp_channel_idx]
                if mlp_i_extra_dims != 0:
                    if len(self.extra_input_columns) == 1 and self.num_targets > 1:
                        extra_feats = extra_graph_features
                    else:
                        start = sum(self.extra_dims_mlp[:mlp_channel_idx])
                        end = start + mlp_i_extra_dims
                        extra_feats = extra_graph_features[:, start:end]
                    h_extended = torch.cat((h, extra_feats), dim=1)
                else:
                    h_extended = h
                y = torch.cat((y, self.layers_end[mlp_channel_idx](h_extended)), dim=1)
        else:  # for single channel MLP
            total_extra_dim = sum(self.extra_dims_mlp)
            if total_extra_dim != 0:
                if len(self.extra_input_columns) == 1 and self.num_targets > 1:
                    # Repeat the shared features along feature dimension
                    repeated_feats = torch.cat(
                        [extra_graph_features] * self.num_targets, dim=1
                    )
                    h_extended = torch.cat((h, repeated_feats), dim=1)
                else:
                    # Concatenate extra features
                    h_extended = torch.cat(
                        (h, extra_graph_features[:, :total_extra_dim]), dim=1
                    )
            else:
                h_extended = h

            y_int = self.layers_end[0](
                h
            )  # pass only h not extended cuz that's used in the end

            A = y_int[:, 0:1]
            B = y_int[:, 1:2]
            C = y_int[:, 2:3]

            y = A - B / (
                extra_graph_features[:, :total_extra_dim] + C + 1e-8
            )  # epsilon to avoid division by zero

        if self.task_type == 'classification':
            if self.num_classes == 2:
                y = torch.sigmoid(y.view(-1)).view(-1, 1)
            # TODO: not tested
            else:
                y = torch.nn.Softmax(y.view(-1)).view(-1, 1)
        if squeeze_y:
            return y.squeeze()
        return y

    def _get_message_passing_layer(
        self, layer_type, dim_in, dim_out, mpnn_idx, dim_edge=None
    ):
        # Different message passing layers can be found at https://pytorch-geometric.readthedocs.io/en/latest/modules/nn.html#convolutional-layers
        if layer_type == 'NNConv':
            edge_nn = Sequential(
                Linear(dim_edge, 128), nn.ReLU(), Linear(128, dim_out * dim_out)
            )
            mpnn_layer = NNConv(dim_in, dim_out, edge_nn, aggr='add')
        elif layer_type == 'GINEConv':
            gine_nn = Sequential(
                Linear(dim_in, int(dim_out * 2)),
                nn.ReLU(),
                Linear(int(dim_out * 2), dim_out),
            )
            mpnn_layer = GINEConv(gine_nn, train_eps=True)
        elif layer_type == 'DMPNN':
            mpnn_layer = GCNConv(dim_in, dim_out, add_self_loops=False, normalize=False)
        else:
            msg = f'Conv type {layer_type} not implemented'
            raise NotImplementedError(msg)
        return mpnn_layer
