import torch
from torch import nn

from gmolprop.models.graph_neural_network import GNN


class MLP(nn.Module):
    """Class defining MLP used as trunk net in DeepONet.

    Args:
        in_features: number of input features to trunk net, eg temperature, pressure and composition - 3
        out_features: nuumber of output features, needs to match the size of output of GNN (branch net)
        hidden_layers: number of hidden layers
    """  # noqa: E501

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_features: int,
        num_hidden_layers: int,
        activation: str,
    ) -> None:  # noqa: D107
        super().__init__()

        self.linear_in = nn.Linear(1, hidden_features)
        self.linear_out = nn.Linear(hidden_features, out_features)

        if activation == 'tanh':
            self.activation = torch.tanh
        elif activation == 'sigmoid':
            self.activation = torch.sigmoid
        elif activation == 'ReLU':
            self.activation = torch.relu
        self.layers = nn.ModuleList(
            [self.linear_in]
            + [
                nn.Linear(hidden_features, hidden_features)
                for _ in range(num_hidden_layers)
            ]
        )

        self.number_in_features = in_features

        if self.number_in_features >= 2:
            self.linear_in2 = nn.Linear(1, hidden_features)
            self.linear_out2 = nn.Linear(hidden_features, out_features)

            self.activation2 = torch.tanh
            self.layers2 = nn.ModuleList(
                [self.linear_in]
                + [
                    nn.Linear(hidden_features, hidden_features)
                    for _ in range(num_hidden_layers)
                ]
            )

        if self.number_in_features >= 3:
            self.linear_in3 = nn.Linear(1, hidden_features)
            self.linear_out3 = nn.Linear(hidden_features, out_features)

            self.activation3 = torch.tanh
            self.layers3 = nn.ModuleList(
                [self.linear_in]
                + [
                    nn.Linear(hidden_features, hidden_features)
                    for _ in range(num_hidden_layers)
                ]
            )

    def forward(self, data):
        x = data.graph_features

        if self.number_in_features == 1:
            for layer in self.layers:
                x = self.activation(layer(x))
            return self.linear_out(x)

        if self.number_in_features == 2:
            x1, x2 = x[:, 0:1], x[:, 1:2]

            for layer in self.layers:
                x1 = self.activation(layer(x1))

            for layer2 in self.layers2:
                x2 = self.activation(layer2(x2))

            return self.linear_out(x1), self.linear_out2(x2)

        if self.number_in_features == 3:
            x1, x2, x3 = x[:, 0:1], x[:, 1:2], x[:, 2:3]

            for layer in self.layers:
                x1 = self.activation(layer(x1))

            for layer2 in self.layers2:
                x2 = self.activation(layer2(x2))

            for layer3 in self.layers3:
                x3 = self.activation(layer3(x3))

            return self.linear_out(x1), self.linear_out2(x2), self.linear_out3(x3)

        raise NotImplementedError


class DeepEOSNet(nn.Module):
    """Class defining DeepONet object.

    Args:
        latent_features: size of output vector of branch and trunk net
        out_features: size of output of DeepEOSNet (final prediction)
        branch: Branch net object
        trunk: Trunk net object
    """

    def __init__(
        self,
        num_latent_features=40,
        num_target_final=1,  # number of targets of DeepONet (actual properties to be predicted), number targets further down is of GNN so here num latent features
        num_hidden_feat_trunk=40,
        num_hidden_layers_trunk=3,
        num_input_smiles=1,
        num_targets=1,
        num_node_features=22,
        num_edge_features=6,
        num_graph_descriptors=0,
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
        extra_input_columns=None,
        output_norm_subtrahent=None,
        output_norm_denumerator=None,
        multi_graph_layer='cat',
        multi_graph_conv_type=None,
        multi_graph_pool_type=None,
        activation_trunk='tanh',
        **kwargs,
    ) -> None:
        super().__init__()

        print('\n---> Start init of GNN model.')

        # in GNN num targets needs to be latent features
        self.output_norm_subtrahent = output_norm_subtrahent
        self.output_norm_denumerator = output_norm_denumerator
        self.num_target_final = num_target_final
        self.branch = GNN(
            num_input_smiles,
            num_node_features,
            num_edge_features,
            num_multi_graph_edge_features,
            share_embedding,
            conv_type,
            num_convs,
            use_gru,
            dim_fingerprint,
            pool_type,
            activation,
            dropout,
            task_type,
            multi_channel_MLP,
            output_norm_subtrahent,
            output_norm_denumerator,
            multi_graph_layer,
            multi_graph_conv_type,
            multi_graph_pool_type,
            num_targets=num_latent_features,
            extra_input_columns=None,
            num_graph_descriptors=0,
            **kwargs,
        )
        if extra_input_columns is None:
            msg = 'DeepEOSNet can only be used when additional input column is specified, please specify an additional input column or switch to GNN model'
            raise ValueError(msg)
        self.trunk = MLP(
            in_features=len(extra_input_columns[0]),
            out_features=num_latent_features,
            hidden_features=num_latent_features,
            num_hidden_layers=num_hidden_layers_trunk,
            activation=activation_trunk,
        )

    def forward(self, *input, **kwargs):
        data = None
        squeeze_y = False

        if len(input) != 1:
            msg = 'Input for forward pass should be a single data batch.'
            raise ValueError(msg)
        data = input[0]

        if self.trunk.number_in_features == 1:
            if self.num_target_final == 1:
                return torch.mul(self.trunk(data), self.branch(data)).sum(
                    dim=1, keepdim=True
                )
            msg = 'The case of multiple targets still needs to be investigated and implemented'
            raise NotImplementedError(msg)

        if self.trunk.number_in_features == 2:
            x1, x2 = self.trunk(data)
            x = x1 * x2
            if self.num_target_final == 1:
                return torch.mul(x, self.branch(data)).sum(dim=1, keepdim=True)
            msg = 'The case of multiple targets still needs to be investigated and implemented'
            raise NotImplementedError(msg)

        if self.trunk.number_in_features == 3:
            x1, x2, x3 = self.trunk(data)
            x = x1 * x2 * x3
            if self.num_target_final == 1:
                return torch.mul(x, self.branch(data)).sum(dim=1, keepdim=True)
            msg = 'The case of multiple targets still needs to be investigated and implemented'
            raise NotImplementedError(msg)

        raise NotImplementedError
