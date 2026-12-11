import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, global_max_pool, global_mean_pool

from attention import Transformer


class IDNAGAT(nn.Module):
    def __init__(self, num_node_features=3, aug_prob=0.5):
        super().__init__()
        self.gat1 = GATConv(num_node_features, 16, heads=4, dropout=0.1)
        self.gat2 = GATConv(64, 32, heads=4, dropout=0.1)
        self.gat3 = GATConv(128, 32, heads=4, dropout=0.1)
        self.skip_proj1 = nn.Linear(64, 128)
        self.skip_proj2 = nn.Linear(128, 128)
        self.multi_scale_fusion = nn.Linear(640, 128)
        self.aug_prob = aug_prob
        self.noise_scale = 0.01
        self.scale_range = (0.9, 1.1)

        self.conv1 = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        self.fusion_pre_bert = nn.Linear(32 * 41 + 128, 32 * 41)
        self.bert = Transformer(1, 41, 4, 100)
        self.fusion = nn.Linear(1312, 1024)
        self.block1 = nn.Sequential(
            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(),
        )
        self.block2 = nn.Sequential(
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            nn.Linear(64, 2),
            nn.Softmax(dim=1),
        )

    def forward(self, sequence, graph=None):
        sequence_features = self.conv1(sequence.permute(0, 2, 1))
        self._cnn_conv1_features = sequence_features
        sequence_features = self.conv2(sequence_features)
        sequence_features = self.conv3(sequence_features)
        self._cnn_features = sequence_features

        if graph is not None:
            nodes, edges, batch = graph.x, graph.edge_index, graph.batch
            graph1, attn1 = self.gat1(
                nodes, edges, return_attention_weights=True)
            graph1 = F.elu(graph1)
            graph2, attn2 = self.gat2(
                graph1, edges, return_attention_weights=True)
            graph2 = F.elu(graph2) + self.skip_proj1(graph1)
            graph3, attn3 = self.gat3(
                graph2, edges, return_attention_weights=True)
            graph3 = F.elu(graph3) + self.skip_proj2(graph2)

            self._gat_attentions = {
                "gat1": attn1,
                "gat2": attn2,
                "gat3": attn3,
            }
            self._gat_node_features = {
                "gat1": graph1.detach(),
                "gat2": graph2.detach(),
                "gat3": graph3.detach(),
            }

            pooled = torch.cat([
                global_mean_pool(graph1, batch),
                global_max_pool(graph1, batch),
                global_mean_pool(graph2, batch),
                global_max_pool(graph2, batch),
                global_mean_pool(graph3, batch),
                global_max_pool(graph3, batch),
            ], dim=1)
            graph_features = self.multi_scale_fusion(pooled)

            if self.training and torch.rand(1).item() < self.aug_prob:
                graph_features = graph_features + (
                    torch.randn_like(graph_features) * self.noise_scale)
                scale = torch.empty(1).uniform_(*self.scale_range).to(
                    graph_features.device)
                graph_features = graph_features * scale
                graph_features = F.dropout(
                    graph_features, p=0.1, training=True)

            sequence_flat = sequence_features.flatten(start_dim=1)
            fused = torch.cat([sequence_flat, graph_features], dim=1)
            fused = self.fusion_pre_bert(fused)
            bert_input = fused.view(sequence_features.size(0), 32, 41)
        else:
            bert_input = sequence_features

        encoded = self.bert(bert_input)
        self.attn = encoded
        encoded = encoded.flatten(start_dim=1)
        return self.block1(self.fusion(encoded))

    def predict_proba(self, sequence, graph):
        return self.block2(self.forward(sequence, graph))
