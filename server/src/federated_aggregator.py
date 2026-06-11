import numpy as np

class FederatedAggregator:

    def __init__(self, client_weights, sample_counts):

        self.client_weights = client_weights
        self.sample_counts = sample_counts

    def aggregate(self):

        total_samples = sum(self.sample_counts)

        aggregated_weights = []

        num_layers = len(self.client_weights[0])

        for layer_idx in range(num_layers):

            layer_sum = np.zeros_like(
                self.client_weights[0][layer_idx]
            )

            for weights, n_samples in zip(
                self.client_weights,
                self.sample_counts
            ):
                layer_sum += (
                    weights[layer_idx] * n_samples
                )

            layer_sum /= total_samples

            aggregated_weights.append(layer_sum)

        return aggregated_weights