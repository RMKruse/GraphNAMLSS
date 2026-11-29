import pytest

from graphnamlss.graph_encoder import (
    GraphEncoderInput,
    GraphMetadata,
    TracerBulletGraphEncoder,
)
from graphnamlss.graph_contribution import CenteredGraphContribution
from graphnamlss.testing.synthetic_traffic import load_synthetic_traffic_fixture


def test_centered_graph_contribution_keeps_each_parameter_zero_mean():
    torch = pytest.importorskip("torch")
    embeddings = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 5.0], [7.0, 11.0]],
            [[13.0, 17.0], [19.0, 23.0], [29.0, 31.0]],
        ],
        dtype=torch.float32,
    )
    contribution = CenteredGraphContribution(
        parameter_names=("mu", "sigma"),
        embedding_dim=2,
        centering="batch",
    )
    with torch.no_grad():
        contribution.heads["mu"].weight.copy_(torch.tensor([[1.0, 0.0]]))
        contribution.heads["mu"].bias.zero_()
        contribution.heads["sigma"].weight.copy_(torch.tensor([[0.0, 1.0]]))
        contribution.heads["sigma"].bias.zero_()

    result = contribution(embeddings)

    assert result.eta_shape == (2, 3, 2)
    assert result.contribution_shape == (2, 3, 2)
    assert result.centered_contributions[..., 0].mean().item() == pytest.approx(0.0)
    assert result.centered_contributions[..., 1].mean().item() == pytest.approx(
        0.0, abs=1e-6
    )
    assert torch.equal(result.eta, result.centered_contributions)


def test_graph_gates_modulate_contributions_before_predictor_addition():
    torch = pytest.importorskip("torch")
    embeddings = torch.tensor([[[1.0], [3.0], [5.0]]], dtype=torch.float32)
    local_eta = torch.tensor(
        [[[10.0, -1.0], [10.0, -1.0], [10.0, -1.0]]],
        dtype=torch.float32,
    )
    contribution = CenteredGraphContribution(
        parameter_names=("mu", "sigma"),
        embedding_dim=1,
        gate_init={"mu": 0.0, "sigma": 2.0},
        centering="none",
    )
    with torch.no_grad():
        contribution.heads["mu"].weight.fill_(1.0)
        contribution.heads["mu"].bias.zero_()
        contribution.heads["sigma"].weight.fill_(1.0)
        contribution.heads["sigma"].bias.zero_()

    result = contribution(embeddings, local_eta=local_eta)

    assert torch.equal(result.eta[..., 0], local_eta[..., 0])
    torch.testing.assert_close(
        result.eta[..., 1],
        torch.tensor([[1.0, 5.0, 9.0]], dtype=torch.float32),
    )
    assert result.gate_values == pytest.approx({"mu": 0.0, "sigma": 2.0})
    assert result.gate_rows() == [
        {"parameter": "mu", "gate": 0.0},
        {"parameter": "sigma", "gate": 2.0},
    ]


def test_graph_contribution_shapes_on_synthetic_graph_encoder_inputs():
    torch = pytest.importorskip("torch")
    fixture = load_synthetic_traffic_fixture(seed=11)
    feature_names = tuple(
        metadata.name
        for metadata in fixture.neighbor_feature_metadata
        if metadata.dtype == "continuous"
    )
    features = _sensor_time_neighbor_features(
        torch, fixture, time_indices=(12, 13), feature_names=feature_names
    )
    metadata = GraphMetadata.from_edges(
        node_ids=fixture.sensors,
        edges=fixture.adjacency,
    )
    encoder = TracerBulletGraphEncoder(
        input_dim=len(feature_names),
        embedding_dim=5,
    )
    contribution = CenteredGraphContribution(
        parameter_names=("mu", "sigma"),
        embedding_dim=5,
        gate_init={"mu": 0.5, "sigma": 1.5},
    )

    embeddings = encoder(GraphEncoderInput(features=features, metadata=metadata))
    result = contribution(embeddings)

    assert result.eta_shape == (2, len(fixture.sensors), 2)
    assert result.contribution_shape == (2, len(fixture.sensors), 2)
    assert result.gate_rows() == [
        {"parameter": "mu", "gate": pytest.approx(0.5)},
        {"parameter": "sigma", "gate": pytest.approx(1.5)},
    ]


def _sensor_time_neighbor_features(torch, fixture, *, time_indices, feature_names):
    observations = {
        (observation.sensor_id, observation.time_index): observation
        for observation in fixture.observations
    }
    return torch.tensor(
        [
            [
                [
                    observations[(sensor_id, time_index)].neighbor_covariates[
                        feature_name
                    ]
                    for feature_name in feature_names
                ]
                for sensor_id in fixture.sensors
            ]
            for time_index in time_indices
        ],
        dtype=torch.float32,
    )


def _fixed_head_contribution(torch, **kwargs):
    contribution = CenteredGraphContribution(
        parameter_names=("mu", "sigma"), embedding_dim=2, **kwargs
    )
    with torch.no_grad():
        contribution.heads["mu"].weight.copy_(torch.tensor([[1.0, 0.0]]))
        contribution.heads["mu"].bias.zero_()
        contribution.heads["sigma"].weight.copy_(torch.tensor([[0.0, 1.0]]))
        contribution.heads["sigma"].bias.zero_()
    return contribution


def _training_embeddings(torch):
    # Raw mu contributions 1, 3, 7, 13, 19, 29: mean 12, population std sqrt(566/6).
    return torch.tensor(
        [
            [[1.0, 2.0], [3.0, 5.0], [7.0, 11.0]],
            [[13.0, 17.0], [19.0, 23.0], [29.0, 31.0]],
        ],
        dtype=torch.float32,
    )


def test_reference_centering_uses_training_statistics_not_batch_mates():
    torch = pytest.importorskip("torch")
    contribution = _fixed_head_contribution(torch, centering="reference")
    contribution.fit_reference(_training_embeddings(torch))
    held_out = torch.tensor([[[100.0, 0.0], [12.0, 0.0], [-4.0, 0.0]]])

    whole_batch = contribution(held_out)
    first_row_alone = contribution(held_out[:, :1])

    assert whole_batch.centered_contributions[0, :, 0].tolist() == pytest.approx(
        [88.0, 0.0, -16.0]
    )
    torch.testing.assert_close(
        first_row_alone.centered_contributions[0, 0],
        whole_batch.centered_contributions[0, 0],
    )


def test_reference_centering_requires_fitted_training_statistics():
    torch = pytest.importorskip("torch")
    contribution = _fixed_head_contribution(torch, centering="reference")

    with pytest.raises(ValueError, match="fit_reference"):
        contribution(torch.zeros((1, 3, 2)))


def test_unit_std_normalization_makes_the_gate_the_training_contribution_scale():
    torch = pytest.importorskip("torch")
    training = _training_embeddings(torch)
    contribution = _fixed_head_contribution(
        torch,
        centering="reference",
        normalization="unit_std",
        gate_init={"mu": 2.0, "sigma": 0.5},
    )
    contribution.fit_reference(training)

    on_training = contribution(training)
    held_out = contribution(torch.tensor([[[100.0, 0.0]]]))

    gated_mu = on_training.gated_contributions[..., 0]
    assert gated_mu.mean().item() == pytest.approx(0.0, abs=1e-5)
    assert gated_mu.std(unbiased=False).item() == pytest.approx(2.0, rel=1e-4)
    # (100 - 12) / sqrt(566 / 6) = 9.06048...
    assert held_out.centered_contributions[0, 0, 0].item() == pytest.approx(
        9.06048, rel=1e-4
    )
    assert held_out.gated_contributions[0, 0, 0].item() == pytest.approx(
        18.12096, rel=1e-4
    )


def test_unit_std_normalization_in_batch_mode_standardizes_each_parameter():
    torch = pytest.importorskip("torch")
    contribution = _fixed_head_contribution(
        torch, centering="batch", normalization="unit_std"
    )

    result = contribution(_training_embeddings(torch))

    for parameter_index in range(2):
        values = result.centered_contributions[..., parameter_index]
        assert values.mean().item() == pytest.approx(0.0, abs=1e-5)
        assert values.std(unbiased=False).item() == pytest.approx(1.0, rel=1e-4)
