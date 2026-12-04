from types import SimpleNamespace

import pytest
import torch

from cryozeta.data import json_to_feature
from cryozeta.data.em_features import MrcObject, make_em_features


@pytest.mark.parametrize(
    ("n_tokens", "options", "expected"),
    [(6966, {}, 6269), (1, {}, 1), (3000, {"support_point_ratio": 1.25}, 3750)],
)
def test_inference_support_point_target(monkeypatch, n_tokens, options, expected):
    monkeypatch.setattr(json_to_feature, "add_entity_atom_array", lambda sample: sample)
    monkeypatch.setattr(
        json_to_feature.SampleDictToFeatures, "get_atom_array", lambda self: None
    )
    monkeypatch.setattr(
        json_to_feature,
        "AtomArrayTokenizer",
        lambda _: SimpleNamespace(get_token_array=lambda: None),
    )
    monkeypatch.setattr(
        json_to_feature,
        "Featurizer",
        lambda *_: SimpleNamespace(
            get_all_input_features=lambda: {"restype": torch.empty(n_tokens, 0)}
        ),
    )
    for name in ("make_seq_mask", "get_pointpair", "get_pointresiduepair"):
        monkeypatch.setattr(json_to_feature, name, lambda features, *_: features)
    sampler_calls = []

    def fake_load_detection_pt(_, target, *, em_file):
        sampler_calls.append((target, em_file))
        return {}

    monkeypatch.setattr(json_to_feature, "load_detection_pt", fake_load_detection_pt)
    sample = {"name": "test", "sequences": [], "em_file": "test.pt"}
    json_to_feature.SampleDictToFeatures(sample, "", **options).get_feature_dict()
    assert sampler_calls == [(expected, "test.pt")]


def test_thinning_support_points_keeps_features_aligned():
    mrc = MrcObject(
        file_id="test",
        ca_data=torch.arange(15).reshape(5, 3).float(),
        aa_data=torch.rand(5, 28),
        cluster=torch.arange(5),
        ca_prob=torch.rand(5, 3),
        interpolate_confidence=torch.rand(5, 5, 5, 3),
    )
    features = make_em_features(mrc, 3)
    selected = features["cluster"]
    assert selected.numel() == 3
    torch.testing.assert_close(features["em_support_points"], mrc.ca_data[selected])
    torch.testing.assert_close(features["aa_feature"], mrc.aa_data[selected])
    torch.testing.assert_close(features["ca_prob"], mrc.ca_prob[selected])
    torch.testing.assert_close(
        features["interpolate_confidence"],
        mrc.interpolate_confidence[selected][:, selected],
    )


def test_retaining_all_detection_points_skips_pairwise_sampling(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("all detection points fit within the target")

    monkeypatch.setattr(torch, "cdist", fail)
    mrc = MrcObject(
        file_id="test",
        ca_data=torch.arange(9).reshape(3, 3).float(),
        aa_data=torch.rand(3, 28),
        cluster=torch.arange(3),
        ca_prob=torch.rand(3, 3),
        interpolate_confidence=torch.rand(3, 3, 5, 3),
    )
    features = make_em_features(mrc, 4)
    for key, expected in (
        ("em_support_points", mrc.ca_data),
        ("all_support_points", mrc.ca_data),
        ("cluster", mrc.cluster),
        ("ca_prob", mrc.ca_prob),
        ("aa_feature", mrc.aa_data),
        ("interpolate_confidence", mrc.interpolate_confidence),
    ):
        torch.testing.assert_close(features[key], expected)
