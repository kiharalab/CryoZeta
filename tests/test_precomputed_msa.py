import pytest

from cryozeta.data.msa_featurizer import InferenceMSAFeaturizer


@pytest.mark.parametrize(
    ("entity_type", "chain_type", "filename", "sequence"),
    [
        ("prot", "proteinChain", "mmseqs_other_hits.a3m", "ACDE"),
        ("rna", "rnaSequence", "rnacentral.a3m", "ACGU"),
    ],
)
def test_inference_reads_precomputed_msa(
    tmp_path, entity_type, chain_type, filename, sequence
):
    (tmp_path / filename).write_text(f">query\n{sequence}\n>hit\n{sequence[:-1]}-\n")
    assembly = [
        {
            chain_type: {
                "sequence": sequence,
                "msa": {"precomputed_msa_dir": str(tmp_path)},
            }
        }
    ]
    features = InferenceMSAFeaturizer.get_inference_msa_features_for_assembly(
        assembly, {"1": {1}}, msa_entity_type=entity_type
    )
    assert features["msa"].shape == (2, len(sequence))


def test_inference_requires_precomputed_msa_when_enabled():
    with pytest.raises(ValueError, match=r"require msa\.precomputed_msa_dir"):
        InferenceMSAFeaturizer.get_inference_msa_features_for_assembly(
            [{"proteinChain": {"sequence": "ACDE"}}], {"1": {1}}
        )
