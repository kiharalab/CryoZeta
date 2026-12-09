import pytest

from cryozeta.data import ccd
from cryozeta.utils.host_memory import release_host_memory

pytestmark = pytest.mark.skipif(
    not __import__("pathlib").Path(ccd.COMPONENTS_FILE).exists()
    or not ccd.RKDIT_MOL_PKL.exists(),
    reason="CCD assets missing",
)


def _snapshot():
    aa = ccd.get_component_atom_array("ALA")
    info = ccd.get_ccd_ref_info("ALA")
    mol = ccd.get_component_rdkit_mol("ALA")
    return aa, info, mol


def test_clear_ccd_caches_reloads_identically():
    aa0, info0, mol0 = _snapshot()
    assert ccd.get_component_atom_array.cache_info().currsize > 0
    assert ccd._ccd_rdkit_mols

    ccd.clear_ccd_caches()
    assert ccd.get_component_atom_array.cache_info().currsize == 0
    assert ccd.get_ccd_ref_info.cache_info().currsize == 0
    assert ccd.biotite_load_ccd_cif.cache_info().currsize == 0
    assert ccd.gemmi_load_ccd_cif.cache_info().currsize == 0
    assert not ccd._ccd_rdkit_mols

    aa1, info1, mol1 = _snapshot()
    assert aa0 == aa1
    assert info0.keys() == info1.keys()
    for k in info0:
        assert repr(info0[k]) == repr(info1[k])
    assert mol0.GetNumAtoms() == mol1.GetNumAtoms()


def test_release_host_memory_runs():
    release_host_memory()
