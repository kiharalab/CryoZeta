#!/usr/bin/env python3
"""Recreate a panel input from the public assembly and existing project MSAs."""

import csv
import gzip
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import gemmi

POLYMERS = {
    "polypeptide(L)": ("proteinChain", "ACDEFGHIKLMNPQRSTVWYX"),
    "polyribonucleotide": ("rnaSequence", "ACGUN"),
    "polydeoxyribonucleotide": ("dnaSequence", "ACGTN"),
}


def fetch(url, path):
    if path.is_file() and path.stat().st_size:
        return
    partial = path.with_suffix(".partial")
    subprocess.run(
        ["curl", "-fLsS", "--retry", "3", "--max-time", "600", "-o", partial, url],
        check=True,
    )
    with gzip.open(partial, "rb") as stream:
        if not stream.read(1):
            raise ValueError(f"Empty gzip file: {url}")
    partial.replace(path)


def query_sequence(path):
    if not path.is_file():
        return None
    with path.open() as handle:
        header = handle.readline()
        if not header.startswith(">"):
            return None
        sequence = []
        for line in handle:
            if line.startswith(">"):
                break
            sequence.append(line.strip())
    return "".join(sequence)


def msa_folder(kind, sequence, protein, protein_ids, rna, scratch):
    key = hashlib.sha256(sequence.encode()).hexdigest()
    if kind == "proteinChain":
        folder = protein / protein_ids.get(sequence, key)
        files = [
            folder / name for name in ("uniref100_hits.a3m", "mmseqs_other_hits.a3m")
        ]
        if any(query_sequence(path) != sequence for path in files):
            raise ValueError(f"Missing or mismatched protein MSA: {folder}")
        return folder

    alignment = rna / key / "rna_msa.a3m"
    if query_sequence(alignment) != sequence:
        alignment = next(
            (
                path
                for path in rna.glob("*/rna_msa.a3m")
                if query_sequence(path) == sequence
            ),
            None,
        )
        if alignment is None:
            raise ValueError(f"Missing RNA MSA for {key}")
    folder = scratch / key
    folder.mkdir(parents=True, exist_ok=True)
    link = folder / "rnacentral.a3m"
    if not link.exists():
        link.symlink_to(alignment)
    return folder


def main():
    run, project, pdb = sys.argv[1:]
    run, project = Path(run), Path(project)
    with Path(__file__).with_name("support_points_panel.csv").open() as handle:
        row = next(row for row in csv.DictReader(handle) if row["pdb"] == pdb)
    emdb = row["emdb"]
    name = f"{emdb}_{pdb.lower()}"
    entry = run / "inputs" / name
    entry.mkdir(parents=True, exist_ok=True)
    cif = entry / f"{pdb}.cif.gz"
    map_path = entry / f"{emdb}.map.gz"
    fetch(f"https://files.rcsb.org/download/{pdb}-assembly1.cif.gz", cif)
    fetch(
        f"https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-{emdb}/map/emd_{emdb}.map.gz",
        map_path,
    )

    protein = project / "huggingface/emp_2604_test_representatives/msa"
    rna = project / "dataset/emp_2604/msa/na"
    with (protein / "sequence_manifest.csv").open() as handle:
        protein_ids = {
            item["sequence"]: item["msa_id"] for item in csv.DictReader(handle)
        }
    block = gemmi.cif.read(str(cif)).sole_block()
    sites = block.find(
        "_atom_site.", ["label_asym_id", "label_entity_id", "pdbx_PDB_model_num"]
    )
    counts = Counter(
        {asym: entity for asym, entity, model in sites if model == "1"}.values()
    )
    sequences = []
    residues = 0
    for entity, raw_kind, raw_sequence in block.find(
        "_entity_poly.", ["entity_id", "type", "pdbx_seq_one_letter_code_can"]
    ):
        count = counts[entity]
        if not count:
            continue
        kind, alphabet = POLYMERS[gemmi.cif.as_string(raw_kind)]
        replacement = "X" if kind == "proteinChain" else "N"
        canonical = "".join(gemmi.cif.as_string(raw_sequence).split()).upper()
        if not canonical.isalpha() or not canonical.isascii():
            raise ValueError(f"Unexpected canonical sequence encoding in {name}")
        sequence = "".join(
            letter if letter in alphabet else replacement for letter in canonical
        )
        fields = {"sequence": sequence, "count": count}
        if kind != "dnaSequence":
            folder = msa_folder(
                kind, sequence, protein, protein_ids, rna, entry / "rna"
            )
            fields["msa"] = {
                "precomputed_msa_dir": str(folder),
                "pairing_db": "uniprot",
            }
        sequences.append({kind: fields})
        residues += count * len(sequence)
    if residues != int(row["residues"]):
        raise ValueError(
            f"{name}: assembly has {residues} residues, expected {row['residues']}"
        )
    item = dict(
        name=name,
        modelSeeds=[101],
        resolution=float(row["resolution"]),
        contour_level=float(row["contour"]),
        map_path=str(map_path),
        sequences=sequences,
    )
    (entry / "input.json").write_text(json.dumps([item], indent=2))
    print(f"Prepared {name}: {residues} polymer residues", flush=True)


if __name__ == "__main__":
    main()
