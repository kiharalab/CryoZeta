# Copyright (C) 2026 KiharaLab, Purdue University
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import json
import os
import shutil
from pathlib import Path

import pandas as pd
import typer

from cryozeta.utils.paths import resolve_entry_dir, validate_entry_names
from cryozeta.utils.progress import ProgressTracker

app = typer.Typer(help="Select best results from CryoZeta and CryoZeta-Interpolate")


@app.command()
def main(
    dump_dir: str = typer.Option(
        ...,
        help="Base output directory (contains per-entry subdirectories)",
    ),
    input_json_path: str = typer.Option(..., help="Path to input JSON file"),
    num_select: int = typer.Option(
        ..., min=1, help="Number of top results to select per entry"
    ),
    seeds: str = typer.Option(..., help="Seed value used during inference"),
):
    """Select the best results from CryoZeta and CryoZeta-Interpolate models.

    Reads scores from ``{dump_dir}/{name}/CryoZeta/saved_data/scores.csv`` and
    ``{dump_dir}/{name}/CryoZeta-Interpolate/saved_data/scores.csv``, then
    copies the top results to ``{dump_dir}/{name}/CryoZeta-Final/``.
    """
    with open(input_json_path) as f:
        data = json.load(f)
    try:
        pdb_list = validate_entry_names(data)
        for name in pdb_list:
            for stage in ("CryoZeta", "CryoZeta-Interpolate", "CryoZeta-Final"):
                resolve_entry_dir(dump_dir, name, stage)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--input-json-path") from exc
    tracker = ProgressTracker(
        "export",
        total=len(pdb_list),
        unit="entries",
        label="Combining best structures",
    )
    tracker.start(completed=0)

    # for each pdb_id, select the best num_select results from the two models
    # combined, based on recall_ccmask_ca, and save the results to the output_dir
    failures = 0
    for pdb_id in pdb_list:
        cryozeta_dir = f"{dump_dir}/{pdb_id}/CryoZeta"
        interpolate_dir = f"{dump_dir}/{pdb_id}/CryoZeta-Interpolate"
        combined_dir = f"{dump_dir}/{pdb_id}/CryoZeta-Final"

        scores_path = f"{cryozeta_dir}/saved_data/scores.csv"
        scores_interp_path = f"{interpolate_dir}/saved_data/scores.csv"

        has_cryozeta = os.path.exists(scores_path)
        has_interpolate = os.path.exists(scores_interp_path)

        # Skip only if neither file exists
        if not has_cryozeta and not has_interpolate:
            typer.echo(
                f"Skipping {pdb_id}: scores.csv not found in either model directory"
            )
            failures += 1
            tracker.advance(1, label=f"Missing scores ({pdb_id})")
            continue

        df_scores = pd.read_csv(scores_path) if has_cryozeta else pd.DataFrame()
        df_scores_interpolation = (
            pd.read_csv(scores_interp_path) if has_interpolate else pd.DataFrame()
        )

        results = []
        if has_cryozeta:
            for _index, row in df_scores.iterrows():
                if row["pdb_id"] == pdb_id:
                    results.append(
                        (
                            row["sample_idx"],
                            row["method"],
                            row["recall_ccmask_ca"],
                            "model1",
                        )
                    )
        if has_interpolate:
            for _index, row in df_scores_interpolation.iterrows():
                if row["pdb_id"] == pdb_id:
                    results.append(
                        (
                            row["sample_idx"],
                            row["method"],
                            row["recall_ccmask_ca"],
                            "model_interpolation",
                        )
                    )
        if not results:
            failures += 1
            tracker.advance(1, label=f"No scores to combine ({pdb_id})")
            continue
        results = sorted(results, key=lambda x: x[2], reverse=True)[:num_select]
        sources = []
        for sample_idx, method, _, model in results:
            stage_dir = cryozeta_dir if model == "model1" else interpolate_dir
            sources.append(
                Path(stage_dir)
                / f"seed_{seeds}"
                / f"predictions_{method}"
                / f"{pdb_id}_sample_{sample_idx}.cif"
            )
        missing = next((source for source in sources if not source.is_file()), None)
        if missing is not None:
            typer.echo(f"Missing structure for {pdb_id}: {missing}", err=True)
            failures += 1
            tracker.advance(1, label=f"Missing structure ({pdb_id})")
            continue
        os.makedirs(combined_dir, exist_ok=True)
        for i, source in enumerate(sources):
            destination = Path(combined_dir) / f"{pdb_id}_sample_{i}.cif"
            destination.unlink(missing_ok=True)
            shutil.copy(source, destination)
        tracker.advance(1, label=f"Combined {pdb_id}")

    if failures:
        typer.echo(
            f"No structures selected for {failures} of {len(pdb_list)} entries",
            err=True,
        )
        raise typer.Exit(1)
    tracker.finish(label="Ensemble export complete")
    typer.echo(f"Ensemble selection completed. Results saved to {dump_dir}")


if __name__ == "__main__":
    app()
