# CryoZeta

[![Version](https://img.shields.io/badge/version-0.3.0-blue)](pyproject.toml)
[![Python](https://img.shields.io/badge/python-3.12-blue?logo=python)](https://python.org)
[![CUDA](https://img.shields.io/badge/CUDA-13.4%20%7C%2012.9-green?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![pixi](https://img.shields.io/badge/pixi-0.84.2-blue?logo=pixi)](https://pixi.sh)
[![Ruff](https://img.shields.io/badge/Ruff-0.15.1-yellow?logo=ruff)](https://github.com/astral-sh/ruff)
[![prek](https://img.shields.io/badge/prek-0.3.2-green?logo=git)](https://github.com/kawarabiyu/prek)

<img src="resources/cryozeta-banner.png" alt="CryoZeta Banner" width="100%"/>

<img src="resources/cryozeta-workflow.png" alt="CryoZeta Workflow" width="100%"/>

CryoZeta is a de novo macromolecular structure modeling tool that integrates cryo-EM density information with a diffusion-model-based structure prediction pipeline.

Kihara Lab website: https://kiharalab.org/
Kihara Lab EM server: https://em.kiharalab.org/algorithm/CryoZeta

## News

### CryoZeta 0.3.0

CryoZeta 0.3.0 adds a Web UI, automatically selects Triton kernels for
eligible CUDA operations, and replaces the fixed 2,000-point cap with a
configurable support-point ratio (default `0.9`).

**Largest tested assembly on NVIDIA A100 PCIe 80 GB:** 6VQ9 completed in
about **1 h 45 min** from map detection to CIF export with **5,566 tokens**
and **4,618 support points**. MSA preparation was excluded.

When upgrading from 0.2.x, install the environment that matches your NVIDIA
driver as described in [Setup](#setup). Remove `--use_memory_efficient_kernel`
and `--use_deepspeed_evo_attention` from saved launch commands. CryoZeta reads
precomputed `.a3m` files through `msa.precomputed_msa_dir` for chains with MSA
features enabled. Generate those files separately or disable MSA features as
described in [Prepare Input JSON](#prepare-input-json).

### 2026-04-22 — Apptainer packaging

The bundled image and launch scripts are available on [Hugging Face](https://huggingface.co/KiharaLab/CryoZeta/tree/main/apptainer).

## Apptainer

Build a SIF from this checkout with [Apptainer.def](Apptainer.def). The image
uses the same locked Pixi environment and launch scripts as the native setup.
It reads checkpoints, CCD files, and examples from an external assets directory.
See the [Apptainer guide](docs/apptainer.md) for build, download, and launch
commands.

## Setup

Estimated time: < 15 minutes

### Hardware Requirements

- NVIDIA GPU with **compute capability 8.0 or newer (SM80+)** and at least 32 GB of GPU memory.
- Linux x86-64 with glibc 2.31 or newer, or ARM64 with glibc 2.35 or newer.
- NVIDIA Linux driver that reports **CUDA 12.9 or newer** in `nvidia-smi`. Use the standard environment when it reports CUDA 13.4 or newer.

### 1. Install host tools and Pixi

Native setup uses Git, CMake 3.16 or newer, and Make to build TEASER++. Pixi supplies Python, the GPU runtime, and the C/C++ compilers. Install the native tools and shared libraries if your system does not already provide them.

<details>
<summary><b>Ubuntu 24.04 package example</b></summary>

```bash
sudo apt install ca-certificates curl git cmake make libgl1 libglib2.0-0t64 libgomp1 libxrender1
```

On Ubuntu 22.04, use `libglib2.0-0` in place of `libglib2.0-0t64`.

</details>

Install Pixi for your host architecture:

```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

Use Pixi 0.84.2 or newer for the v7 lockfile. For an existing user install,
run `pixi self-update` and check `pixi --version` in the launcher shell. If a
system Pixi takes precedence, add the updated binary to the front of `PATH`
(e.g. `export PATH="$HOME/.pixi/bin:$PATH"`). See the
[Pixi installation guide](https://pixi.sh/latest/#installation) for other methods.

### 2. Clone and set up the project

```bash
git clone https://github.com/kiharalab/CryoZeta.git
cd CryoZeta
```

Choose the setup for your machine. Each setup installs dependencies, downloads the weights and examples, and builds [TEASER++](https://github.com/MIT-SPARK/TEASER-plusplus).

| CUDA reported by `nvidia-smi` | Setup command | Inference | Development |
| ----------------------------- | ------------- | --------- | ----------- |
| 13.4 or newer | `pixi run setup` | `default` | `dev` |
| 12.9 through 13.3 | `pixi run -e cu12 setup` | `cu12` | `dev-cu12` |

<a id="set-up-on-arm64-hosts"></a>

On a GPU-less build or login node, set `CONDA_OVERRIDE_CUDA` to the selected
environment's version (`13.4` or `12.9`) and `CONDA_OVERRIDE_CUDA_ARCH=8.0`
when installing for a GPU node.

Both environments use conda-forge GPU builds of PyTorch on x86-64 and ARM64.
Pixi selects the host architecture automatically. On ARM64, the first setup
builds Biotite and Biotraj from source using the Pixi toolchain.

If you need to download assets separately, use the `download-assets` task.

```bash
pixi run download-assets
```

<details>
<summary><b>Pixi environment overrides</b></summary>

The demo launchers select an environment for the chosen GPU and driver. To
use the CUDA 12.9 environment explicitly, pass `--env cu12` to
the launcher or start `pixi shell -e cu12`. For a single Pixi command:

```bash
pixi run -e cu12 cryozeta-detection json-run assets/examples/example.json output/example --device cuda
```

For existing Pixi commands, replace `cu13` and `cu13-arm64` with `default`, or
`dev-cu13` and `dev-cu13-arm64` with `dev`. The demo launchers still accept the
old names as aliases.

</details>

CryoZeta selects optimized CUDA kernels automatically. Raw structures follow
diffusion sample order, and fitted structures are ranked by map-fit score. For
confidence outputs or help migrating an older command, see the
[inference settings guide](docs/inference-kernels.md).

## Usage

### Web UI

```bash
pixi run --locked webui --workspace-dir /path/to/workspace
```

For drivers reporting CUDA 12.9 through 13.3, add `-e cu12` to `pixi run`.
`--workspace-dir` defaults to the current directory; the server writes each
job's `<input_name>.json` and outputs under `<workspace>/outputs/<job_id>/`.
Open <http://127.0.0.1:8501> to preview density maps, run predictions, track
jobs, and inspect fitted structures in Mol\*. For LAN access and container
commands, see the [Web UI guide](docs/apptainer.md#cryozeta-web-ui).

### Quick Start

```bash
bash /path/to/CryoZeta/inference_demo.sh
```

This runs the full CryoZeta pipeline on the bundled example (`assets/examples/example.json`) and writes results to `output/example/`. The launcher selects a Pixi environment from your GPU and driver.

To restrict the predicted structures to the density support of the experimental map, pass `--mask-filter`:

```bash
bash /path/to/CryoZeta/inference_demo.sh --mask-filter
```

See [Density-Support Mask Filtering](#density-support-mask-filtering) below.

After setup, `inference_demo.sh`, `large_inference_demo.sh`, and the
`cryozeta-*` entry points can be run both inside the CryoZeta repository root
and from outside it.

### Adjust EM support points

By default, inference targets 0.9 support points per model token, rounded
down to at least one, and uses all available points if fewer were detected.
Lower the ratio to reduce point-pair GPU memory. Staged inference applies
the ratio to the token count and available points of each stage.

```bash
bash /path/to/CryoZeta/inference_demo.sh --support-point-ratio 0.75
bash /path/to/CryoZeta/large_inference_demo.sh --example 9nb5 --support-point-ratio 0.75
```

In the Web UI, set **Support Point Ratio** in **Run Configuration**. See the
[inference settings guide](docs/inference-kernels.md#em-support-points)
for all interfaces.

### Large Structure Inference

Use `large_inference_demo.sh` for large-complex cycle prediction with stage-wise EM filtering:

```bash
bash /path/to/CryoZeta/large_inference_demo.sh --example 0
```

`--example` selects exactly one entry from `assets/examples/large_examples.json` (by 0-based index or `name`):

```bash
bash /path/to/CryoZeta/large_inference_demo.sh --example 9nb5
```

This script runs detection, cycle prediction, and stage combination for the selected entry and writes outputs to `output/large_examples/`.

#### Multi-chain stages

By default, each inference stage models up to 2,800 polymer residues. Chains are packed
round-robin across entities (one copy per entity per pass, longest entity
first), so a single step can model several chains from distinct entities
together. Pass `--max-residues-per-stage` to lower the budget and force more
stages:

```bash
# Stage-wise split smoke test with the small multi-entity example
# (9b0l: 805 residues across 5 entities)
bash /path/to/CryoZeta/large_inference_demo.sh \
  -i assets/examples/example.json \
  --max-residues-per-stage 600
```

With a budget of 600, the 9b0l example runs as two stages: protein + 3 DNA
strands (558 residues) first, then the RNA strand (247 residues).

### Prepare Input JSON

The input is a JSON file containing a list of entries. Each entry describes one
cryo-EM target. See `assets/examples/example.json` for a complete example.

```json
[
    {
        "name": "9b0l",
        "modelSeeds": [],
        "map_path": "examples/emd_44046.map.gz",
        "resolution": 2.99,
        "contour_level": 0.3,
        "sequences": [ ... ]
    }
]
```

| Field | Type | Description |
|-------|------|-------------|
| `name` | string | A unique identifier for the entry (used as the output directory name). |
| `modelSeeds` | list | Reserved for future use (can be left empty `[]`). |
| `map_path` | string | Path to the cryo-EM density map (`.map` or `.map.gz`). |
| `resolution` | float | Resolution of the cryo-EM map in angstroms. |
| `contour_level` | float | Recommended contour level for the map. Also seeds the density-support mask when `--mask-filter` is enabled. |
| `sequences` | list | List of biomolecular chains in the complex (see below). |

#### Sequence Types

Each element in `sequences` is an object with exactly one of the following keys:

- **`proteinChain`** -- a protein chain.
- **`dnaSequence`** -- a DNA strand.
- **`rnaSequence`** -- an RNA strand.

Every sequence object contains:

| Field | Type | Description |
|-------|------|-------------|
| `sequence` | string | One-letter residue/nucleotide codes. |
| `count` | int | Number of identical copies of this chain in the complex. |
| `msa` | object | MSA information for protein and RNA inference. DNA does not require MSA information. |

The `msa` object has the following fields:

| Field | Type | Description |
|-------|------|-------------|
| `precomputed_msa_dir` | string | Path to a directory containing precomputed MSA `.a3m` files. For protein chains the directory should contain `uniref100_hits.a3m` (and optionally `mmseqs_other_hits.a3m`). For RNA chains it should contain `rnacentral.a3m`. |
| `pairing_db` | string | Pairing database name (e.g. `"uniref100"`). |

> **Note:** DNA sequences do not require MSA information.
>
> When MSA features are enabled, provide `msa.precomputed_msa_dir` for each
> participating protein or RNA sequence. Use `--use_msa false` to run without
> MSA features or `--enable_rna_msa false` to disable RNA MSA features.

#### Preparing Your Own MSA

CryoZeta reads precomputed MSAs. Generate the `.a3m` files separately and set
`precomputed_msa_dir` in the input JSON.

Recommended external tools:

- **Protein MSA:** ColabFold search script\
  <https://github.com/sokrypton/ColabFold/blob/main/colabfold_search.sh>
- **RNA MSA (original):** rMSA\
  <https://github.com/pylelab/rMSA>
- **RNA MSA (lightweight):** RoseTTAFold2NA helper script\
  <https://github.com/uw-ipd/RoseTTAFold2NA/blob/main/input_prep/make_rna_msa.sh>

Expected directory contents:

- **Protein:** `precomputed_msa_dir` should contain `mmseqs_other_hits.a3m`.
  For multimer/pairing inference, it should also contain `uniref100_hits.a3m`.
- **RNA:** `precomputed_msa_dir` should contain `rnacentral.a3m`.

### Running Inference

Edit the parameters at the top of `inference_demo.sh` (input path, GPU id, etc.),
then run:

```bash
bash /path/to/CryoZeta/inference_demo.sh
```

#### Output Files

Results are saved under the `dump_dir` (default: `output/example`), organized by
entry name:

```
output/example/
└── <name>/                              # one directory per entry in the input JSON
    ├── CryoZeta-Detection/              # Step 1: atom detection
    │   ├── <name>.pt                    #   detected atom coordinates, features, and cluster ids
    │   ├── <name>_CA.pdb                #   protein C-alpha coordinates (PDB format)
    │   ├── <name>_C1P.pdb               #   nucleic acid C1' coordinates (PDB format)
    │   └── <name>_timing.txt            #   per-stage timing breakdown
    ├── CryoZeta/                        # Step 2a: standard CryoZeta model
    │   ├── seed_<seed>/
    │   │   ├── predictions/             #   predicted structures in diffusion sample order
    │   │   │   └── <name>_sample_N.cif  #     predicted structure (mmCIF format)
    │   │   ├── predictions_superimposed/#   structures superimposed onto the EM map
    │   │   ├── predictions_teaser/      #   structures fitted via TEASER++
    │   │   ├── predictions_svd_0.8/     #   structures fitted via SVD (weight 0.8)
    │   │   └── predictions_svd_0.4/     #   structures fitted via SVD (weight 0.4)
    │   └── saved_data/
    │       ├── scores.csv               #   fitting scores for all samples and methods
    │       └── output_dict_<name>.pt    #   intermediate tensors for downstream use
    ├── CryoZeta-Interpolate/            # Step 2b: CryoZeta with interpolation (same layout as above)
    └── CryoZeta-Final/                  # Step 3: top N results selected from both models
        └── <name>_sample_{0..N}.cif     #   best structures ranked by recall_ccmask_ca
```

The primary output is the `CryoZeta-Final/` directory, which contains the
top-ranked predicted structures selected from both the standard and interpolation
models. Each structure is in **mmCIF** format and can be opened with molecular
viewers such as ChimeraX or PyMOL.

### Density-Support Mask Filtering

Predicted structures can be restricted to the density support of the
experimental map by enabling mask filtering:

```bash
# via the demo script
bash /path/to/CryoZeta/inference_demo.sh --mask-filter

# or directly, via the cryozeta-inference CLI
cryozeta-inference ... --use_mask_filter true
```

When enabled, a macromolecule mask is generated once per entry from the
experimental map:

1. **Contour seed.** Voxels with density at or above the author-recommended
   contour level (`contour_level` in the input JSON, or an explicit
   `--mask_filter_contour_level` override) seed the support. If no contour
   level is available, positive density is used instead.
2. **Gaussian blurring.** The binary support is smoothed with a 3-D Gaussian
   filter (`--mask_filter_sigma`, in voxel units, default 5.0).
3. **Re-thresholding.** Li's minimum cross-entropy threshold is recomputed on
   the blurred support and applied back to the volume.
4. **Cleanup.** Connected components smaller than
   `--mask_filter_min_component_size` voxels (default 1024) are removed.

Each predicted structure is then filtered by sampling the mask at the predicted
coordinates: polymer residues are removed when their centre atom falls outside
the mask, and ligands/ions are removed when none of their atoms falls inside.
The filtering is applied to all saved structures (raw, superimposed, and
fitted variants). Samples whose atoms all fall outside the mask are skipped.
When legacy confidence output is enabled, atom-level confidence data is also
filtered and the summaries reflect the unfiltered structures.

## License

- The **source code** in this repository is released under the [GNU General Public License v3.0](LICENSE).
- The **trained model weights** are distributed under a separate license and are **free for academic and non-commercial research use only**.

Commercial use of the model weights is not permitted without permission.\
For commercial licensing inquiries, please contact the authors.

See [WEIGHT_LICENSE.md](WEIGHT_LICENSE.md) for full terms.

## Development

<details>
<summary><b>Development Instructions</b></summary>

### Install dev dependencies

```bash
pixi install --locked -e dev
```

Use `dev-cu12` in place of `dev` when the driver reports CUDA 12.9 through 13.3.

### Linting and formatting with Ruff

```bash
# Check for lint errors
pixi run -e dev ruff check .

# Auto-fix lint errors where possible
pixi run -e dev ruff check --fix .

# Format code
pixi run -e dev ruff format .

# Check formatting without applying changes
pixi run -e dev ruff format --check .
```

### Pre-commit hooks with prek

[prek](https://github.com/kawarabiyu/prek) is a lightweight pre-commit hook manager.

```bash
# Install hooks into your local .git/hooks
pixi run -e dev prek install

# Run all hooks manually against staged files
pixi run -e dev prek run
```

</details>

See the [release guide](docs/release.md) for the maintainer workflow.

## Acknowledgements

CryoZeta is built upon **[Protenix](https://github.com/bytedance/Protenix)** and **[OpenFold](https://github.com/aqlaboratory/openfold)**. If you use CryoZeta, please also cite their work.

CryoZeta builds upon and is inspired by several excellent open-source projects:

- **[Protenix](https://github.com/bytedance/Protenix)** (ByteDance) -- An open-source biomolecular structure prediction framework. CryoZeta's structure prediction pipeline is built upon Protenix.
- **[OpenFold](https://github.com/aqlaboratory/openfold)** (Ahdritz et al.) -- An open-source protein structure prediction framework. CryoZeta reuses and adapts several OpenFold modules (e.g. layer normalization, tensor utilities). Our local copy is based on commit [`bb3f51`](https://github.com/aqlaboratory/openfold/commit/bb3f51e5a2cf2d5e3b709fe8f7d7a083c870222e).
- **[TEASER++](https://github.com/MIT-SPARK/TEASER-plusplus)** (MIT SPARK Lab) -- A fast and certifiably robust point cloud registration library, used for superimposing predicted structures onto cryo-EM maps.
- **[VESPER](https://github.com/kiharalab/VESPER_CUDA)** (Kihara Lab) -- A GPU-accelerated cryo-EM map comparison and fitting tool.

### Citations

Please cite our paper:

```bibtex
@article{zhang2026accurate,
  title        = {Accurate macromolecular complex modeling for cryo-EM},
  author       = {Zhang, Zicong and Li, Shu and Farheen, Farhanaz and Kagaya, Yuki and Liu, Boyuan and Ibtehaz, Nabil and Terashi, Genki and Nakamura, Tsukasa and Zhu, Han and Khan, Kafi and Zhang, Yuanyuan and Kihara, Daisuke},
  journal      = {bioRxiv},
  year         = {2026},
  doi          = {10.64898/2026.02.13.705846},
  url          = {https://www.biorxiv.org/content/10.64898/2026.02.13.705846v1},
  note         = {Preprint}
}
```

<details>
<summary>Protenix</summary>

Please refer to the [Protenix repository](https://github.com/bytedance/Protenix) for citation information.

</details>

<details>
<summary>OpenFold</summary>

```bibtex
@article {Ahdritz2022.11.20.517210,
	author = {Ahdritz, Gustaf and Bouatta, Nazim and Floristean, Christina and Kadyan, Sachin and Xia, Qinghui and Gerecke, William and O{\textquoteright}Donnell, Timothy J and Berenberg, Daniel and Fisk, Ian and Zanichelli, Niccolò and Zhang, Bo and Nowaczynski, Arkadiusz and Wang, Bei and Stepniewska-Dziubinska, Marta M and Zhang, Shang and Ojewole, Adegoke and Guney, Murat Efe and Biderman, Stella and Watkins, Andrew M and Ra, Stephen and Lorenzo, Pablo Ribalta and Nivon, Lucas and Weitzner, Brian and Ban, Yih-En Andrew and Sorger, Peter K and Mostaque, Emad and Zhang, Zhao and Bonneau, Richard and AlQuraishi, Mohammed},
	title = {{O}pen{F}old: {R}etraining {A}lpha{F}old2 yields new insights into its learning mechanisms and capacity for generalization},
	elocation-id = {2022.11.20.517210},
	year = {2022},
	doi = {10.1101/2022.11.20.517210},
	publisher = {Cold Spring Harbor Laboratory},
	URL = {https://www.biorxiv.org/content/10.1101/2022.11.20.517210},
	journal = {bioRxiv}
}
```

</details>

<details>
<summary>SmartFold</summary>

```bibtex
@article{smartfold2023,
  title   = {SMARTFold: Structure Modeling from Atomic-Resolution cryo-EM Maps with Deep Learning},
  author  = {Li, Peng and Guo, Liang and Liu, Haotian and Li, Bo and Ma, Feng and Ni, Xiang and Gao, Chao},
  journal = {bioRxiv},
  year    = {2023},
  doi     = {10.1101/2023.11.02.565403},
  url     = {https://www.biorxiv.org/content/10.1101/2023.11.02.565403v1},
  eprint  = {https://www.biorxiv.org/content/10.1101/2023.11.02.565403v1.full.pdf},
  publisher = {Cold Spring Harbor Laboratory}
}
```

</details>
