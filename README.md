# CryoZeta

[![Python](https://img.shields.io/badge/python-3.12-blue?logo=python)](https://python.org)
[![CUDA](https://img.shields.io/badge/CUDA-11%20%7C%2012%20%7C%2013-green?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![pixi](https://img.shields.io/badge/pixi-0.84.2-blue?logo=pixi)](https://pixi.sh)
[![Ruff](https://img.shields.io/badge/Ruff-0.15.1-yellow?logo=ruff)](https://github.com/astral-sh/ruff)
[![prek](https://img.shields.io/badge/prek-0.3.2-green?logo=git)](https://github.com/kawarabiyu/prek)

<img src="resources/cryozeta-banner.png" alt="CryoZeta Banner" width="100%"/>

<img src="resources/cryozeta-workflow.png" alt="CryoZeta Workflow" width="100%"/>

CryoZeta is a de novo macromolecular structure modeling tool that integrates cryo-EM density information with a diffusion-model-based structure prediction pipeline.

Kihara Lab website: https://kiharalab.org/
Kihara Lab EM server: https://em.kiharalab.org/algorithm/CryoZeta

## Latest Updates

- **2026-04-22: Apptainer Packaging**
  - CryoZeta is also packaged for Apptainer on Hugging Face:
    <https://huggingface.co/KiharaLab/CryoZeta/tree/main/apptainer>
  - The Apptainer package is already bundled as a container image; please read
    the Apptainer README there for download and usage instructions.

- **2026-03-20: Large Complex Inference** 
  - For modeling large complexes (>2800 residues or nucleotides), we recommend using the large-complex inference mode.
    
- **2026-03-09: Memory Optimization** 
  - Optimize CUDA memory allocation
  - Supported up to ~2,800 residues/nucleotides with ~2,000 support points.
    
### Run this checkout with the Hugging Face Apptainer image

From the repository root, mount the source at the package path already used by
the image. Both Hugging Face launch scripts inherit these settings.
Pass your downloaded image and assets paths to the launcher as usual.

```bash
export APPTAINER_BINDPATH="${APPTAINER_BINDPATH:+${APPTAINER_BINDPATH},}$PWD/src:/app/CryoZeta/src:ro"
bash /path/to/run_cryozeta.sh --sif /path/to/CryoZeta.sif --gpu 0 input.json output /path/to/assets
```

## Setup

Estimated time: < 15 minutes

### Hardware Requirements

- CUDA-capable GPU with 32 GB memory or more
- NVIDIA driver that supports CUDA 11.0 or higher (check with `nvidia-smi`)

### 1. Install pixi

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
pixi run -e cu13 setup  # Blackwell with driver CUDA >= 13.2
```

Select the environment for the GPU you will pass to the demo. For CUDA 12.8 use
`pixi run -e default setup`. For CUDA 11.8 use `pixi run -e cu11 setup`. For
ARM64 hosts, see [Set up on ARM64 hosts](#set-up-on-arm64-hosts).

The setup command:

1. Installs all dependencies (Python, CUDA, C++ libraries, etc.).
2. Builds in the selected Pixi environment.
3. Downloads CryoZeta assets (weights + examples) from Hugging Face.
4. Clones and builds [TEASER++](https://github.com/MIT-SPARK/TEASER-plusplus).

#### Set up on ARM64 hosts

On ARM64 (`aarch64`) hosts, such as the NVIDIA DGX Spark, use the `cu13-arm64`
environment. It has the same PyTorch (2.15.0+cu132), Triton (3.9.0), and CUDA
(13.2) versions as `cu13`, built for ARM64.

The host needs the following:

- glibc 2.35 or newer (Ubuntu 22.04 or newer). The only Python 3.12 aarch64
  wheel of `open3d` requires glibc 2.35.
- A GPU with compute capability 8.0 or higher.
- A driver for CUDA 13.0 or newer. CUDA minor-version compatibility lets the
  CUDA 13.2 runtime run on a CUDA 13.0 driver. DGX OS has a CUDA 13.0 driver.
- The `aarch64` build of Pixi. The installer selects it from `uname -m`.

If x86 machines share your home directory, install the ARM64 Pixi in its own
directory and skip the installer's `PATH` update:

```bash
curl -fsSL https://pixi.sh/install.sh | PIXI_HOME="$HOME/.pixi-aarch64" PIXI_NO_PATH_UPDATE=1 bash
```

Without `PIXI_NO_PATH_UPDATE`, the installer adds `~/.pixi-aarch64/bin` to the
shared `~/.bashrc`, so x86 machines also find the ARM64 binary first. Instead,
add this line to `~/.bashrc`:

```bash
if [ "$(uname -m)" = aarch64 ]; then export PATH="$HOME/.pixi-aarch64/bin:$PATH"; fi
```

To set up CryoZeta and run the demo:

```bash
pixi run -e cu13-arm64 setup
bash inference_demo.sh          # selects cu13-arm64 on aarch64
```

Pixi does not select the ARM64 environment for you. Pass `-e cu13-arm64` to
every `pixi run` and `pixi shell` command, including the commands in later
sections. Without `-e`, Pixi uses the `default` environment, which is x86 only.

The launch scripts select it for you. On ARM64, `inference_demo.sh`,
`large_inference_demo.sh`, and `env_setup.sh` change `13` and `cu13` to
`cu13-arm64`, and `dev-cu13` to `dev-cu13-arm64`. They do not accept the
x86-only environments `default`, `cu11`, `dev`, and `dev-cu11`.

The ARM64 environment differs from `cu13` in two ways:

- `pixi install` builds `biotite` 1.0.1 and `biotraj` 1.2.2 from source,
  because neither has an aarch64 wheel. The first install took 12 minutes on a
  DGX Spark.
- `cu13-arm64` has its own solve group, so some package versions differ from
  `cu13`. For example, `open3d` is 0.20.0 on ARM64 and 0.19.0 on x86.

This setup is tested on a DGX Spark (GB10, compute capability 12.1, driver 580,
Ubuntu 24.04) with the bundled example. It is not tested on GH200 or GB200.

If you need to download assets separately, run the `download-assets` task defined in `pyproject.toml`:

```bash
pixi run download-assets
```

### CUDA Environment Selection

CryoZeta ships three CUDA environments for x86 and one for ARM64. During demo inference the environment is **auto-detected** from two properties of your system:

| Property | How it is read | What it controls |
|----------|---------------|-----------------|
| **Driver-supported CUDA version** | `nvidia-smi` "CUDA Version" field | Hard upper bound -- the driver cannot run a newer CUDA toolkit than this. |
| **GPU compute capability** | `nvidia-smi --query-gpu=compute_cap` | Architectural eligibility -- very old GPUs are not supported by newer CUDA releases. |

The auto-detection logic combines both:

| Compute Capability | Driver CUDA | Selected Environment | CUDA Toolkit | PyTorch | Triton |
|---|---|---|---|---|---|
| >= 10.0 (Blackwell) | >= 13.2 | `cu13` | 13.2 | 2.15.0 | 3.9.0 |
| >= 8.0 (Ampere / Ada / Hopper) | >= 12.8 | `default` (cu12) | 12.8 | 2.11.0 | 3.6.0 |
| < 8.0 (Volta / Turing / older) | >= 11.8 | `cu11` | 11.8 | 2.7.1 | 3.3.1 |
| >= 8.0 on ARM64 (`aarch64`) | >= 13.0 | `cu13-arm64` | 13.2 | 2.15.0 | 3.9.0 |

On ARM64, a CUDA 13.0 driver is enough. See
[Set up on ARM64 hosts](#set-up-on-arm64-hosts).

The demo uses PyTorch LayerNorm and, for unmasked point–residue attention,
PyTorch scaled dot-product attention. Inference defaults to pure Triton
triangle attention and BioKernels triangle multiplication on their supported
CUDA configurations. Unsupported calls use bounded PyTorch triangle attention
and native PyTorch triangle multiplication. Pair-bias attention uses PyTorch.
cuEquivariance was removed from all environments. Remove the three
`--use_cuequivariance_*` options from existing commands.

See [inference kernels and baselines](docs/inference-kernels.md) for the
native PyTorch reference flags, hardware support, and measurements of numerical
differences and fitting ranks.
Older launchers can still pass
`--use_deepspeed_evo_attention`; inference uses the native backend.

Both inference commands skip the confidence head by default. Raw structures
follow diffusion sample order, and superimposed poses are ranked by map-fit
score. Default runs do not compute PAE, pLDDT, PDE, or confidence rankings.
Use `--infer_setting.use_confidence_head true` only to reproduce legacy runs
that used the confidence head.

The detector uses a fused Triton GeGLU kernel for large FP16/BF16 projections
during eager inference on NVIDIA GPUs with compute capability 8.0 or higher.
Eligible large BF16 activations also fuse the cast after GroupNorm with SiLU.
The activation kernel takes the element count at runtime so different map
sizes share a compiled kernel. The Triton sources live in
[`src/cryozeta/kernels`](src/cryozeta/kernels).

The detector CLI's `--compile` option compiles the whole model with PyTorch.
To compare output differences, first-call time, and warmed latency across batch
sizes and window sizes with your checkpoint, run:

```bash
pixi run python scripts/profile_detection_compile.py assets/cryozeta-detection-v0.0.1.safetensors
pixi run python scripts/profile_detection_compile.py assets/cryozeta-detection-v0.0.1.safetensors --whole-model
```

> **Tip:** Run `nvidia-smi` to see both the driver version and the maximum CUDA
> version your driver supports. The "CUDA Version" shown by `nvidia-smi` is the
> **ceiling** -- you can install any CUDA toolkit up to that version.

#### Manual Override

If you need to use a specific CUDA version (e.g. your driver supports CUDA 12
but you want to test with CUDA 11), you can override the auto-detection by
entering a pixi shell for the desired environment:

```bash
# Enter the CUDA 11 environment
pixi shell -e cu11

# Enter the CUDA 13 environment
pixi shell -e cu13

# Enter the CUDA 13 environment on ARM64
pixi shell -e cu13-arm64

# Enter the default (CUDA 12) environment
pixi shell
```

Once inside the shell, all commands (including `bash inference_demo.sh`) will use
the environment you selected. You can also target an environment directly
without entering a shell:

```bash
# Run a single command in the CUDA 11 environment
pixi run -e cu11 cryozeta-detection json-run assets/examples/example.json output/example --device cuda

# Install a specific environment
pixi install -e cu11
```

Available environments:

| Environment | CUDA | Description |
|-------------|------|-------------|
| `default` | 12 | Default environment (CUDA 12.8) |
| `cu11` | 11 | CUDA 11.8 with PyTorch 2.7.1 |
| `cu13` | 13 | CUDA 13.2 for Blackwell GPUs |
| `cu13-arm64` | 13 | CUDA 13.2 for ARM64 hosts (DGX Spark, Grace) |
| `dev` | 12 | Development (CUDA 12 + linting tools) |
| `dev-cu11` | 11 | Development (CUDA 11 + linting tools) |
| `dev-cu13` | 13 | Development (CUDA 13 + linting tools) |
| `dev-cu13-arm64` | 13 | Development (CUDA 13 ARM64 + linting tools) |

## Usage

### Quick Start

```bash
bash /path/to/CryoZeta/inference_demo.sh
```

This runs the full CryoZeta pipeline on the bundled example (`assets/examples/example.json`) and writes results to `output/example/`. The correct CUDA environment is auto-detected from your GPU and driver.

To restrict the predicted structures to the density support of the experimental map, pass `--mask-filter`:

```bash
bash /path/to/CryoZeta/inference_demo.sh --mask-filter
```

See [Density-Support Mask Filtering](#density-support-mask-filtering) below.

After setup, `inference_demo.sh`, `large_inference_demo.sh`, and the
`cryozeta-*` entry points can be run both inside the CryoZeta repository root
and from outside it.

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

Each inference stage models up to 2800 residues at once. Chains are packed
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

The previous `--use_opm_tilelang` argument has been removed. OPM selects a
PyTorch/cuBLAS implementation based on the workload and device. The
workspace-reusing cuBLAS OPM route runs automatically for unmasked BF16
inference with 1980 residues, a reduction length of 1980, and 128 hidden
channels on the RTX A6000 with PyTorch `2.15.0+cu132`, CUDA BF16 autocast, and
cuBLAS with BF16 reduced-precision reduction enabled. The final 12 rows and
other configurations use the original OPM path. For this workload,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is an optional allocator
setting. In the 9BH4 comparison with the preceding reoriented OPM path it
reduced peak reserved memory from 35.38 GiB to 26.11 GiB with identical exports.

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
> For **protein** and **RNA** inference, the current repository expects an `msa`
> block to be present for those chains. In practice, the most common setup is to
> provide `precomputed_msa_dir` with pre-generated `.a3m` files.

#### Preparing Your Own MSA

This repository currently does **not** provide a bundled MSA-generation script.
If you are preparing your own inputs, generate the MSA files separately and then
set `precomputed_msa_dir` in the input JSON.

Recommended external tools:

- **Protein MSA:** ColabFold search script  
  <https://github.com/sokrypton/ColabFold/blob/main/colabfold_search.sh>
- **RNA MSA (original):** rMSA  
  <https://github.com/pylelab/rMSA>
- **RNA MSA (lightweight):** RoseTTAFold2NA helper script  
  <https://github.com/uw-ipd/RoseTTAFold2NA/blob/main/input_prep/make_rna_msa.sh>

Expected directory contents:

- **Protein:** `precomputed_msa_dir` should contain `mmseqs_other_hits.a3m`.
  For multimer/pairing inference, it should also contain `uniref100_hits.a3m`.
- **RNA:** `precomputed_msa_dir` should contain `rnacentral.a3m`.

### Running Inference

Estimated time: ~ 30 minutes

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

Commercial use of the model weights is not permitted without permission.  
For commercial licensing inquiries, please contact the authors.

See [WEIGHT_LICENSE.md](WEIGHT_LICENSE.md) for full terms.


## Development

<details>
<summary><b>Development Instructions</b></summary>

### Install dev dependencies

```bash
pixi install -e dev
```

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
