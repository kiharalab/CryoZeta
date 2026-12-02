# Run CryoZeta 0.2.0 with Apptainer

Build from the root of the CryoZeta checkout. Use Apptainer with definition-file
build arguments and a working `--fakeroot` setup, or use your site's supported
Apptainer builder. Builds need network access to install the locked Pixi
packages and build TEASER++.

```bash
apptainer build --fakeroot CryoZeta-v0.2.0-cu13-x86_64.sif Apptainer.def
```

The recipe defaults to x86-64 CUDA 13.2. Select the CUDA 12.8 environment
on x86-64 or build the ARM64 image on an ARM64 host.

```bash
apptainer build --fakeroot --build-arg CRYOZETA_ENV=cu12 \
    CryoZeta-v0.2.0-cu12-x86_64.sif Apptainer.def
apptainer build --fakeroot --build-arg CRYOZETA_ENV=cu13-arm64 \
    CryoZeta-v0.2.0-cu13-arm64.sif Apptainer.def
```

See the [runtime requirements](../README.md#hardware-requirements) and
[ARM64 notes](../README.md#set-up-on-arm64-hosts) to choose an image for the host.

## Assets

Download the weights, CCD files, and examples once to an external directory.
The image reads them from `/assets`.

```bash
hf download KiharaLab/CryoZeta --repo-type model \
    --exclude 'apptainer/*' --local-dir /path/to/assets
```

The [Hugging Face `apptainer/` directory](https://huggingface.co/KiharaLab/CryoZeta/tree/main/apptainer)
contains the earlier `CryoZeta.sif` and its launchers. Use the build above for a
0.2.0 runtime.

## Launch

Use absolute host paths for bind mounts. Bind additional directories if your
input JSON refers to maps or MSAs outside the working directory and assets.
The launcher uses writable cache directories under `$HOME/.cache/cryozeta` by
default. Set `APPTAINERENV_CRYOZETA_CACHE_DIR` to use a different writable path.

```bash
image=/path/to/CryoZeta-v0.2.0-cu13-x86_64.sif
assets=/path/to/assets

# Bundled example, followed by a run using an input in the current directory
apptainer run --nv --bind "$assets:/assets:ro" "$image" standard
apptainer run --nv --bind "$assets:/assets:ro" "$image" standard \
    --input-json "$PWD/input.json" --output-dir "$PWD/output/standard"

# Staged prediction using a named bundled example
apptainer run --nv --bind "$assets:/assets:ro" "$image" large --example 9nb5
```

Use `standard --help` or `large --help` after the image path for the options
supported by the corresponding native launch script.
