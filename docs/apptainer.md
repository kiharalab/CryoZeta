# Run CryoZeta 0.2.0 with Apptainer

Build from the root of the CryoZeta checkout. Use Apptainer with definition-file
build arguments and a working `--fakeroot` setup, or use your site's supported
Apptainer builder. Builds need network access to install the locked Pixi
packages and build TEASER++.

```bash
apptainer build --fakeroot CryoZeta-v0.2.0-cu13-x86_64.sif Apptainer.def
```

Use the standard x86-64 image with NVIDIA driver R595 or newer. Build the
x86-64 compatibility image for drivers R570–R594, or build the ARM64 image
on ARM64 for driver R580 or newer.

```bash
apptainer build --fakeroot --build-arg CRYOZETA_ENV=cu12 \
    CryoZeta-v0.2.0-cu12-x86_64.sif Apptainer.def
# On an ARM64 build host
apptainer build --fakeroot \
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

## Prepare input in a browser

```bash
apptainer run --nv --bind "$assets:/assets:ro" "$image" prepare-ui --port 8501
```

1. Open <http://127.0.0.1:8501> in your browser. Choose **Import** to open an existing input JSON, or fill in the form to create one. Use **Download** to save the input JSON.
2. Choose **Launch**, enter where to save the input and the results, select the GPU, and click **Start prediction**. Use paths visible inside the container for maps, MSAs, and output.
3. Open **Job Output** to follow the log or choose **Stop job** to stop the prediction. You can close the browser and return to the same address to check the job. Keep the preparation server running.

The image includes [Herdr](https://herdr.dev/) to manage jobs in the background. The browser provides the job controls. You can omit `--nv` and the assets mount when using only the JSON editor. For a remote host, forward the port with `ssh -L 8501:127.0.0.1:8501 user@host` before opening the page.

From a native checkout with Node.js 18+ and npm installed:

```bash
pixi run --locked build-prepare-ui
pixi run --locked cryozeta-prepare ui --port 8501
```

For a native checkout, install [Herdr 0.9.1 or newer](https://herdr.dev/) to launch jobs from the browser. Use
`pixi run -e cu12 --locked cryozeta-prepare ui` for the x86-64 compatibility setup.
The terminal JSON tool also provides `create`, `append`, and `validate`
subcommands.
