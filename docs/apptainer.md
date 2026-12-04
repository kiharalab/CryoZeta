# Run CryoZeta 0.3.0 with Apptainer

Build from the root of the CryoZeta checkout. Use Apptainer with definition-file
build arguments and a working `--fakeroot` setup, or use your site's supported
Apptainer builder. Builds need network access to install the locked Pixi
packages and build TEASER++.

```bash
apptainer build --fakeroot CryoZeta-v0.3.0-cu13-x86_64.sif Apptainer.def
```

Use the `cu13` image when `nvidia-smi` reports CUDA 13.4 or newer. Use the
`cu12` image when it reports CUDA 12.9 through 13.3. Build on the host
architecture that will run the image.

```bash
apptainer build --fakeroot --build-arg CRYOZETA_ENV=cu12 \
    CryoZeta-v0.3.0-cu12-x86_64.sif Apptainer.def
# On an ARM64 build host
apptainer build --fakeroot \
    CryoZeta-v0.3.0-cu13-arm64.sif Apptainer.def
apptainer build --fakeroot --build-arg CRYOZETA_ENV=cu12 \
    CryoZeta-v0.3.0-cu12-arm64.sif Apptainer.def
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
0.3.0 runtime.

## Launch

Use absolute host paths for bind mounts. Bind additional directories if your
input JSON refers to maps or MSAs outside the working directory and assets.
The launcher uses writable cache directories under `$HOME/.cache/cryozeta` by
default. Set `APPTAINERENV_CRYOZETA_CACHE_DIR` to use a different writable path.

```bash
image=/path/to/CryoZeta-v0.3.0-cu13-x86_64.sif
assets=/path/to/assets

# Bundled example, followed by a run using an input in the current directory
apptainer run --nv --bind "$assets:/assets:ro" "$image" standard
apptainer run --nv --bind "$assets:/assets:ro" "$image" standard \
    --input-json "$PWD/input.json" --output-dir "$PWD/output/standard" \
    --support-point-ratio 0.75

# Staged prediction using a named bundled example
apptainer run --nv --bind "$assets:/assets:ro" "$image" large --example 9nb5 \
    --support-point-ratio 0.75
```

Use `standard --help` or `large --help` after the image path for the options
supported by the corresponding native launch script. Both default to a support
point ratio of `0.9`. Staged prediction applies it separately to each stage.
See [EM support points](inference-kernels.md#em-support-points) for the selection rule.

<a id="prepare-input-in-a-browser"></a>

## CryoZeta Web UI

```bash
apptainer run --nv --bind "$assets:/assets:ro" "$image" webui --port 8501

# Or bind a dedicated writable workspace (recommended with --containall or a read-only $PWD)
apptainer run --nv --bind "$assets:/assets:ro" --bind "$work:/workspace" \
    "$image" webui --workspace-dir /workspace --port 8501
```

1. Open <http://127.0.0.1:8501> in your browser. Choose **Import JSON** to select a local file or browse server JSON files, or fill in the form to create an input. Import automatically previews a map from its path when the server can read it from a configured directory. Leave an entry name blank to generate `YYYYMMDD_map-name_1` from the date, map filename, and entry number. Use **Download JSON** to save a copy locally.
2. In the builder, select a **Server File** or a local map. Mol\* previews the density while you adjust the contour level. The browser gzip-compresses an uncompressed local map before uploading when browser compression is available. A `.gz` map is uploaded as-is.
3. Select the GPU and seed, and set **Support Point Ratio** or stage options under **Run Configuration → Advanced Sampling & Stage Options** if needed, then click **Start Prediction**. The server generates a unique job ID, writes `<input_name>.json` and outputs to `<workspace>/outputs/<job_id>/`, and derives `<input_name>` from an imported JSON filename (or the first prepared entry name, falling back to `input`). Use paths visible inside the container for server maps and MSAs.
4. Open **Jobs** to see running and historical predictions. Select a job to see its current stage, progress and logs, or choose **Stop Job**. Trunk progress counts completed blocks. The UI shows an estimated time when the running stage reports one. In **Results**, compare fitted structures with the original density and toggle detected and selected support points when available.
5. Keep the preparation server running while a prediction is active. You can close the browser and return to the same address to check the job. Completed jobs stay in local history, and their logs remain available while the original output directory is accessible.

`--workspace-dir` sets the writable root for `<workspace>/outputs/<job_id>/`
and defaults to the current working directory (`$PWD`). Under Apptainer, run
from a writable host directory or bind a writable path and pass
`--workspace-dir`. Job history is stored in `~/.local/state/cryozeta/jobs.db`
by default, or under `$XDG_STATE_HOME/cryozeta` when set. Set
`CRYOZETA_UI_STATE_DIR` (or `APPTAINERENV_CRYOZETA_UI_STATE_DIR` when `$HOME`
is not writable) to use a different writable directory. Keep the output
directories to replay old logs and results. Uploaded maps are stored in the
`uploads/` subdirectory of the same state location. The server file picker also
includes the assets directory and any extra roots specified in
`CRYOZETA_UI_MAP_ROOTS` as a colon-separated list. Use paths visible to the
server or container. `CRYOZETA_MAX_MAP_UPLOAD_BYTES` sets the maximum transfer
size, which defaults to 2 GiB.

Map uploads are stored under `<workspace>/uploads`. The combined size limit
is 16 GiB by default. Set `CRYOZETA_UI_UPLOAD_QUOTA_BYTES` to change it, and
remove unused uploads from the workspace when needed. Keep maps referenced by
jobs you want to reopen. To browse uploads from older installations, add the
former state directory's `uploads` path to `CRYOZETA_UI_MAP_ROOTS`.

Use one writable Web UI per state directory. Read-only previews can open the
same job history alongside the writer.

The image includes [Herdr](https://herdr.dev/) to manage jobs in the background. The browser provides the job controls. You can omit `--nv` and the assets mount when using only the JSON editor. For a remote host, forward the port with `ssh -L 8501:127.0.0.1:8501 user@host` before opening the page.

From a native checkout, serve the bundled Web UI with Pixi.

```bash
pixi run --locked webui
pixi run --locked webui --workspace-dir /path/to/workspace --host 192.168.1.20 --port 8501
```

Replace `192.168.1.20` with the server’s LAN IP. The default is loopback.
Use a trusted LAN for this HTTP listener. Set `CRYOZETA_UI_PASSWORD` if you
want a login for user `cryozeta`. Add `--read-only` to disable uploads and
job controls.
Apptainer `webui` accepts the same options. Update commands from older
images to use `webui` in place of `prepare-ui`.

For a native checkout, install [Herdr 0.9.1 or newer](https://herdr.dev/) to launch jobs from the browser. Use
`pixi run -e cu12 --locked webui` with the CUDA 12.9 environment.
The terminal JSON tool also provides `create`, `append`, and `validate`
subcommands.
