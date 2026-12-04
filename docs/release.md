# Release CryoZeta

## Prepare the release revision

1. Use `pyproject.toml` as the version source. Match the README badge and News, the Apptainer version label, and the filenames in the [Apptainer guide](apptainer.md). Regenerate `pixi.lock` with `pixi lock` if the package metadata or dependencies change. Checkpoint filenames have their own version.
2. Open a release preparation PR and merge it into `main`. GitHub requires a PR for changes to `main`. From a clean `main` checkout, fetch the remote and verify that `HEAD` matches `origin/main`. Record that commit and use it on every build host.
3. Run `pixi lock --check`. Use `default` for CUDA 13.4 or `cu12` for CUDA 12.9 on either x86-64 or ARM64. Include focused tests for any additional code that changed.

```bash
pixi install --locked -e ENV
CRYOZETA_ASSETS_DIR=/path/to/release-assets pixi run --locked -e DEV_ENV python -m pytest -q
```

Set `DEV_ENV` to `dev` for CUDA 13.4 or `dev-cu12` for CUDA 12.9. Run on a GPU host and verify that the kernel tests ran and the release checkpoints were present. Record skipped tests in the release verification results.

## Build and verify the images

The images serve the CryoZeta Web UI bundle under `src/cryozeta/runner/ui/dist/`.
When the UI changes, update that bundle from a production build before opening
the release PR. Check that the bundle contains `index.html` and its assets.

Build the release variants from a fresh checkout or a `git archive HEAD` of the verified revision using the commands in the [Apptainer guide](apptainer.md). Build each image on its target architecture. Record the TEASER++ revision used by each image alongside the CryoZeta commit and Pixi environment.

For each image, inspect the version and environment labels with `apptainer inspect --labels`. On a compatible GPU, use the release assets and run both launchers with fresh output directories. For example, from a writable directory with an absolute `image` and `assets` path set:

```bash
apptainer run --nv --bind "$assets:/assets:ro" "$image" standard \
    --output-dir "$PWD/smoke/standard" --support-point-ratio 0.75
apptainer run --nv --bind "$assets:/assets:ro" "$image" large \
    --example 9nb5 --output-dir "$PWD/smoke/large" --support-point-ratio 0.75
```

Confirm the standard run produced nonempty prediction CIFs and fitted scores, and the staged run produced a nonempty merged CIF. Check the logs for application failures.

Run `apptainer run --nv --bind "$assets:/assets:ro" "$image" webui --port 8501` and open `http://127.0.0.1:8501` using the [GUI instructions](apptainer.md#cryozeta-web-ui). Import and download an example JSON. Launch the bundled example and confirm **Jobs** shows detection, trunk block
counts, diffusion steps, fitting, export, and the live log. Once the job
finishes, restart the preparation server and verify the completed job and
its log are still accessible.

Put the verified images in a dedicated artifact directory and create and verify their checksums there:

```bash
for image in ./*.sif; do
    name=${image#./}
    sha256sum "$name" > "$name.sha256"
    sha256sum --check "$name.sha256" || exit 1
done
```

## Publish

1. Draft release notes with the source commit, supported CUDA environments, checkpoint filenames, migration instructions, and measured inference capacity. Report one successful example per GPU, with actual tokens and the measured timing interval. Identify runs with cached detection and whether MSA preparation is included.

2. Create and push an annotated tag from the verified `main` revision. Substitute the version from `pyproject.toml` for `VERSION`.

   ```bash
   tag=vVERSION
   git tag -a "$tag" -m "$tag"
   git push origin "refs/tags/$tag"
   gh release create "$tag" --verify-tag --draft --title "CryoZeta $tag" \
       --notes-file /path/to/release-notes.md
   ```

3. Upload the verified images, checksums, and the [Herdr 0.9.1 license](https://github.com/herdrdev/herdr/blob/v0.9.1/LICENSE) to the `apptainer/` directory of `KiharaLab/CryoZeta`. Save the license in the local artifact directory as `Herdr-0.9.1-LICENSE.txt`. With `hf` authenticated, run the following from an environment that provides the CLI.

   ```bash
   hf upload KiharaLab/CryoZeta /path/to/artifacts apptainer \
       --repo-type model --include "CryoZeta-$tag-*.sif" \
       --include "CryoZeta-$tag-*.sif.sha256" --include "Herdr-0.9.1-LICENSE.txt" \
       --commit-message "Add CryoZeta $tag Apptainer images"
   ```

4. Update the [Hugging Face model card](https://huggingface.co/KiharaLab/CryoZeta) with the release and guide links. Update its `apptainer/README.md` with the current image downloads, checksum instructions, and launcher commands. Keep previous images and their launch instructions available.

5. Add the Hugging Face image and checksum links to the GitHub release and publish the draft. Verify the public links and record the Hugging Face revision in the release notes. Issue a new patch release for any correction to a published image or tag.

## Automate the Hugging Face upload

A manually dispatched release job can run step 3 after the GPU smoke tests pass. Run it on the build host or a runner with the verified artifact directory mounted. This lets the several-gigabyte images go directly to Hugging Face. Keep the files at the same path until the upload succeeds. If interrupted, rerun the same `hf upload` folder command to resume.

1. Create a fine-grained token in [Hugging Face settings](https://huggingface.co/settings/tokens) with write access to `KiharaLab/CryoZeta`.
2. In GitHub, open **Settings → Environments**, create a `release` environment, and add `HF_TOKEN` as an environment secret. Set `environment: release` on the upload job and expose the secret only to the upload step as `HF_TOKEN: ${{ secrets.HF_TOKEN }}`.
3. Pass the release tag and artifact directory to the job. Check the image labels and run `sha256sum --check` on each checksum before uploading. Use the locked `hf` CLI via `pixi run --locked hf upload` on the runner.

Upload new versioned filenames and update `apptainer/README.md` to link to them. Leave `apptainer/CryoZeta.sif` available for users of the legacy launchers. Automating the builds as well requires x86-64 and ARM64 build hosts and access to compatible GPUs for verification.
