# Inference settings

CryoZeta automatically selects optimized CUDA kernels for supported inputs
and falls back to PyTorch when needed. See the
[hardware and setup requirements](../README.md#setup) for supported GPUs and
CUDA environments.

## Structure outputs

Raw structures follow diffusion sample order. Fitted structures are ranked by
map-fit score. To include confidence outputs, set
`--infer_setting.use_confidence_head true` on `cryozeta-inference` or
`cryozeta-cycle-predict`.

## EM support points

CryoZeta 0.3.0 replaces the fixed 2,000-point cap with a target of
`max(1, floor(model_tokens × ratio))` support points. The default ratio is `0.9`.
If fewer points are available, inference uses all available points. Staged
inference uses each stage’s model token count and the points available to
that stage. Use a finite positive ratio. Point-pair storage grows quadratically
with the selected point count. Reducing the ratio changes the EM evidence
available to the model.

| Interface | Set the ratio |
| --- | --- |
| `cryozeta-inference` and `cryozeta-cycle-predict` | `--support_point_ratio 0.75` |
| `inference_demo.sh` and `large_inference_demo.sh` | `--support-point-ratio 0.75` |
| Apptainer `standard` and `large` | `--support-point-ratio 0.75` after the subcommand |
| Web UI | **Run Configuration → Advanced Sampling & Stage Options → Support Point Ratio** |
| Web UI API | Include `"support_point_ratio": 0.75` in the `config` object sent to `POST /api/launch`. Omitting the field uses the launcher default. |

The ratio is a launch setting. The input JSON continues to describe the
assemblies, density maps, and MSAs.

## Backend dispatch

Both standard and staged inference automatically dispatch eligible SM80+ CUDA
trunk operations (triangle attention, triangle multiplicative updates, outer
product mean, inter-multiplicative updates, point-residue attention and
transitions, pair/single transitions, and BF16 single attention pair bias) to
project-owned Triton kernels, falling back to PyTorch for training, autograd,
CPU, or unsupported inputs. Diffusion conditioning and denoising remain FP32
with autocast disabled.

## Upgrading to 0.3.0

Start the Web UI with `pixi run --locked webui` or `cryozeta-webui` in the
active CryoZeta environment. This replaces `cryozeta-prepare ui`. Use the
Apptainer `webui` subcommand in place of `prepare-ui`.

Use a supported CUDA 12.9 or 13.4 environment. PyTorch now comes from
conda-forge. In an existing checkout that installed PyTorch from wheels,
move the previous Pixi environments aside before installing. The conda package
uses symlinks at paths that the wheel installed as directories.

```bash
mv .pixi/envs ".pixi/envs-before-conda-$(date +%s)"
pixi install --locked
```

Use `pixi install --locked -e cu12` if `nvidia-smi` reports CUDA 12.9 through
13.3. Run the `build-teaser` task in the selected environment to refresh the
TEASER++ bindings.

Remove legacy backend selector
flags (`--use_cuequivariance_*`, `--use_opm_tilelang`,
`--infer_setting.triangle_attention_backend`, `--infer_setting.use_fpf_trimul`,
`--infer_setting.use_biokernels_trimul`, `--infer_setting.use_triton_trimul`,
`--infer_setting.use_triton_opm_projection`,
`--infer_setting.use_tiled_opm_projection`,
`--infer_setting.use_triton_pair_bias`,
`--infer_setting.use_triton_triangle_pair_bias`, and
`--infer_setting.use_triton_point_residue`) from older launch commands.
