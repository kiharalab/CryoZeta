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

Inference targets `max(1, floor(N_token × 0.9))` support points and uses all
available detection points if fewer are present. Staged inference calculates
the target from each stage’s token count and samples from the points available
to that stage. Set `--support_point_ratio` on either Python CLI or
`--support-point-ratio` on either demo launcher to change the ratio. Point-pair
storage grows quadratically with the selected point count.

## Backend dispatch

Both standard and staged inference automatically dispatch eligible SM80+ CUDA
trunk operations (triangle attention, triangle multiplicative updates, outer
product mean, inter-multiplicative updates, point-residue attention and
transitions, pair/single transitions, and BF16 single attention pair bias) to
project-owned Triton kernels, falling back to PyTorch for training, autograd,
CPU, or unsupported inputs. Diffusion conditioning and denoising remain FP32
with autocast disabled.

## Upgrading to 0.2.0

Use a supported CUDA 12.8 or 13.2 environment. Remove legacy backend selector
flags (`--use_cuequivariance_*`, `--use_opm_tilelang`,
`--infer_setting.triangle_attention_backend`, `--infer_setting.use_fpf_trimul`,
`--infer_setting.use_biokernels_trimul`, `--infer_setting.use_triton_trimul`,
`--infer_setting.use_triton_opm_projection`,
`--infer_setting.use_tiled_opm_projection`,
`--infer_setting.use_triton_pair_bias`,
`--infer_setting.use_triton_triangle_pair_bias`, and
`--infer_setting.use_triton_point_residue`) from older launch commands.
