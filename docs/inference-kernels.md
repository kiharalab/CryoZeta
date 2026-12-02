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

## Backend options

The defaults work with both standard and staged inference. If you explicitly
need PyTorch triangle attention, pass
`--infer_setting.triangle_attention_backend default`. Backend changes can
affect numerical results and fitted rankings.

Advanced users can opt in to the bundled FlashPairformer kernels with
`--infer_setting.triangle_attention_backend fpf_k2b` or
`--infer_setting.use_fpf_trimul true`. These options apply to eligible BF16
inputs. Other inputs use the fallback implementation.

## Upgrading to 0.2.0

Use a supported CUDA 12.8 or 13.2 environment. Remove `--use_cuequivariance_*`
and `--use_opm_tilelang` options from older launch commands.
