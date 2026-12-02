# CryoZeta repository instructions

## Optimization priorities

1. Make the target workloads fit on supported GPUs by reducing peak CUDA memory across the full inference pipeline. Use peak allocated as the primary metric and report peak reserved alongside it.
2. Improve end-to-end latency once the workload fits. Accept a small latency increase when it buys a substantial reduction in full-pipeline peak memory. Compare on the same GPU with the same checkpoint, inputs, and sampling settings.

Use operator benchmarks to explain the full-pipeline result. Check which kernels actually ran and which stage set the peak. Assess structure agreement using Kabsch-aligned all-atom RMSD at the same diffusion sample index. Check fitted scores and rankings before changing defaults.

## CUDA inference kernels

- Implement inference optimizations in Triton. Fusion, tiling, streaming, packing, and optimized reductions must execute as Triton kernels. Python may validate inputs, allocate outputs and bounded workspaces, and schedule kernel launches. Keep tensor computation in those kernels, including chunk processing and layout transforms.
- Keep one straightforward PyTorch reference and one fused Triton operator interface. Express the reference operation in order using individual PyTorch operators so it preserves existing model behavior where the Triton path does not apply. Keep experimental backend selection in benchmark tooling and minimize public inference flags. Do not add an optimized PyTorch variant or a new CPU backend.
- Put project-owned kernels and their launch wrappers in [`src/cryozeta/kernels/`](src/cryozeta/kernels/). Group them by operation and use `triton_<operation>.py` for new kernels. Keep the model call sites and reference operators in the model modules. `src/cryozeta/third_party/` contains vendored sources.
- CUDA inference requires NVIDIA SM80 or newer. Make every Triton kernel portable across supported GPUs that provide its required instructions and dtypes. Dispatch from the normal inference entry point using tensor device, shape, layout, and effective dtype. Derive the minimum compute capability from the kernel's instruction requirements. Native BF16 Tensor Core operations, for example, require SM80 or newer. The portable path must run without SM90 or SM100 proprietary features. Architecture-specific acceleration is optional.
- Treat TMA, `wgmma`, and `tcgen05` as independent instruction requirements. Select a specialized kernel only when the input device, compiled target, toolchain, and tensor layout support every instruction it uses. Keep an SM80-compatible Triton route for the same operator and select it before launch when a specialized route is unavailable. Validate the portable route in both the CUDA 12.8 and CUDA 13.2 environments and compile specialized kernels for each target they claim to support.
- Support two GPU tuning tiers for fused operators: consumer-class GPUs with tighter per-block or per-SM resource limits, and data-center-class GPUs with more resources or additional instructions. Each tier may use its own Triton kernel when a different algorithm, pipeline, or layout provides a measured benefit. Share the kernel source when tile, reduction depth, pipeline stages, warps, or workspace settings are sufficient. Keep both tiers behind the same operator interface with identical model and precision semantics.
- Dispatch by required instructions and runtime device properties, including compute capability and available shared memory per block and per SM, together with input dimensions, dtype, strides, and workspace budget. Use the portable configuration when a device lacks the resources or instructions required by the other tier. Never dispatch by GPU marketing name or route an exact token, point, or sequence count to a dedicated implementation.
- Qualify each tier independently on representative hardware. Report launch resources, synchronized latency, memory, and numerical agreement. Record offline compilation and real-device validation separately.

## Precision

| Inference stage | Required kernel precision |
| --- | --- |
| Diffusion conditioning and denoising | FP32 activations, computation, and outputs. Disable mixed-precision autocast at the diffusion boundary. Convert trunk features to FP32 on load when tiling can avoid a full-size copy. |
| Trunk | BF16 and FP32. Dispatch by the effective compute dtype, including CUDA autocast. |

Preserve the reference's output dtype, rounding boundaries, masking, reduction semantics, and residual ordering. Use FP32 accumulators for BF16 dot products and long reductions, including normalization and softmax statistics. Keep BF16 stage boundaries where the reference rounds to BF16. Accumulate on chip so FP32 precision does not require full-sized FP32 intermediates. For FP32 matrix products, use IEEE precision or TF32x3. Plain TF32 is outside the accepted error budget. Keep approximate kernels opt-in until checkpoint-backed predictions establish acceptable structure and score differences.

## Verification

- Test through the call site used by inference and verify that the intended Triton kernels launched. Compare against the reference using the same inputs and weights. Include ragged tiles, actual tensor strides, and large offsets when the operator can exceed 32-bit indexing.
- Report synchronized latency and peak allocated and reserved memory with the GPU, compute capability, PyTorch/CUDA/Triton versions, shapes, and dtype. Separate operator overhead from whole-prediction peaks and report output error. Use real checkpoint and fitted-structure comparisons before changing a numerically different route to the default.
- Keep parameter names and shapes compatible with strict checkpoint loading. Preserve model behavior for training and the reference paths, and keep exports independent of kernel selection.

## Local workflow

- Use Pixi for installation, development, and tests. Use the locked CUDA 13.2 default or CUDA 12.8 (`cu12`) on x86-64 and CUDA 13.2 (`cu13-arm64`) on ARM64. See [`pyproject.toml`](pyproject.toml). CUDA 11 support has ended and the cuEquivariance backends and dependencies have been removed. Run `pixi install --locked` and `pixi run --locked python -m pytest -q <test-path>` for focused tests in the default environment.

## Commits and releases

See [the release guide](docs/release.md) for build, verification, and publishing commands.

- Use Conventional Commits (`type(scope): summary`). Keep each kernel optimization in its own commit. Group changes that must ship together, such as a manifest and its regenerated lockfile. Use the body for compatibility changes, benchmark settings, and evidence that would be hard to recover from the diff.
- Before committing, run `pixi run --locked -e dev prek run` on the staged files. Use `dev-cu12` or `dev-cu13-arm64` on the corresponding runtime. Run focused tests and checkpoint-backed GPU benchmarks separately and record the results in the change or release notes.
- Use `pyproject.toml` as the package version source. Use a patch bump for compatible fixes, a minor bump for features and intentional pre-1.0 compatibility changes, and describe breaking CLI, runtime, or output changes in the release notes. Match the README version, Apptainer image label and filename, and annotated Git tag `vMAJOR.MINOR.PATCH` to the package version. Checkpoint filenames carry their own version.
- Prepare a release from a clean `main` revision. Verify the locked install and focused tests for the supported runtime changes. Build each SIF from that revision, smoke-test the documented GPU launchers with the release checkpoints, and generate SHA-256 checksums. Include the source commit, CUDA environment, checkpoint identifiers, migration steps, and measured inference capacity in the release notes.
- Summarize capacity in the public README and user guides with one verified result per device. Give the device, largest tested example that completed, model token count, and elapsed time from detection through structure export. If the run used cached detection results, state where timing started. Keep failure traces, profiling details, and cluster scheduling in experiment records.
- Publish the annotated tag and GitHub release for the verified revision. Upload versioned SIFs and their checksums to Hugging Face and link them from the release notes. Keep existing tags and versioned artifacts immutable. Correct published code or images in a new patch release.
