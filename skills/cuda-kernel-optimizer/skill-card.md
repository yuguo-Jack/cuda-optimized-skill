---
schema_version: 1
owner: yuguo-jack
source:
  repo: yuguo-Jack/cuda-optimized-skill
  path: skills/cuda-kernel-optimizer
license: MIT
lifecycle: published
---

# Skill Card

## Summary

Iteratively optimize a CUDA/CUTLASS/Triton kernel only when strict on-device compilation, correctness, timing, and NCU evidence gates pass.

## Owner

[yuguo-jack](https://github.com/yuguo-Jack) maintains this package.

## Source

[yuguo-Jack/cuda-optimized-skill / skills/cuda-kernel-optimizer](https://github.com/yuguo-Jack/cuda-optimized-skill/tree/main/skills/cuda-kernel-optimizer)

## License

MIT. See the bundled [LICENSE](LICENSE) for the original copyright and permission notice.

## Runtime and permissions

Device validation uses an NVIDIA GPU, the matching CUDA or Triton toolchain, and Nsight Compute. The workflow compiles and runs candidate kernels and writes builds, measurements, and iteration reports to the working directory.
