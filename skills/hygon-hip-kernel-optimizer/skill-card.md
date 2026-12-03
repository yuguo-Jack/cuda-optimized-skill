---
schema_version: 1
owner: yuguo-jack
source:
  repo: yuguo-Jack/cuda-optimized-skill
  path: skills/hygon-hip-kernel-optimizer
license: MIT
lifecycle: published
---

# Skill Card

## Summary

在海光 HCU/DCU 上开发和优化 HIP/C++、CK Tile 算子，通过明确的数值/布局契约、正确性与多规模性能回归、XProf/XCompute 或 DTK hipprof 和目标 ISA 证据推进迭代。适用于已有 HIP 基线、CUDA 移植和 HCU kernel 调优；只有 Python/Triton reference 时先生成可验证基线。

## Owner

[yuguo-jack](https://github.com/yuguo-Jack) maintains this package.

## Source

[yuguo-Jack/cuda-optimized-skill / skills/hygon-hip-kernel-optimizer](https://github.com/yuguo-Jack/cuda-optimized-skill/tree/main/skills/hygon-hip-kernel-optimizer)

## License

MIT. See the bundled [LICENSE](LICENSE) for the original copyright and permission notice.

## Runtime and permissions

On-device validation requires access to the target HCU and its HIP toolchain. Profiling steps use XProf/XCompute or DTK hipprof as available. The workflow builds and runs kernels and writes benchmark, profile, and ISA artifacts in the experiment workspace.
