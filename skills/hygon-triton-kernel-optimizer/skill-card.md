---
schema_version: 1
owner: yuguo-jack
source:
  repo: yuguo-Jack/cuda-optimized-skill
  path: skills/hygon-triton-kernel-optimizer
license: MIT
lifecycle: published
---

# Skill Card

## Summary

分析和优化海光 HCU/DCU 上手写 Triton 或 TorchInductor 生成算子，结合热点追踪、autotune 输入捕获、目标 AMDGCN/ISA、数值与多规模回归以及端到端验证。适用于 Triton kernel 调优、编译器 lowering 排查、attention/MoE 与模型局部优化。

## Owner

[yuguo-jack](https://github.com/yuguo-Jack) maintains this package.

## Source

[yuguo-Jack/cuda-optimized-skill / skills/hygon-triton-kernel-optimizer](https://github.com/yuguo-Jack/cuda-optimized-skill/tree/main/skills/hygon-triton-kernel-optimizer)

## License

MIT. See the bundled [LICENSE](LICENSE) for the original copyright and permission notice.

## Runtime and permissions

On-device investigation uses the target HCU and the applicable Triton or PyTorch/TorchInductor environment. The scripts read compiler artifacts and write captures, timing results, and reports. Install the three Hygon skills side by side so the analysis scripts can import the HIP optimizer modules.
