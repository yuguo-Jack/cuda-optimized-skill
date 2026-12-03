---
schema_version: 1
owner: yuguo-jack
source:
  repo: yuguo-Jack/cuda-optimized-skill
  path: skills/hygon-hip-baseline-generator
license: MIT
lifecycle: published
---

# Skill Card

## Summary

从 Torch、Triton、TileLang、Python 或 CUDA 参考实现建立海光 HCU/DCU HIP 算子的独立正确性基线，梳理数值、布局和输入输出契约，生成保守脚手架并移交 HIP 优化流程。用于缺少可运行 HIP 基线、CUDA 到 HCU 移植和算子测试准备。

## Owner

[yuguo-jack](https://github.com/yuguo-Jack) maintains this package.

## Source

[yuguo-Jack/cuda-optimized-skill / skills/hygon-hip-baseline-generator](https://github.com/yuguo-Jack/cuda-optimized-skill/tree/main/skills/hygon-hip-baseline-generator)

## License

MIT. See the bundled [LICENSE](LICENSE) for the original copyright and permission notice.

## Runtime and permissions

The Python scripts read reference implementations and write generated HIP baseline files. Building and validating the baseline requires the target HCU and HIP toolchain. Install the three Hygon skills side by side as described in the repository README so the generator can find the HIP optimizer resources.
