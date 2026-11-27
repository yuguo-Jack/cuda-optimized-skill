---
name: hygon-hip-baseline-generator
description: 从 Torch、Triton、TileLang、Python 或 CUDA 参考实现建立海光 HCU/DCU HIP 算子的独立正确性基线，梳理数值、布局和输入输出契约，生成保守脚手架并移交 HIP 优化流程。用于缺少可运行 HIP 基线、CUDA 到 HCU 移植和算子测试准备。
---

# Hygon HIP 基线生成

目标是得到符合原始语义的可验证基线和独立 reference。读取兄弟 HIP Skill 的 [共同契约](../hygon-hip-kernel-optimizer/references/hcu-workflow-contract.md)，重点是环境和数值/布局契约。三个 Hygon Skills 应一同安装。

## 1. 查原工程与输入契约

先查看输入算子的接口、调用点、shape/dtype/stride、输出、alias/in-place、stream、边界及容差，优先使用用户材料、当前源码/测试/文档与目标头文件。需要参考代码案例或补充领域事实时，可按需查询 HCU-Knowledge；查询不是必经步骤，也不要求安装知识库。

新写基线或融合实现前，检查相关 HCU 工程是否已有满足契约的实现。当前证据不足时，按 [查证路径](../hygon-hip-kernel-optimizer/references/hcu-workflow-contract.md#1-证据来源与按需知识查询) 查询案例，追线上 PR/MR 描述与 review、固定源码、分派和测试；需要算法/融合灵感时也可按需查 NVIDIA `KernelWiki`。先判断语义、精度和 HCU 支持，不能为追随优化案例改变 oracle 或跳过基线正确性；进一步性能实验交给优化 Skill。交接时附实际采用的来源、适用差异与未验证假设。

多 kernel/融合基线可顺手记录关键中间张量的生产消费关系、alias/原地读写、布局及前向保存到反向的状态，便于下游按 [上限与融合取舍](../hygon-hip-kernel-optimizer/references/performance-limits-and-fusion.md) 分析交接、重算和资源成本。只整理已影响设计的信息，不要求基线阶段完成全部资源建模，也不把脚手架的中间写回当作算法必须。

CUDA 移植按 API、线程模型、共享内存/同步、数值类型、矩阵指令、库接口分别检查。HIPIFY 可辅助替换，但不是兼容证明。指令相关移植按 [HCU 指令指南](../hygon-hip-kernel-optimizer/references/hcu-isa-guide.md) 检查真实 gfx、builtin/ISA 对应、布局及同步；DCU/HCU 同义。HCU rocBLAS/hipBLASLt/MIOpen/RCCL 等接口资料与 AMD 源码分清；AICC 与 DTK 编译器分清。

基线确需新指令或旧示例不再适用时，沿指南的 [新版用法查证](../hygon-hip-kernel-optimizer/references/hcu-isa-guide.md#按需查新版指令用法) 查当前发布说明、builtin/汇编形式和依赖限制；把实际采用版本及未验证项交下游。普通基线无需为追随新指令扩大实现范围。

选择独立 oracle：优先可读、语义完整的原 reference；Triton/TileLang/CUDA 参考必须保留，必要时另写 Torch/CPU 数学实现并与原实现对照。不要同步修改 oracle 与候选来让测试通过。

只有可运行的编译对象、没有可确认的 reference 时，不从反汇编猜接口再生成伪 oracle；转交 HIP 优化 Skill 的 [编译对象差分路线](../hygon-hip-kernel-optimizer/references/assembly-guided-optimization.md#4-保留正确性依据复现真实-dispatch)，保留真实 launcher/输入与原对象，明确测试仅证明已测条件下行为一致。

ISAtest可用于查具体builtin/同步/矩阵布局的最小用法，不能直接充当业务算子oracle；同时读宿主、设备代码和golden，检查真正注册/执行的测试数、缓冲长度和编译缓存。原表支持列、编译器feature与实际设备验证分别记录。

## 2. 使用脚手架的边界

```bash
python <skill>/scripts/inspect_ref.py --ref original.py --dims '{"M":128,"N":256,"K":64}' --out ref_analysis.json
python <skill>/scripts/generate_baseline.py --analysis ref_analysis.json --out-dir new_case
```

`inspect_ref` 静态读取 Python AST，不执行源文件。自动识别是提示，需要阅读正文确认。生成目录必须为空，以免覆盖已有基线。

产物：`ref_original.py`、`ref.py` adapter、`ref_analysis.json`、`kernel.hip`、`baseline_manifest.json`。manifest 的 `generated_unvalidated` 只代表生成成功，不是编译/正确性成功。

这是正确性脚手架，不是经过性能论证的架构。manifest 的 `optimization_handoff` 标明生成来源、角色及初始架构未评估状态；后续正确性通过也不等于线程映射、串行循环、分块或数据流适合高性能实现。优化阶段可以替换这些设计，保留原数学 oracle 和冻结对照。

旧 manifest 缺少该字段时，在任务交接中补充来源和实际状态即可，不为补元数据重新生成或覆盖已验证基线。

自动生成仅覆盖独立连续 FP32 的简单 elementwise 和 row-major GEMM。复杂 op、控制流、索引、cast、in-place、量化、半精度/双精度、多输出等必须人工实现/适配。已发现不支持时 manifest 为 `needs_manual_implementation`，kernel 带 `#error` 阻止占位 copy 被误当成正确基线。读懂并解决全部假设后才能去掉该 guard；禁止仅为编译而删除。

检查 adapter 是否按原函数参数名调用、二维 view 是否匹配、输出是否全部写入；AST 没有推断出的 dtype/layout 不视作 FP32 兼容证明。需要复杂分配时使用项目专用 harness，不强塞进通用 flat ABI。

## 3. 编译、正确性和交接

在实际 HCU 节点/项目容器中激活正确工具链。本地 Agent 可以编辑和读结果；没有 HCU 时完成静态准备并标明未运行。

```bash
python <hip-skill>/scripts/preflight.py --baseline new_case/kernel.hip --ref new_case/ref.py --dims '{"M":128,"N":256,"K":64}'
python <hip-skill>/scripts/benchmark.py new_case/kernel.hip --ref new_case/ref.py --M=128 --N=256 --K=64 --ptr-size 32768 --json-out new_case/baseline_bench.json
```

flat ABI 每指针容量至少 max(MK,KN,MN)，上述例子为 32768。benchmark 保留原精度比较，整数精确比较；支持范围、容差、NaN/Inf/空张量策略必须来自 contract，不凭脚手架默认值决定。

补多 seed、尾块、代表规模以及必要项目单测；编译通过、静态检查与硬件正确性分开。记录环境、reference SHA、实际输入、命令、日志与失败。基线正确后交给 `hygon-hip-kernel-optimizer`，默认 3 轮/4 分支，可按任务调整，无需为默认参数停下来询问。

进入性能优化且遇到 kernel 瓶颈时，按 HIP Skill 的 [性能分析指南](../hygon-hip-kernel-optimizer/references/dcu_metrics_guide.md) 使用工具采集分析；生成基线本身不要求完整 profiling。

已有上限估算、融合边界或编译后流水疑点时，一并交接其条件、证据和待解问题；下游按 [分析深度选择](../hygon-hip-kernel-optimizer/references/hcu-workflow-contract.md#按难度与进度选择分析深度) 决定先查哪一项，不要求基线生成阶段补齐三类分析。保留原 oracle，避免优化入口重复调查或把未验证的融合结构当成性能定论。

交接包含 contract、原参考与adapter、manifest未解决项、基线源码、编译/正确性/测速状态、工作负载矩阵、实际使用的资料引用和远端运行方式，保存在当前任务工程。标明生成来源、为易验证而采用的结构假设，以及已有实测/失败记录；没有架构性能证据就保持未评估，不把脚手架写成推荐路线。下游按 [架构探索与经验复用](../hygon-hip-kernel-optimizer/references/architecture-search-and-experience.md) 判断结构再投入调优。参阅 [转换与适配要点](references/ref_to_baseline_patterns.md)。
