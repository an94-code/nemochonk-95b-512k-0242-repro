# patches/

| 文件 | 是什么 |
|---|---|
| `0.2.42-P3-plus-10670-merged.patch` | **最终 build 的合并 patch**：干净 v0.2.42 树 → 最终树，6 文件，全在 `engine/src/nemochonk/ncx/`：`ncx_main.cu`／`ncx_iq_experts.cuh`（P3-95B：idx_tile→32／pp_cls_ok Turing／A14 sm75 INT8 TC，开关 `NCX_IQ_TC75`）＋ `ncx_dsa_prefill.cuh`／`ncx_gdp_prefill.cuh`／`ncx_kernels.cu`／`ncx_kernels.hpp`（PR #10670 rebase 到 0.2.42：Turing sm75 FP16 MMA prefill — GDP WY C=16＋Q4_0/Q8_0 MQA）。46,868 B。已验：`git apply --ignore-whitespace` 到干净 6 文件 → 逐字等于最终树。 |
| `pr10670-upstream.diff` | 上游 PR #10670 原 diff（42,553 B；对 0.2.36 base，**不能**直接 apply 0.2.42；只作参考）。 |
| `build-ncx-0.2.42.cmd` | 构建脚本（VS BuildTools vcvars64＋CUDA 13.0＋CMake/Ninja；`-DCMAKE_CUDA_ARCHITECTURES="75;89"`；`--target ncx`）。改 `SRC`/`BLD` 两行即可。 |

## 怎么用

```
# 干净 v0.2.42 源码根：
git apply --ignore-whitespace patches/0.2.42-P3-plus-10670-merged.patch
# 改 patches/build-ncx-0.2.42.cmd 的 SRC/BLD → 跑 → <BLD>\ncx.exe
```
产物：`ncx.exe` **64,748,032 B**，sha256 `398de923062805054ef49d2e70a74f6bfb4aeca572c1d8f0d86a58bb77124519`（工具链不同 sha 可能不同）。

不包含：P3a 的 q4lite 改动（死代码，ncx target 不编）；#11523（未采纳，另址 `Strata-0.2.42-src-11523`）；#11597/#11598（未采纳、sm80+）。
