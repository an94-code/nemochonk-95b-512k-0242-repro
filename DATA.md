# 测试数据（全部 2026-12-25～26，同一引擎＋同一模型＋同一台机器）

> 引擎：Strata **v0.2.42** 干净树 ＋ P3-95B 三处（idx_tile→32／pp_cls_ok Turing／A14 sm75 INT8 TC，开关 `NCX_IQ_TC75`）＋ PR **#10670**（Turing sm75 FP16 MMA prefill）→ `ncx.exe` 64,748,032 B，sha256 `398de923062805054ef49d2e70a74f6bfb4aeca572c1d8f0d86a58bb77124519`
> 模型：`NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ3_XXS.gguf`，37,211,627,104 B，sha256 `984210d68ac0537b1e1a7c1ef5efe07e54124b26650b60ffa9a6e624167b20b9`；drafter `NemoChonk-Nano-95B-A7B-DMTP5.strata`，1,075,544,064 B，sha256 `af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a`
> 硬件：RTX 4080 Laptop 12G（cuda:0）＋RTX 2080 Ti 22G（cuda:1）＋32G RAM＋Windows；`--gpus 1 --peer-device 1 --peer-pool --kv q4_0 --ram-gib 8.2 --dmtp5 <DMTP5> --spec 1`；`NCX_PAGEABLE_RAM_GIB=4.0`；temp0（GEN 贪心）；ctx 524288、题 480,036 tok、GEN 128（实际 stop 62）。

## 口径定义

- `pp`＝prompt_tokens／pp_ms（tok/s）；`tg`＝gen／tg_ms。
- `acc`＝`mtp_acc`／`mtp_drafted`（DONE 第 6、7 字段）。
- `hit`＝`hits/looks`：**ncx 只数 GPU0 池**（GPU1 peer 专家不计）。**与旧库 1M-repro 的 `vram_hit_pct`（含 peer）不是同一口径**。
- `READY`＝引擎 load 秒；`wall`＝prefill＋gen 的请求墙钟。
- 余量（live）：跑中 `nvidia-smi` 两卡 used/free；主机 `AvailableBytes`／`CommittedBytes`／`CommitLimit`；引擎 log 的 `PLAN`／`PEER-POOL`／`READY`／`elastic pool shrink`／`pos … mapped`。
- **长文档档**：`NCX_IQ_TC75=1`、`NCX_TMAX=2048`；**长答档**：`NCX_IQ_TC75=0`、`NCX_TMAX=1024`；其余默认（Ada 表 depth5／dcut0.22／W8192／topk6／hot64）。

## 一、最终配置两档（512K MTP-on）

| 档 | tl;dr | pp | tg | acc | hit | 答 | wall | READY |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **长文档 512K**（TC75=1、TMAX 2048） | pp 992.54／tg 41.30 | **992.54** | **41.30** | 27/50=54.0% | 40.1%（123509/308153） | 7319 ✓ | 485.2 s | 85.1 s |
| **长答 512K**（TC75=0、TMAX 1024） | pp 637.33／tg 41.98 | **637.33** | **41.98** | 27/47=57.4% | 47.9%（236303/493227） | 7319 ✓ | 754.8 s | 102 s |

无 MTP（TMAX 1024、TC75=1）：pp 951.11／tg 34.09／7319 ✓。

## 二、引擎参数扫描（512K MTP-on、TC75=1；单变量；默认＝TMAX 1024 基线 944.14–944.48／39.36–39.84／acc 47.3–48.1%）

### TMAX（`NCX_TMAX`；prefill chunk）

| 臂 | 相对基线 | pp | tg | acc | hit | 质量门/答 | 判 |
|---|---|---:|---:|---:|---:|---|---|
| TMAX 1024（基准） | — | 944.14–944.48 | 39.36–39.84 | 47.3–48.1% | 48.0% | 32K 3/3、7319 ✓ | 基准 |
| **TMAX 2048** | 对 1024 | **992.54（+5.1%）** | **41.30（+3.7~4.9%）** | 27/50=54.0% | 40.1% | 32K 3/3、7319 ✓ | **取（长文档）**；32K 1132.68（+6.3%） |
| TMAX 4096（32K 筛） | 对 2048 | 1165.96（+2.94%） | — | — | — | — | <3% 闸；scratch 2.31/hot 1955/GPU1 8814 更紧 → 不上 512K |
| TMAX 2048（TC75=0） | 对 1024 | 670.03（+5.1% vs 637.33） | 39.69（−5.5% vs 41.98） | 27/57=47.4%（vs 57.4%） | 40.1% | 7319 ✓ | 长答档伤 tg → 长答留 1024 |

### KV（`--kv` / `NCX_ELASTIC_KV`）

| 臂 | pp | tg | acc | hit | 质量门/答 | 判 |
|---|---:|---:|---:|---:|---|---|
| q4_0＋elastic auto（基准） | 944.14–944.48 | 39.36–39.84 | 47.3–48.1% | 48.0% | 3/3、7319 ✓ | 留 |
| `--kv q8_0` | 928.98（−1.6%） | 38.02 | 21/50=42.0% | 37.0% | 3/3、7319 ✓ | 不取；KV max 3.12 GiB、hot 2339→1478 |
| `--kv bf16`（32K 筛：1064.90 vs 1065.87） | — | — | — | — | — | −0.1% → 不上 512K |
| `NCX_ELASTIC_KV=0` | 929.63（−1.5%） | 39.35 | 26/53=49.1% | 33.9% | 3/3、7319 ✓ | 不取；起服占满 KV（state 2.16 GiB）、hot 1363、pageable 2.37 |
| int8／`--kv-resident` | — | — | — | — | — | ncx 无此旗标（qwen4 engine） |

### MTP / decode

| 臂 | pp | tg | acc | 质量门/答 | 判 |
|---|---:|---:|---:|---|---|
| depth4（基线 TMAX 1024） | 944.38 | 39.60 | 26/55=47.3% | 7319 ✓（32K MTP-on 3/3） | 平 |
| depth6（基线 TMAX 2048） | 991.28 | 41.27 | 27/50=54.0% | 7319 ✓ | 平（depth 7 不试） |
| dcut 0.18（基线 TMAX 1024） | 943.78 | 39.42 | 26/55=47.3% | 7319 ✓ | 平 |
| dcut 0.15（基线 TMAX 1024） | 945.84 | 39.62 | 26/54=48.1% | 7319 ✓ | 平 |
| `NCX_MTP_WINDOW=16384`（基线 TMAX 2048） | 993.34 | 39.24（−5.0%） | 24/47=51.1% | 7319 ✓ | 不取；W 留 8192 |
| `NCX_MTP_TOPK=8`（基线 TMAX 2048） r1 | 992.62 | **42.95（+4.0%）** | 28/49=57.1% | 7319 ✓ | <5% 闸，留判 |
| `NCX_MTP_TOPK=8` r2 | 992.35 | **41.80（+1.2%）** | 27/48=56.3% | 7319 ✓ | 回 41–42 ⇒ 不复现，按闸不取；topk 留 6 |
| `NCX_CPU_MAX_PINNED=8`（基线 TMAX 2048） | 993.27 | 41.36 | 27/50=54.0% | 7319 ✓ | 平 |
| `NCX_CPU_MAX_PAGEABLE=8`（基线 TMAX 2048） | 992.16 | 41.51 | 27/50=54.0% | 7319 ✓ | 平 |
| `NCX_ASYNC_PROMO`／`NCX_ADMIT_MARGIN` | — | — | — | — | 风险高未跑 |

### 编译项（#11523 / #11597 / #11598）

| 项 | 做法/数据 | 判 |
|---|---|---|
| **#11523** `NCX_CACHE_BIAS`（opt-in VRAM-resident router bias；4 文件 +130/−2；rebase 到 10670 树 clean apply；exe 64,766,464 B sha `f5e28627…db30`） | 512K TMAX 1024 基线：bias 0.02 → pp 944.16／tg 39.75／acc 25/49=51.0%／hit 48.0%；0.04 → 944.04／39.94／49.1%／48.0%；0.06 → 943.94／38.59／47.5%／47.9%；三发 7319 ✓；0.04 的 32K 三题逐字同基线（42/Paris/cat，reasoning 同） | 不复现 +20~26%、tg 噪声内/更差、hit 不动 ⇒ **不取** |
| **#11597**（INT8 grouped prefill 64 对；PR sm86 +17%） | NCX_PROF 32K：x_w1 0.712 ms/tok＝**75.7%**（iq/A14 路）；Turing 表 `grouped_i8=0`、走 `grouped_f16`＋`expert_i8=2` dp4a；kernel `mma m16n8k32 s8` 在 `__CUDA_ARCH__>=800` | 不在路＋sm80+ ⇒ **不编** |
| **#11598**（GDP right-looking＋宽 scan；PR sm86 +6%） | 新 prep/scan 全 `__CUDA_ARCH__>=800`；profile：g_fast_pp 0.1%＋g_scan 3.5% ≈3.6% 上限 | <5% 闸＋要移植 FP16 ⇒ **不编** |

**NCX_PROF 32K（MTP 关、TC75=1、TMAX 1024、q4_0；`ncx bench --prompts … --ids 30720 --gen 128`）**：total 0.941 ms/tok；x_w1 0.712（75.7%）、g_in 0.069（7.3%）、ffn_moe_rest 0.036（3.8%）、g_scan 0.033（3.5%）、x_w2 0.019（2.1%）、dsa_idx 0.016（1.8%）、dsa_mqa 0.013（1.4%）、ffn_dense 0.012（1.3%）、mixer_gdp 0.011（1.2%）、g_conv 0.005、mixer_dsa 0.005、moe_router 0.004、g_pre 0.003、g_fast_pp 0.001（0.1%）。

## 三、上下文阶梯（TMAX 2048、TC75=1、MTP-on、q4_0、elastic auto）

| 级 | ctx | prompt tok | pp | tg | acc | 答 | wall | hot slots（缩后） | KV mapped | live free GPU0/GPU1 | host avail |
|---|---|---:|---:|---:|---:|---|---:|---|---|---|---|
| **512K** | 524288 | 480,036 | **992.54** | **41.30** | 27/50=54.0% | 7319 ✓ | 485.2 s | 2140→1715 | 1.953/2.12 GiB | 712／1243 MiB | 3.63 GiB |
| 640K | 655360 | 640,000 | 918.92（−7.4%） | 36.43（−11.8%） | 28/59=47.5% | 7319 ✓ | 698.3 s | 2132→1407 | 2.609/2.66 | 712／1243 MiB | 3.7 GiB |
| 768K | 786432 | 768,000 | 870.14（−12.3%） | **29.75（−28%）** | 0/0（无 draft；lookup 2/5） | 7319 ✓ | 884.6 s | 2125→1162 | 3.125/3.19 | 712／1243 MiB | 3.79 GiB |

- 640K 首发（错题，见 NOTES §12）：pp 910.79／tg 34.88／acc 29/50=58.0%，finish=length；修题 r2 见上。
- 512K 跑中 live（~321K）：GPU0 used 11284／free 712 of 12282；GPU1 used 20988／free 1243 of 22528；host avail 3.63 GiB；committed 59.53／87.74 GiB（pagefile 3.2 GB used）。
- 余量表（TMAX 1024/2048/4096 对比）：`docs/余量表-TMAX-20261225.md`。
- **结论**：512K 甜点、640K 极限（能到但掉速）、768K tg 掉出线（<32）⇒ **1M 不在这台硬试**（留 4U 44G）。

## 四、32K 探针 / 质量门

| 项 | 结果 |
|---|---|
| 32K 探针 TMAX 1024（MTP off、TC75=1、30720 tok、GEN128） | pp 1065.87／tg 40.15／hit 63.2% |
| 32K 探针 TMAX 2048 | pp 1132.68（+6.3%）／tg 40.27／hit 53.2%；chunk=2048 |
| 32K 探针 TMAX 4096 | pp 1165.96（对 2048 +2.94%）／tg 39.38／hit 48.5%；chunk=4096 |
| 32K 三题门（TMAX 1024） | 3/3 PASS（42／Paris／cat） |
| 32K 三题门（TMAX 2048） | 3/3 PASS（42／Paris／cat；Q3 reasoning 措辞略异——chunk 变→累加顺序变，答对） |
| 32K 门 q8_0／elastic off／depth4(MTP-on)／bias0.04 | 各 3/3 PASS（bias0.04 与基线逐字同） |

## 五、对照数字（同引擎 #10670、TMAX 1024）

| 项 | pp | tg | acc | 备注 |
|---|---:|---:|---:|---|
| TC75=1 512K 无 MTP（#10670） | 870.38 | 33.38 | — | 对 P3 无 MTP 同号；P3 无 #10670 无 MTP 870.38 |
| TC75=1 512K MTP-on | 944.14–944.48 | 39.36–39.84 | 47.3–48.1% | 基线（默认 TMAX 1024） |
| TC75=0 512K MTP-on | 618.74（P3 无 #10670）／637.33（#10670） | 40.19／41.98 | 24/47=51.1%／27/47=57.4% | 长答档 |
| #10670 对 32K：971.60 → 1065.87（+9.7%） | — | — | — | P3 树 vs P3＋#10670 |
