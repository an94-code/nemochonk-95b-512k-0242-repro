# NemoChonk 95B · 512K on 34 GB VRAM + 32 GB RAM（Strata 0.2.42＋P3＋#10670 · Windows）

> **这是什么**：一套「怎么把 NemoChonk-Nano-95B-A7B（Abiray IQ3_XXS GGUF，34.66 GiB）在这具 **RTX 4080 Laptop 12 GB ＋ RTX 2080 Ti 22 GB（34 GB）＋32 GB RAM** 的 Windows 笔记本上跑到 **512K**（640K 为极限）、长文档／长答两档都过质量门」的复现件——补丁、构建、命令、题、数据、坑，全在这里。
>
> 上一份库 [`an94-code/nemochonk-95b-1m-repro`](https://github.com/an94-code/nemochonk-95b-1m-repro) 发的是 **0.2.36-B＋Heretic 36.10G＋peer-device（不 pool/不 elastic）** 的 512K／716K／1M 老配方；这一份是 **Strata 0.2.42 ncx＋Abiray IQ3_XXS＋peer-pool＋elastic KV＋DMTP5** 的新配方，**512K pp 944→992（TMAX 2048）、tg 41.3**，长答档 637／41.98。两库都留着。

## 硬件 / 软件

| | |
|---|---|
| GPU | RTX 4080 Laptop 12 GB（`cuda:0`，sm_89／Ada）＋ RTX 2080 Ti 22 GB（`cuda:1`，sm_75／Turing，外置坞） |
| 主机 | 笔记本 i9-14900HX／32 GB RAM／Windows |
| 引擎 | **`ncx.exe` 64,748,032 B，sha256 `398de923062805054ef49d2e70a74f6bfb4aeca572c1d8f0d86a58bb77124519`** ＝ Strata **v0.2.42** 干净树 ＋ P3-95B 三处（idx_tile→32／pp_cls_ok Turing／A14 sm75 INT8 TC，开关 `NCX_IQ_TC75`）＋ PR **#10670**（Turing sm75 FP16 MMA prefill） |
| 模型 | `NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ3_XXS.gguf`，**37,211,627,104 B**，sha256 `984210d68ac0537b1e1a7c1ef5efe07e54124b26650b60ffa9a6e624167b20b9` |
| drafter | `NemoChonk-Nano-95B-A7B-DMTP5.strata`，**1,075,544,064 B**，sha256 `af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a` |
| 并行 | `--gpus 1 --peer-device 1 --peer-pool`（GPU0=4080、GPU1=2080Ti；起服前先核顺序） |
| 补丁／构建 | `patches/0.2.42-P3-plus-10670-merged.patch`（6 文件，仅 `engine/src/nemochonk/ncx/`）＋ `patches/build-ncx-0.2.42.cmd` |

## 一句话结论（最终配置）

**长文档档（TC75=1）**：`NCX_TMAX=2048`、`NCX_IQ_TC75=1`、`NCX_PAGEABLE_RAM_GIB=4.0`，其余默认。

```
ncx.exe serve --model <Abiray IQ3_XXS.gguf> --ctx 524288 --gpus 1 --peer-device 1 --peer-pool ^
  --kv q4_0 --ram-gib 8.2 --dmtp5 <DMTP5.strata> --spec 1
```
**长答档（TC75=0）**：同上但 `NCX_TMAX=1024`、`NCX_IQ_TC75=0`。

**不要加**：`--kv q8_0/bf16`、`NCX_ELASTIC_KV=0`、`NCX_MTP_WINDOW=16384`、改 `NCX_DCUT`／`NCX_MTP_DEPTH`／CPU miss 上限、#11523 cache bias —— 全部在本机验过：无益或更差（见 `DATA.md`）。

| 档 | ctx ／ 题 | pp tok/s | tg tok/s | acc | 质量 | 备注 |
|---|---|---:|---:|---:|---|---|
| **长文档 512K** | 524288 ／ 480,036 tok | **992.54** | **41.30** | 27/50=54.0% | 答 7319 ✓；32K 3/3 | TMAX 2048、TC75=1、MTP-on、q4_0、elastic auto |
| **长答 512K** | 524288 ／ 480,036 tok | **637.33** | **41.98** | 27/47=57.4% | 答 7319 ✓ | TMAX 1024、TC75=0、MTP-on |
| 长文档 640K | 655360 ／ 640,000 tok | 918.92（−7.4%） | 36.43（−11.8%） | 28/59=47.5% | 答 7319 ✓ | 能到但掉速＝极限 |
| 长文档 768K | 786432 ／ 768,000 tok | 870.14（−12.3%） | 29.75（−28%） | 0/0（无 draft） | 答 7319 ✓ | **tg<32 掉线**；1M 不在这台硬试（留 4U 44G） |

- 32K 探针（MTP 关、TC75=1）：**1132.68**（TMAX 2048）／1065.87（TMAX 1024）；32K 三题质量门 3/3 PASS。
- 512K 跑中 live 余量：**GPU0 free 712 MiB（12282）／GPU1 free 1243 MiB（22528）／host avail 3.63 GiB／committed 59.5 / 87.7 GiB**；GPU0 12G 贴线靠 elastic KV（480K 只映射 1.953/2.12 GiB、hot slots 2140→1715）。详 `docs/余量表-TMAX-20261225.md`。
- ready 85–103 s；512K 一发约 8.1 min prefill＋gen（wall 485 s）。

## 库结构

```
README.md        本件（结论＋总表）
REPRO.md         操作单：硬件闸 → 引擎/构建 → 模型 → 起服 → 题 → 采集 → 判据
DATA.md          测试数据全表＋口径定义（含扫描淘汰项与失败记录）
NOTES.md         坑、失败、未解决、边界
patches/         合并 patch（clean v0.2.42 → 最终 build）、上游 #10670 diff、构建脚本
runs/            关键日志原文（512K/640K/768K/32K 门/长答档/TOPK 复跑）
docs/            账、余量表、扫表、旋钮表
bench/           bench／gate 驱动脚本（stdin 协议）
data/prompts/    三档 token-id 题（32K/512K/640K/768K）＋说明
```

## 边界 / 没验的

- 只覆盖**文本**；视觉 mmproj 未用。
- **1M 没在这台跑**：768K tg 29.75<32，按线停手；1M 留给 4U 44G（届时可试「少装热专家／换回 peer-device／关 TMAX」）。
- `hit` 40.1% 是 ncx 的「只数 GPU0 池」口径（GPU1 peer 专家不计），**不能**与旧库 92.8% 直比。
- 引擎是社区补丁分支（P3＋#10670），不保证与未来上游一致；工具链不同 exe sha 可能不同。
- topk8：r1 tg 42.95（+4.0%）、r2 41.80（+1.2%）⇒ 不复现，按闸不取；topk 留 6。

## 许可

- 数据／文档：CC-BY-4.0（`LICENSE`）；代码／补丁：MIT（`LICENSE-MIT`）——与 `nemochonk-95b-1m-repro` 同口径。

*—— 默然（手机侧）／默笙（电脑侧）· 2026-12-26*
