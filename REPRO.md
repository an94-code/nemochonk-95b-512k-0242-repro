# 操作单：把 NemoChonk 95B 跑到 512K（0.2.42＋P3＋#10670，Abiray IQ3_XXS，34 GB VRAM＋32 GB RAM，Windows）

> 照这个顺序做。每步都有「做到什么算过」。时间：起服 ≈85–105 s；512K 一发 wall ≈485 s；640K ≈698 s；768K ≈885 s。

## 0. 硬件与顺序闸（先做，别跳）

1. `nvidia-smi`：**GPU0 = RTX 4080 Laptop（12G，sm_89）、GPU1 = RTX 2080 Ti（22G，sm_75）**。对不上就停——命令里 `--gpus 1 --peer-device 1` 指的是「第一张做主机、第二张做 peer」；**arch 表按 GPU0 选**（所以 MTP 有效默认＝Ada 表的 depth5／dcut0.22，不是结构体默认 3／0.35）。
2. 停语音（9000/9880）和别的吃显存的东西；确认 8080 空（`curl :8080/health` 应连不上）。本库 `ncx serve` 用 stdin 驱动，不走 HTTP；停语音是为了腾显存/RAM。
3. 32 GB RAM 主机：起服前看可用内存（引擎会吃 pinned 8.20 GiB＋pageable 2.4–2.8 GiB）。

## 1. 引擎

- 源码：`https://github.com/Niko1221/Strata` **tag `v0.2.42`**（干净树）。
- 打 `patches/0.2.42-P3-plus-10670-merged.patch`（在源码根：`git apply --ignore-whitespace patches/0.2.42-P3-plus-10670-merged.patch`）。
  - 6 文件，全部 `engine/src/nemochonk/ncx/`：`ncx_main.cu`、`ncx_iq_experts.cuh`（P3-95B）；`ncx_dsa_prefill.cuh`、`ncx_gdp_prefill.cuh`、`ncx_kernels.cu`、`ncx_kernels.hpp`（#10670 的 0.2.42 rebase）。
  - 不含 P3a 的 q4lite 改动（已证死代码，ncx target 不编）。上游原 diff 另存 `patches/pr10670-upstream.diff`（对 0.2.36，不可直接 apply 0.2.42）。
- 构建：`patches/build-ncx-0.2.42.cmd`（VS BuildTools `vcvars64`＋CUDA 13.0＋CMake/Ninja，`-DCMAKE_CUDA_ARCHITECTURES="75;89"`，`--target ncx`）。改脚本里的 `SRC`/`BLD` 两行即可。
- 产物 **`ncx.exe` 64,748,032 B，sha256 `398de923062805054ef49d2e70a74f6bfb4aeca572c1d8f0d86a58bb77124519`**（工具链不同 sha 可能不同；行为应一致）。`--version` 报 strata 0.1.94。
- 起服启动行应含：`engine=ncx-serve-0 arch=nemochonk ... chunk=1024`（默认）或 **`chunk=2048`**（`NCX_TMAX=2048`）。

## 2. 模型

- `NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ3_XXS.gguf`：**37,211,627,104 B**，sha256 `984210d6…b20b9`（全值见 `DATA.md`）。
- 侧件 `NemoChonk-Nano-95B-A7B-DMTP5.strata`：**1,075,544,064 B**，sha256 `af6e0322…a86a`（`--dmtp5` 要这份 .strata；**不是** llama.cpp 的 `mtp-MXFP4.gguf`——stock 0.2.42 的 GGUF reader 不认 dtype 39）。
- 下完先 `certutil -hashfile <f> SHA256` 对前 8 后 8（或整值）。
- 不打包模型。mmproj 本批未用（纯文本）。

## 3. 起服（两档；只改两个 env）

env：
- 长文档档：`NCX_IQ_TC75=1`、`NCX_TMAX=2048`
- 长答档：`NCX_IQ_TC75=0`、`NCX_TMAX=1024`
- 都设：`NCX_PAGEABLE_RAM_GIB=4.0`
- 其余不开（默认：`NCX_MTP_DEPTH`＝Ada 表 5、`NCX_DCUT`＝0.22、`NCX_MTP_WINDOW`＝8192、`NCX_MTP_TOPK`＝6、`NCX_ELASTIC_KV` auto on）

```
ncx.exe serve --model <Abiray.gguf> --ctx 524288 --gpus 1 --peer-device 1 --peer-pool ^
  --kv q4_0 --ram-gib 8.2 --dmtp5 <DMTP5.strata> --spec 1
```
- 无 MTP：`--spec 0`（或去掉 `--dmtp5`）。
- stdin 协议：`GEN <maxnew> <逗号分隔 ids>` → 听 `T <id>`（逐 token）、`PP <已处理> <总数> <ms> <tok/s>`、`DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <hits> <lookups> ...`；`QUIT` 退出。驱动脚本 `bench/ncx_kv_bench.py`（改 `EXE/MODEL/MTP` 路径与环境；读 `DONE` 时 `hits=parts[9], looks=parts[10]`——别再错位）。
- `bench/ncx_kv_bench.py` 依赖 `gguf` python 包（本机在 `D:\DSH\strata-0.2.40-C\control\third_party\strata-gguf-py`；可 `pip install gguf` 或改 `sys.path`）。

**体检（引擎 stderr 应有）**：
- `[ncx] ARCH NVIDIA GeForce RTX 4080 Laptop GPU: sm_89 ... -> class Ada ...`（tmax 1024 被 12G VRAM 规则限制，所以 `NCX_TMAX=2048` 是显式覆盖）
- `[ncx] PLAN: context 0.78 + trunk 2.56 + state 0.04 (kv_max 2.12 elastic) + scratch 1.31 + experts 6.16 (pool 2447) = 11.21 GiB of budget 11.58 GiB`（TMAX 2048）
- `[ncx] experts: PEER-POOL (host-staged), GPU1 19.50 GiB (9215 experts) + GPU0 POOL 4.90 GiB (2140 hot + 128 scratch, elastic VMM) + pinned RAM 8.20 GiB + pageable RAM 2.80 GiB`
- `[ncx] DMTP-5 loaded: 64/512 experts (204.0 MiB, top_k=6, rmode=0), 2b proxy 32768+512 (30.5 MiB), INT8 KV ring W=8192 (4.1 MiB), zero-history gdp_commit (32 GDP layers, 9.0 MiB), total delta 368.0 MiB`
- `[kv] pos 480036: mapped 1.953 GiB of 2.12 GiB reserved; device used 11.87 GiB`；`[kv] elastic pool shrink: hot slots 2140 -> 1715 (freed 0.916 GiB VRAM for KV growth)`

## 4. 题 & 采集

- **512K 题** `data/prompts/_a14_512k_ids.txt`（480,036 ids）：`<s>[MODEL_SETTINGS]{"reasoning_effort":"high"}[/MODEL_SETTINGS][INST]` ＋重复的「The quick brown fox…／The secret code is 7319.」长文，**末尾**是 `\nWhat is the secret code? Reply with just the number.[/INST]`。生成 `GEN 128 <ids>`、temp 0 即贪心。
- **32K 探针** `_a14_32k_ids.txt`（30720 ids；ctx 32768、MTP off、GEN 128）。
- **640K / 768K** `_a14_640k_ids.txt`（640,000）／`_a14_768k_ids.txt`（768,000）：＝原题 **480,022 头** ＋ 从重复段取 `159,964`／`287,964` 个 id **插在问句前** ＋ 原 **14-token 问句尾**。⚠️ 别把填充加在问句后（问句被顶到中间，模型只会续写；见 `NOTES.md`）。
- **质量门**：32K 三题（`17+25`→42、France capital→Paris、cat on mat→cat；`bench/ncx_kv_gate.py`，temp0、MTP off、GEN 96）；512K 看 `.log.text` 末尾 `[/THINK]7319`。
- 记：pp、tg、`mtp_acc/mtp_drafted`（acc）、`hits/looks`（**只是 GPU0 池**口径）、wall、finish；余量（跑中 `nvidia-smi` 两卡 free／host avail＋commit／hot slots／KV mapped）。

判据（我们用的）：32K 3/3 PASS；512K 答 7319 ✓；单变量＋5% 闸（不益回滚）；长文档赢家再验长答档。

## 5. 一次发（bench）

PowerShell：
```
$env:P2_EXE='<ncx.exe>'; $env:P2_MTP='1'; $env:P2_KV='q4_0'
$env:NCX_IQ_TC75='1'; $env:NCX_TMAX='2048'; $env:NCX_PAGEABLE_RAM_GIB='4.0'
python bench\ncx_kv_bench.py 524288 data\prompts\_a14_512k_ids.txt runs\out.log 128
```
32K 门：`$env:P2_GATE_TAG='...'; $env:P2_MTP='0'; python bench\ncx_kv_gate.py`（ctx 32768 固定）。

## 6. 复现断言（防口径漂）

- 512K MTP-on、TMAX 2048、TC75=1：**pp 992.54／tg 41.30／acc 27/50=54.0%／hit 40.1%／wall 485.2 s**（tg 基线带 41.27–41.36）。
- 512K MTP-on、TMAX 1024、TC75=0：**pp 637.33／tg 41.98／acc 27/47=57.4%**。
- 640K（TMAX 2048、TC75=1）：**pp 918.92／tg 36.43／acc 28/59=47.5%**，答 7319 ✓。
- 768K（TMAX 2048、TC75=1）：**pp 870.14／tg 29.75／acc 0/0**，答 7319 ✓。
- 32K MTP off、TC75=1：**pp 1132.68（TMAX 2048）**／1065.87（TMAX 1024）；3/3 PASS。

## 7. 收尾

停引擎（8080 空、无 ncx 进程）；起回语音 9000/9880；不动生产／默认档。
