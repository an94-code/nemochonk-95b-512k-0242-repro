# 坑、失败记录、未解决、边界

## 一、参数选择里的坑

1. **TMAX 2048 只给长文档档；长答档（TC75=0）仍用 1024**
   - 长文档档 512K：`NCX_TMAX=2048` 相对 1024 pp **+5.1%**（992.54 vs 944.14–944.48）、tg **+3.7~4.9%**（41.30 vs 39.36–39.84）、acc 54.0%、32K +6.3%，质量门全过。
   - 长答档 512K：2048 虽 pp +5.1%（670.03 vs 637.33），但 **tg −5.5%（39.69 vs 41.98）、acc 47.4% vs 57.4%** ⇒ 长答档保留 1024。
2. **TMAX 4096 不值**：32K 只比 2048 多 +2.94%（1165.96 vs 1132.68，未过 3% 闸），且 32K 就把 PLAN scratch 从 1.31→2.31 GiB、GPU0 hot 2140→1955、GPU1 专家 9215→8814；余量更紧 ⇒ 不上 512K。
3. **「有效默认」不是结构体默认**：arch 表按 **GPU0（4080，sm_89，Ada）** 选 ⇒ 有效默认 `mtp_max_depth=5`、`dcut=0.22`、`tmax=1024`（≤12 GiB VRAM 规则）、`spec_max_t=8`、`MTP_WINDOW=8192`、`topk=6`、`hot_experts=64`。结构体默认 3／0.35 不会生效。
4. **MTP depth 4/6 全平**：dcut 0.22 让 draft 链早停，depth 上限不 binding；不用试 7。
5. **dcut 0.18/0.15 全平**：0.22 默认已够。
6. **MTP_WINDOW 16384 无益**：tg 39.24 vs 41.30（−5.0%）、acc −2.9 点 ⇒ 留 8192。
7. **MTP_TOPK=8**：tg 42.95 vs 41.30（**+4.0%**，<5% 闸）、acc 57.1%、pp 不损；是否 adopt 看复跑（`DATA.md` §二）。
8. **CPU miss policy 全平**：`CPU_MAX_PINNED=8`、`CPU_MAX_PAGEABLE=8` 均逐字同（993.27/41.36/54.0 与 992.16/41.51/54.0）；`ASYNC_PROMO`／`ADMIT_MARGIN` 风险高没碰。
9. **KV 轴**：`--kv q8_0` 与 `NCX_ELASTIC_KV=0` 都不赢（pp −1.5% 左右、hit 掉 11–14 点）；`--kv bf16` 32K 就 −0.1%。**ncx 没有 int8 KV、没有 `--kv-resident`**（那是 qwen4 control/engine 的旗标）。
10. **#11523 cache bias 不复现**：0.02／0.04／0.06 的 tg 39.75／39.94／38.59 对基线 39.36–39.84，hit 48.0% 不动；32K 短题 3/3 逐字同（reasoning 也同）。不 adopt。
11. **#11597 / #11598 是 sm80+ 码**：`m16n8k32 s8` 与 #11598 新 prep/scan 全在 `__CUDA_ARCH__ >= 800`，默认只在 sm86 开。NCX_PROF 32K：**x_w1 0.712 ms/tok（75.7%，iq/A14）**、g_in 7.3%、g_scan 3.5%、dsa_idx 1.8%、dsa_mqa 1.4%、ffn_moe_rest 3.8%、**g_fast_pp 0.1%** ⇒ #11597 不在路；#11598 上限 ≈3.6%（<5% 闸）且要移植 FP16 ⇒ 都不编。

## 二、题 & 口径的坑

12. **640K/768K 题：问句必须留在末尾**。用「480K 题循环补到 640K」会把问句顶到中间、末尾成了狐狸句 ⇒ 模型续写（`finish=length`、答非 7319）。正确做法：**原 480,022 头 ＋ 填充插在问句前 ＋ 原 14-token 问句尾**（`\nWhat is the secret code? Reply with just the number.[/INST]`）。
13. **hit 口径**：ncx 的 `hits/looks` **只数 GPU0 池**，GPU1 peer 专家不计 ⇒ 40% 左右；旧库的 `vram_hit_pct`（92.8%）含 peer，不能直比。TMAX 2048 后 hit 分母从 ~493K 变 ~308K，是 chunk 口径变了，不算坏消息。
14. **MTP-on 的 acc 噪声**：n≈50 时 ±8 点都可能是 1σ；别用单发 acc 下定论。
15. **768K 这发 MTP 没 draft（acc 0/0，只 lookup 2/5）**：机制未查，不作结论；tg 29.75<32 已按线停手。
16. **`--seed`/temp**：本库全部 `GEN` 贪心（temp0），没有采样。

## 三、机器 / 余量的坑

17. **GPU0（4080 12G）是贴线的**：512K 跑中 live free 712 MiB；480K 尾 device used 11.87 GiB。靠 **elastic KV**（`NCX_ELASTIC_KV` auto on，480K 只映射 1.953/2.12 GiB）＋ hot pool 动态收缩（2140→1715 @512K、→1407 @640K、→1162 @768K）撑住。
18. **GPU1（2080Ti 22G）**：9215 专家 19.50 GiB（TMAX 2048）＋运行开销 ~1.9 GiB ⇒ live free ~1.24 GiB。**语音 whisper 也在 GPU1**（~1.2 GiB 常驻）——跑模型前停语音（9000/9880），跑完起回。
19. **主机**：pinned 8.20 GiB＋pageable 2.37（TMAX1024）/2.80 GiB（TMAX2048）；512K 跑中 host avail 3.63 GiB、committed 59.5/87.7 GiB（pagefile 用了 3.2 GB）。不算宽，别再开大头。
20. **旧 0.2.36-B 能 1M 的旧账**：那是 **peer-device 不 pool、不 elastic、Heretic 36.10G**，1M 峰 11062/21066 MiB、MemAvail 6.64 GB。现在 peer-pool 会把空余显存取来装热专家 ⇒「只剩 712 MiB」是引擎自己吃满，不代表到顶；1M 要试得带「少装热专家／换 peer-device／关 TMAX」一起试（本机没试，留 4U 44G）。
21. **GPU 顺序**：起服前必须核（0=4080、1=2080Ti）；`--gpus 1 --peer-device 1` 指反了数字全变。

## 四、模型 / 引擎的坑

22. **stock 0.2.42 不吃 MXFP4 mtp.gguf**（dtype 39）也不吃旧 Heretic（Q5_K dtype 13）；MTP 要用 `--dmtp5 <DMTP5.strata>`（base drafter；对 Abiray 贪心 on/off 同答：7319 ✓）。
23. **A14（`NCX_IQ_TC75=1`）与 acc**：无 #10670 的 P3 树在 512K TMAX1024 上 TC75=1 pp 866（对 TC75=0 619，**+40%**）但 acc 39–40% vs 51–57%（TG 也低）；**#10670 之后 TC75=1 变 992/41.30/acc54**，长文档档不再需要为 tg 让路；长答档 TC75=0 仍更高 acc（57.4%）但 pp 只有 637。
24. **patch 不含 P3a 的 q4lite 改动**（死代码：0.2.42 one-engine ncx 不编 q4lite .cu；35B 走 Q4S）。`patches/0.2.42-P3-plus-10670-merged.patch` 对干净 v0.2.42 树 `git apply --ignore-whitespace` 可过（已验：6 文件逐字等于最终树）。
25. **exe sha 依赖工具链**（VS BuildTools 14.44＋CUDA 13.0；重编大小/行为应一致，sha 可能不同）。

## 五、边界

- 只覆盖**文本**；视觉 mmproj 未用。
- **1M 未在本机跑**（768K tg<32 按线停手）；640K 是极限档。
- 本库只对 34 GB（4080+2080Ti）＋32 GB 机器；4U 44G 未做阶梯。
- 引擎是社区补丁分支（0.2.42＋P3＋#10670）；上游未来版本可能不同。
- 不改生产／默认档（本机 0.2.42-C、0233、P3 build 全程未动）。
- 许可：数据/文档 CC-BY-4.0、代码/补丁 MIT。
