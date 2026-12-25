# bench/ · 驱动脚本（stdin 协议）

| 脚本 | 作用 |
|---|---|
| `ncx_kv_bench.py <ctx> <ids_file> <out.log> [maxnew=128]` | 起 `ncx.exe serve`，等 `READY`，发 `GEN <maxnew> <ids>`，解析 `PP`/`DONE`/`T`；写 `<out.log>`（带时间戳）、`<out.log>.err`（引擎 stderr）、`<out.log>.text`（解码输出）。 |
| `ncx_kv_gate.py` | 32K 三题门（42／Paris／cat，ctx 32768、MTP off、GEN 96、temp0）；写 `0.2.42-<P2_GATE_TAG>-qgate32k-<ts>.log`。 |

## 环境变量

- `P2_EXE`：ncx.exe 路径
- `P2_MTP=1|0`：MTP on（`--dmtp5 <P2_DMTP5> --spec 1`）／off（`--spec 0`）
- `P2_KV`：`q4_0`（默认）／`q8_0`／`bf16`
- `P2_EXTRA_ARGS`：追加到命令行（空格分隔）
- `P2_GATE_TAG`：门日志前缀
- 引擎 env 直接透传：`NCX_IQ_TC75`、`NCX_TMAX`、`NCX_PAGEABLE_RAM_GIB`、`NCX_MTP_DEPTH`、`NCX_DCUT`、`NCX_MTP_WINDOW`、`NCX_MTP_TOPK`、`NCX_CPU_MAX_PINNED`、`NCX_CPU_MAX_PAGEABLE`、`NCX_ELASTIC_KV`、`NCX_PROF` 等

## 注意

- 两个脚本里 `EXE/MODEL/MTP` 与 `gguf` python 包路径（本机 `D:\DSH\strata-0.2.40-C\control\third_party\strata-gguf-py`）是**本机绝对路径**——换机器先改这三处（`pip install gguf` 或改 `sys.path`）。
- `DONE` 字段：`DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <hits> <lookups> …`；`hits=parts[9], looks=parts[10]`（旧脚本曾错位一位）。
- 512K 前停语音（whisper 在 GPU1 占 ~1.2 GiB）；跑完起回 9000/9880。
