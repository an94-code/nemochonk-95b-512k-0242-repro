# data/prompts/ · 题（token-id 序列，逗号分隔）

| 文件 | tokens | 怎么来 | 用在哪 |
|---|---:|---|---|
| `_a14_32k_ids.txt` | 30,720 | `_a14_512k_ids.txt` 的前 30,720 个 id | 32K 探针 / 三题门（ctx 32768、MTP off、GEN 128/96） |
| `_a14_512k_ids.txt` | 480,036 | 原始 512K 题 | 512K（ctx 524288、GEN 128） |
| `_a14_640k_ids.txt` | 640,000 | 原题 **480,022 头** ＋ `ids[2000:2000+159964]` 填充 **插在问句前** ＋ 原 **14-token 问句尾** `ids[480022:]` | 640K（ctx 655360） |
| `_a14_768k_ids.txt` | 768,000 | 同上，填充 `ids[2000:2000+287964]` | 768K（ctx 786432） |

## 原题结构（`_a14_512k_ids.txt`）

- 头：`<s>[MODEL_SETTINGS]{"reasoning_effort":"high"}[/MODEL_SETTINGS][INST]`
- 正文：大量重复的「The quick brown fox jumps over the lazy dog.」＋「The secret code is 7319.」
- 末尾（最后 14 tok，`ids[480022:]`）：`\nWhat is the secret code? Reply with just the number.[/INST]`
- 期望答：`[/THINK]7319`（temp0 / 贪心；GEN 128 时通常 61–64 tok 内 stop）。

⚠️ 640K/768K **不要**把填充加在问句之后（问句被顶到中间，模型只会续写，答非 7319；见 `NOTES.md` §12）。

32K 三题门不在 id 文件里：由 `bench/ncx_kv_gate.py` 用模型 tokenizer 现场编码三句短问（`17 + 25`→42、France capital→Paris、cat→cat），`[INST] … [/INST]`、GEN 96、ctx 32768。
