# P2 32K quality gate: stock 0.2.42 nemochonk engine (ncx runtime) + Abiray 95B IQ3_XXS.
# Same 3 short questions (42 / Paris / cat), temp0 (GEN is greedy), peer-pool, ctx 32768, no MTP.
import subprocess, sys, time, threading, queue, json, os

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

EXE = os.getenv("P2_EXE", r"D:\DSH\strata-0.2.42-C\nemochonk\strata-nemochonk.exe")
MODEL = r"E:\MO-冷仓\02-模型\_nemochonk-abiray-20261225\NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ3_XXS.gguf"
sys.path.insert(0, r"D:\DSH\strata-0.2.40-C\control\tools")
import strata_tokenizer as st
from gguf_reader import GGUFFile

md = GGUFFile(MODEL).metadata
special = {k: int(md[k]) for k in md if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
tok = st.Tokenizer(list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.merges"]),
                   list(md.get("tokenizer.ggml.token_type") or []) or None, "nemochonk", special)
TOKS = list(md["tokenizer.ggml.tokens"])

QUESTIONS = [
    "What is 17 + 25? Reply with just the number.",
    "Name the capital city of France. Reply with just the city name.",
    "In the sentence 'The cat sat on the mat', what animal is on the mat? Reply with one word.",
]
MAXNEW = 96

def run_arm(ts):
    out = r"D:\DSH_Workspace\_audit\0.2.42-%s-qgate32k-%s.log" % (os.getenv("P2_GATE_TAG", "P2-stock"), ts)
    err = out + ".err"
    kv = os.getenv("P2_KV", "q4_0")
    args = [EXE, "serve", "--model", MODEL, "--ctx", "32768", "--gpus", "1",
            "--peer-device", "1", "--peer-pool", "--kv", kv, "--ram-gib", "8.2"]
    extra = os.getenv("P2_EXTRA_ARGS", "").strip()
    if extra:
        args += extra.split()
    if os.getenv("P2_MTP", "0") == "1":
        args += ["--dmtp5", os.getenv("P2_DMTP5", r"E:\MO-冷仓\02-模型\_nemochonk-20261220\NemoChonk-Nano-95B-A7B-DMTP5.strata"), "--spec", "1"]
    else:
        args += ["--spec", "0"]
    env = dict(os.environ)
    log = open(out, "w", encoding="utf-8")
    def say(s):
        line = "[%s] %s" % (time.strftime("%H:%M:%S"), s)
        print(line, flush=True); log.write(line + "\n"); log.flush()
    say("CMD: " + " ".join(args))
    t0 = time.time()
    errf = open(err, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf,
                         text=True, bufsize=1, env=env)
    q = queue.Queue()
    def rd():
        for ln in p.stdout:
            q.put(ln.rstrip("\n"))
        q.put(None)
    threading.Thread(target=rd, daemon=True).start()
    ready = False; deadline = time.time() + 900
    while time.time() < deadline:
        try:
            ln = q.get(timeout=2)
        except queue.Empty:
            if p.poll() is not None:
                say("exited rc=%s" % p.returncode); break
            continue
        if ln is None:
            say("stdout EOF rc=%s" % p.poll()); break
        if ln.startswith("READY"):
            ready = True; break
        if ln.startswith("INFO"):
            say("OUT: " + ln[:300])
    if not ready:
        say("NOT READY"); p.kill(); return None
    say("READY in %.1fs" % (time.time() - t0))
    results = []
    for qi, qq in enumerate(QUESTIONS, 1):
        text = "<s>[INST] " + qq + " [/INST]"
        ids = tok.encode(text, parse_special=True)
        say("Q%d (%d ids): %s" % (qi, len(ids), qq))
        p.stdin.write("GEN %d %s\n" % (MAXNEW, ",".join(map(str, ids)))); p.stdin.flush()
        toks = []; done = None; deadline = time.time() + 300
        while time.time() < deadline:
            try:
                ln = q.get(timeout=2)
            except queue.Empty:
                if p.poll() is not None:
                    break
                continue
            if ln is None:
                break
            if ln.startswith("T "):
                toks.append(int(ln.split()[1])); continue
            if ln.startswith("DONE") or ln.startswith("ERR"):
                done = ln; break
        txt = "".join(TOKS[t] if 0 <= t < len(TOKS) else "?" for t in toks)
        say("Q%d DONE=%s" % (qi, done))
        say("Q%d GEN_TEXT=%s" % (qi, txt.replace("\n", "\\n")))
        results.append({"q": qq, "text": txt, "done": done})
    try:
        p.stdin.write("QUIT\n"); p.stdin.flush(); p.wait(timeout=10)
    except Exception:
        try: p.kill()
        except Exception: pass
    say("EXIT rc=%s total=%.1fs" % (p.returncode, time.time() - t0))
    log.close()
    return results

if __name__ == "__main__":
    ts = time.strftime("%Y%m%d-%H%M%S")
    r = run_arm(ts)
    print(json.dumps({"ts": ts, "results": r}, ensure_ascii=False, indent=1))
