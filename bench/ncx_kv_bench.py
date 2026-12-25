# P2 512K gen128 bench: stock 0.2.42 nemochonk engine (ncx runtime) + Abiray 95B IQ3_XXS.
# usage: python _p2_0242_bench.py <ctx> <ids_file> <out> [maxnew=128] [dec_out]
# env: P2_MTP=1 -> --dmtp5 <mtp gguf> --spec 1 ; else --spec 0 (no drafter)
#      NCX_PAGEABLE_RAM_GIB default 4.0 (same recipe as 0.2.40 512K gen128)
import subprocess, sys, time, threading, queue, json, os, re

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

EXE = os.getenv("P2_EXE", r"D:\DSH\strata-0.2.42-C\nemochonk\strata-nemochonk.exe")
MODEL = r"E:\MO-冷仓\02-模型\_nemochonk-abiray-20261225\NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ3_XXS.gguf"
MTP = r"E:\MO-冷仓\02-模型\_nemochonk-20261220\NemoChonk-Nano-95B-A7B-DMTP5.strata"  # 0.2.42 --dmtp5 wants the DMTP5 .strata sidecar (not the llama.cpp MXFP4 gguf)
MTP = os.getenv("P2_DMTP5", MTP)

def main():
    ctx = int(sys.argv[1])
    ids_file = sys.argv[2]
    out = sys.argv[3]
    maxnew = int(sys.argv[4]) if len(sys.argv) > 4 else 128
    dec_out = sys.argv[5] if len(sys.argv) > 5 else (out + ".text")
    err = out + ".err"
    ids = open(ids_file, "r", encoding="utf-8").read().strip()
    if not ids:
        print("empty ids"); sys.exit(2)

    try:
        sys.path.insert(0, r"D:\DSH\strata-0.2.40-C\control\third_party\strata-gguf-py")
        from gguf import GGUFReader
        r = GGUFReader(MODEL)
        TOKS = r.fields["tokenizer.ggml.tokens"].contents()
    except Exception as e:
        TOKS = []; print("token load err", e, flush=True)

    log = open(out, "w", encoding="utf-8")
    def say(s):
        line = "[%s] %s" % (time.strftime("%H:%M:%S"), s)
        print(line, flush=True); log.write(line + "\n"); log.flush()

    mtp_on = os.getenv("P2_MTP", "0") == "1"
    kv = os.getenv("P2_KV", "q4_0")
    args = [EXE, "serve", "--model", MODEL, "--ctx", str(ctx), "--gpus", "1", "--peer-device", "1", "--peer-pool", "--kv", kv, "--ram-gib", "8.2"]
    if mtp_on:
        args += ["--dmtp5", MTP, "--spec", "1"]
    else:
        args += ["--spec", "0"]
    extra = os.getenv("P2_EXTRA_ARGS", "").strip()
    if extra:
        args += extra.split()
    env = dict(os.environ)
    env.setdefault("NCX_PAGEABLE_RAM_GIB", "4.0")
    log.write("ENV P2_MTP=%s P2_KV=%s P2_EXTRA_ARGS=%s NCX_PAGEABLE_RAM_GIB=%s NCX_IQ_TC75=%s NCX_ELASTIC_KV=%s EXE=%s\n" % (os.getenv("P2_MTP", "0"), kv, extra, env.get("NCX_PAGEABLE_RAM_GIB"), env.get("NCX_IQ_TC75", ""), env.get("NCX_ELASTIC_KV", "(auto)"), EXE))
    say("CMD: " + " ".join(args))
    t0 = time.time()
    errf = open(err, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True, bufsize=1, env=env)
    q = queue.Queue()
    def rd():
        for ln in p.stdout:
            q.put(ln.rstrip("\n"))
        q.put(None)
    threading.Thread(target=rd, daemon=True).start()

    ready = False
    deadline = time.time() + 1800
    last = 0
    while time.time() < deadline:
        try:
            ln = q.get(timeout=2)
        except queue.Empty:
            if p.poll() is not None:
                say("process exited rc=%s" % p.returncode); break
            if time.time() - last > 30:
                last = time.time(); say("waiting ready... %.0fs" % (time.time() - t0))
            continue
        if ln is None:
            say("stdout EOF rc=%s" % p.poll()); break
        say("OUT: " + ln[:400])
        if ln.startswith("READY"):
            ready = True; break
    if not ready:
        say("NOT READY"); p.kill(); sys.exit(2)
    say("READY in %.1fs" % (time.time() - t0))

    say("SEND GEN %d <%d ids>" % (maxnew, ids.count(",") + 1))
    t1 = time.time()
    p.stdin.write("GEN %d %s\n" % (maxnew, ids)); p.stdin.flush()

    toks = []
    done = None
    deadline = time.time() + 3600
    while time.time() < deadline:
        try:
            ln = q.get(timeout=5)
        except queue.Empty:
            if p.poll() is not None:
                say("process exited rc=%s" % p.returncode); break
            continue
        if ln is None:
            say("stdout EOF rc=%s" % p.poll()); break
        if ln.startswith("T "):
            toks.append(int(ln.split()[1]))
            continue
        if ln.startswith("PP ") or ln.startswith("DONE") or ln.startswith("ERR") or ln.startswith("RESUME"):
            say("OUT: " + ln[:500])
        if ln.startswith("DONE") or ln.startswith("ERR"):
            done = ln; break
    wall = time.time() - t1
    if done and done.startswith("DONE"):
        parts = done.split()
        # DONE gen prompt_tokens pp_ms tg_ms finish mtp_acc mtp_drafted reused hits lookups [pred...]
        try:
            gen = int(parts[1]); pt = int(parts[2]); pp_ms = float(parts[3]); tg_ms = float(parts[4]); fin = parts[5]
            hits = int(parts[9]); looks = int(parts[10])
            pp = pt / (pp_ms / 1000.0) if pp_ms > 0 else 0.0
            tg = gen / (tg_ms / 1000.0) if tg_ms > 0 and gen > 0 else 0.0
            histxt = ""
            if TOKS:
                txt = "".join(TOKS[t] if 0 <= t < len(TOKS) else "?" for t in toks)
                open(dec_out, "w", encoding="utf-8").write(txt)
                histxt = " hits/looks=%d/%d(%.1f%%)" % (hits, looks, 100.0 * hits / looks if looks else 0.0)
                histxt += " text_head=" + repr(txt[:160])
            say("RESULT pp=%.2f tok/s prompt=%d pp_ms=%.1f tg=%.2f tok/s gen=%d finish=%s wall=%.1fs%s" % (pp, pt, pp_ms, tg, gen, fin, wall, histxt))
            log.write(json.dumps({"pp": pp, "prompt": pt, "pp_ms": pp_ms, "tg": tg, "gen": gen, "finish": fin, "hits": hits, "looks": looks, "wall": wall}) + "\n")
        except Exception as e:
            say("parse err: %s in %s" % (e, done))
    else:
        say("NO DONE (%s)" % (done,))
    try:
        p.stdin.write("QUIT\n"); p.stdin.flush(); p.wait(timeout=10)
    except Exception:
        try: p.kill()
        except Exception: pass
    say("EXIT rc=%s total=%.1fs" % (p.returncode, time.time() - t0))
    log.close()

if __name__ == "__main__":
    main()
