"""BF16 skinny GEMM on RTX 4090: search CuTe DSL configs and compare them with F.linear (cuBLAS).

  gemm_tune.py probe  OUT   few configs, a few minutes; estimates the saving per decode step
  gemm_tune.py tune   OUT   full search + re-measurement, writes OUT/plans.json
  gemm_tune.py verify OUT   re-measures plans.json on every GPU, keeps what passes on all of them, writes OUT/final.json

All timing is done inside CUDA graph replay. cold: L2 is flushed before every replay and every graph node reads a
different weight copy; hot: the same weight is read again and again.
"""
import json
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

MS = (1, 2, 3, 4, 6, 8, 12, 16)
MARGIN = 1.03  # an entry is kept only if it is at least 3% faster both hot and cold
# (N, K): (role, is shared expert). Role names follow the comments of the upstream tables; shapes.py results are merged in
SHAPES = {
    (32, 2048): ("linear_attn.in_proj_ba (TP=2)", False),
    (6144, 2048): ("linear_attn.in_proj_qkvz (TP=2)", False),
    (5248, 2048): ("self_attn.qkv_proj + index_qk (TP=2)", False),
    (16, 2048): ("linear_attn.in_proj_ba (TP=4)", False),
    (3072, 2048): ("linear_attn.in_proj_qkvz (TP=4)", False),
    (3200, 2048): ("self_attn.qkv_proj + index_qk (TP=4)", False),
    (2048, 1024): ("GDN and QSA out_proj (TP=4)", False),
    (512, 2048): ("shared_expert.gate_up_proj (TP=2)", True),
    (2048, 256): ("shared_expert.down_proj (TP=2)", True),
    (2048, 128): ("shared_expert.down_proj (TP=4)", True),
}
# Shapes that the TP=1 PR #73269 measured and left on cuBLAS on purpose. Plans are looked up by shape, so adding them would change TP=1
SKIP = {(1024, 2048), (2048, 512), (1, 2048), (9856, 2048), (10240, 2048), (248320, 2048)}
SKIP |= {(124160, 2048), (62080, 2048)}  # lm_head at TP=2/TP=4: at most 3% faster in the probe, bound by memory bandwidth, stays on cuBLAS
# Calls per decode step for each shape (40 layers = 30 GDN + 10 QSA, from the model config); shapes.py results take precedence
COUNTS = {2: {(32, 2048): 30, (6144, 2048): 30, (5248, 2048): 10, (512, 2048): 40, (2048, 256): 40},
          4: {(16, 2048): 30, (3072, 2048): 30, (3200, 2048): 10, (2048, 1024): 40, (2048, 128): 40}}


def load_shapes(out):
    shapes, counts = dict(SHAPES), {tp: dict(c) for tp, c in COUNTS.items()}
    for tp in (2, 4):
        p = out / f"shapes_tp{tp}.json"
        if not p.exists():
            continue
        rows = json.loads(p.read_text())
        counts[tp] = {}
        for r in rows:
            key = (r["n"], r["k"])
            counts[tp][key] = r["count"]
            if key not in SKIP:
                shapes.setdefault(key, (f"{', '.join(r['roles'])} (TP={tp})", any("shared_expert" in x for x in r["roles"])))
    return shapes, counts


def configs(m, n, k, quick):
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import SkinnyGemmConfig as C

    for block in ((128, 256) if k >= 2048 else (32, 64)) if quick else (32, 64, 128, 256):
        for vec in (4, 8) if quick else (2, 4, 8):
            tile = block * vec
            if k % tile:
                continue
            for outs in (1, 2) if quick else (1, 2, 4, 8):
                if n % outs or m * outs * vec > 512:
                    continue
                if k >= 2 * tile and m * outs * vec * (k // tile) <= 4096:
                    yield C(m, block, outs, vector_width=vec, static_k=k)
                for unroll in (1,) if quick else (1, 2, 4):
                    if k // tile >= unroll and m * outs * vec * unroll <= 1024:
                        yield C(m, block, outs, k_unroll=unroll, vector_width=vec)


class Bench:
    def __init__(self, max_weight_bytes):
        import torch
        from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import shape_dynamic_skinny_gemm as g
        from vllm.utils.torch_utils import current_stream

        self.t, self.g, self.stream = torch, g, current_stream()
        assert g.is_available(), "CuTe DSL (nvidia-cutlass-dsl) is not installed"
        size = max(384 << 20, 2 * max_weight_bytes) // 2
        self.pool = torch.randn(size, device="cuda", dtype=torch.float16).to(torch.bfloat16) * 0.02
        self.flush = torch.ones(160 << 18, device="cuda", dtype=torch.float32)  # 160 MB, larger than the 72 MB L2 of the RTX 4090
        self.mem = torch.cuda.graph_pool_handle()

    def op(self, cfg):
        t = self.t
        return t.nn.functional.linear if cfg is None else (lambda x, w: self.g(x, w, cfg))

    def compile(self, cfg):
        key = (self.t.bfloat16, cfg, False)
        if key not in self.g._compiled:
            self.g._compile(*key)

    def capture(self, cfg, m, n, k, hot):
        t = self.t
        copies = 64 if hot else min(256, self.pool.numel() // (n * k))
        if hot and n * k * 2 > (32 << 20):
            copies = 8
        x = t.randn(m, k, device="cuda", dtype=t.float32).to(t.bfloat16)
        ws = [self.pool[(0 if hot else i) * n * k:][: n * k].view(n, k) for i in range(copies)]
        f = self.op(cfg)
        f(x, ws[0])
        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph, pool=self.mem, stream=self.stream):
            for w in ws:
                f(x, w)
        return graph, copies, x

    def time(self, cap, hot, reps):
        t, (graph, copies, _) = self.t, cap
        a, b, res = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True), []
        for i in range(reps + (1 if hot else 0)):
            if not hot:
                self.flush.sum()
            a.record(self.stream); graph.replay(); b.record(self.stream)
            t.cuda.synchronize()
            res.append(a.elapsed_time(b) * 1e3 / copies)
        return res[1:] if hot else res  # microseconds per call; the first hot replay is warmup only

    def compare(self, cfg, m, n, k, hot, rounds=5):
        """Alternate F.linear -> cfg -> cfg -> F.linear and return (median F.linear, median cfg)."""
        caps = {c: self.capture(c, m, n, k, hot) for c in (None, cfg)}
        got = {None: [], cfg: []}
        for _ in range(rounds):
            for c in (None, cfg, cfg, None):
                got[c] += self.time(caps[c], hot, 3)
        return st.median(got[None]), st.median(got[cfg])

    def error_ratio(self, cfg, m, n, k):
        """Max abs error divided by that of F.linear (FP64 reference), worst of 3 random inputs. The input is a column slice, so strided rows are covered too."""
        t, worst = self.t, 0.0
        rows = min(n, 8192)
        for seed in range(3):
            gen = t.Generator("cuda").manual_seed(seed)
            x = t.randn(m, k + 64, device="cuda", generator=gen).to(t.bfloat16)[:, :k]
            w = t.randn(rows, k, device="cuda", generator=gen).to(t.bfloat16)
            ref = x.double() @ w.double().t()
            e = [(self.op(c)(x, w).double() - ref).abs().max().item() for c in (None, cfg)]
            worst = max(worst, e[1] / e[0])
        return worst


def cfg_dict(c):
    return {f: getattr(c, f) for f in ("num_rows", "block_size", "outputs_per_block", "k_unroll", "vector_width", "static_k")}


def job(mode, out, k, m, shapes):
    ns = sorted(n for n, kk in shapes if kk == k)
    b = Bench(max(ns) * k * 2)
    rows, quick = [], mode == "probe"
    failed = set()
    for n in ns:
        t0, scored = time.time(), []
        base = st.median(b.time(b.capture(None, m, n, k, False), False, 5))
        for c in configs(m, n, k, quick):
            if c in failed:
                continue
            try:
                b.compile(c)
                scored.append((st.median(b.time(b.capture(c, m, n, k, False), False, 3)), str(c), c))
            except Exception as e:  # a config that fails to compile is skipped, but leaves a record
                failed.add(c)
                print(f"[skip] {c}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        if not scored:
            raise RuntimeError(f"({n}, {k}) M={m}: no config could run, see the [skip] reasons above")
        best = None
        for _, _, c in sorted(scored)[: 2 if quick else 5]:
            cold, hot = b.compare(c, m, n, k, False), b.compare(c, m, n, k, True)
            r = {"n": n, "k": k, "m": m, "cfg": cfg_dict(c), "cold": cold, "hot": hot, "err": b.error_ratio(c, m, n, k),
                 "worst": min(cold[0] / cold[1], hot[0] / hot[1])}
            if r["err"] <= 1.0 and (best is None or r["worst"] > best["worst"]):
                best = r
        if best:
            rows.append(best)
            print(f"({n}, {k}) M={m}: cold {best['cold'][0]:.2f}->{best['cold'][1]:.2f} us, hot {best['hot'][0]:.2f}->{best['hot'][1]:.2f} us, "
                  f"{len(scored)} configs, {time.time() - t0:.0f} s", flush=True)
        else:
            print(f"({n}, {k}) M={m}: every top candidate has a larger error than F.linear, not kept (F.linear in the screening pass: {base:.2f} us)", flush=True)
    (out / mode / f"k{k}_m{m}.json").write_text(json.dumps(rows))


def verify_job(out, gpu):
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import SkinnyGemmConfig

    plans = json.loads((out / "plans.json").read_text())
    b = Bench(max(r["n"] * r["k"] * 2 for r in plans))
    rows = []
    for r in plans:
        c = SkinnyGemmConfig(**r["cfg"])
        b.compile(c)
        a = (r["m"], r["n"], r["k"])
        rows.append({"cold": b.compare(c, *a, False), "hot": b.compare(c, *a, True)})
        print(f"GPU{gpu} ({r['n']}, {r['k']}) M={r['m']} {rows[-1]}", flush=True)
    (out / "verify" / f"gpu{gpu}.json").write_text(json.dumps(rows))


def run_all(mode, out, jobs):
    """One process per GPU; a GPU never runs two jobs at the same time."""
    (out / mode).mkdir(parents=True, exist_ok=True)
    gpus = os.environ.get("GPUS", "0,1,2,3").split(",")
    todo, live, bad = list(jobs), {}, []
    try:
        while todo or live:
            for g in gpus:
                if g not in live and todo:
                    pick = next((j for j in todo if mode != "verify" or j[0] == g), None)
                    if pick is None:
                        continue
                    todo.remove(pick)
                    log = out / mode / ("_".join(pick) + ".log")
                    p = subprocess.Popen([sys.executable, __file__, "_" + mode, str(out), *pick], stdout=log.open("w"),
                                         stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": g})
                    live[g] = (p, pick, log)
            for g, (p, pick, log) in list(live.items()):
                if p.poll() is not None:
                    del live[g]
                    print(f"{time.strftime('%H:%M:%S')} {'done' if p.returncode == 0 else '[failed]'} {' '.join(pick)}  left {len(todo) + len(live)}  log {log}", flush=True)
                    if p.returncode:
                        bad.append(log)
            time.sleep(1)
    finally:
        for p, *_ in live.values():
            p.terminate()
    if bad:
        print("Tail of the failed job's log:\n" + bad[0].read_text()[-3000:])
        sys.exit("A job failed, see the log tail above. A re-run skips the jobs that already finished")


def estimate(rows, counts):
    for tp in (2, 4):
        for m in sorted({r["m"] for r in rows}):
            save = {s: sum((r["cold"][0] - r["cold"][1]) * counts[tp].get((r["n"], r["k"]), 0) for r in rows
                           if r["m"] == m and r["worst"] >= MARGIN and r["shared"] == s) for s in (False, True)}
            print(f"TP={tp} M={m}: estimated saving per step {save[False]:.0f} us (shared expert: another {save[True]:.0f} us, which overlaps the routed MoE and does not simply add up)")


def table(rows):
    print("\n| Shape | Role | M | cold F.linear→CuTe (us) | cold ratio | hot ratio |\n|---|---|---:|---:|---:|---:|")
    for r in rows:
        print(f"| ({r['n']}, {r['k']}) | {r['role']} | {r['m']} | {r['cold'][0]:.2f} → {r['cold'][1]:.2f} | "
              f"{r['cold'][0] / r['cold'][1]:.2f}x | {r['hot'][0] / r['hot'][1]:.2f}x |")


def main():
    mode, out = sys.argv[1], Path(sys.argv[2]).resolve()
    shapes, counts = load_shapes(out)
    if mode in ("_probe", "_tune"):
        return job(mode[1:], out, int(sys.argv[3]), int(sys.argv[4]), shapes)
    if mode == "_verify":
        return verify_job(out, sys.argv[3])
    if mode in ("probe", "tune"):
        ms = (1, 2, 4) if mode == "probe" else MS
        jobs = [(str(k), str(m)) for m in reversed(ms) for k in sorted({k for _, k in shapes}, reverse=True)]
        run_all(mode, out, [j for j in jobs if not (out / mode / f"k{j[0]}_m{j[1]}.json").exists()])
        rows = [r for k, m in jobs for r in json.loads((out / mode / f"k{k}_m{m}.json").read_text())]
        for r in rows:
            r["role"], r["shared"] = shapes[(r["n"], r["k"])]
        rows.sort(key=lambda r: (r["shared"], -r["k"], r["n"], r["m"]))
        keep = [r for r in rows if r["worst"] >= MARGIN]
        table(rows if mode == "probe" else keep)
        print(f"\n{len(keep)}/{len(rows)} entries are at least 3% faster both hot and cold")
        if mode == "tune":
            (out / "plans.json").write_text(json.dumps(keep, indent=1))
        estimate(keep, counts)
        return
    if mode == "verify":
        gpus = os.environ.get("GPUS", "0,1,2,3").split(",")
        run_all("verify", out, [(g,) for g in gpus])
        plans = json.loads((out / "plans.json").read_text())
        res = [json.loads((out / "verify" / f"gpu{g}.json").read_text()) for g in gpus]
        final = []
        for i, r in enumerate(plans):
            sp = [x[i][c][0] / x[i][c][1] for x in res for c in ("cold", "hot")]
            r["verify_min"], r["cold"] = min(sp), [st.median(x[i]["cold"][j] for x in res) for j in (0, 1)]
            r["hot"] = [st.median(x[i]["hot"][j] for x in res) for j in (0, 1)]
            if r["verify_min"] >= MARGIN:
                final.append(r)
            else:
                print(f"dropped ({r['n']}, {r['k']}) M={r['m']}: worst re-measured ratio {r['verify_min']:.3f}x")
        (out / "final.json").write_text(json.dumps(final, indent=1))
        table(final)
        print(f"\n{len(plans)} entries re-measured, {len(final)} kept (passed on all {len(gpus)} GPUs)")
        estimate(final, counts)
        return
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
