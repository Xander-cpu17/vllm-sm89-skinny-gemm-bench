"""Write final.json into vLLM's SM89 table. Usage: patch_table.py <original low_latency_gemm.py> <final.json> <out.py> [--shared]"""
import collections
import json
import re
import sys

src, final, dst = open(sys.argv[1]).read(), json.load(open(sys.argv[2])), sys.argv[3]
groups = collections.OrderedDict()
for r in final:
    if r["shared"] and ("--shared" not in sys.argv or r["m"] > 2):  # shared expert: M<=2 only, like the upstream SM80 table
        continue
    groups.setdefault((r["n"], r["k"], r["role"]), []).append(r["cfg"])


def line(c):
    a = [str(c["num_rows"]), str(c["block_size"]), str(c["outputs_per_block"])]
    a += [f"k_unroll={c['k_unroll']}"] * (c["k_unroll"] != 1) + [f"vector_width={c['vector_width']}"] * (c["vector_width"] != 8)
    a += [f"static_k={c['static_k']}"] * (c["static_k"] is not None)
    return f"        {c['num_rows']}: SkinnyGemmConfig({', '.join(a)}),\n"


m = re.search(r"^QWEN4_EXP_SM89_GEMM_PLANS\b.*?^}\n", src, re.S | re.M)
assert m, "QWEN4_EXP_SM89_GEMM_PLANS not found"
body = ""
for (n, k, role), cfgs in groups.items():
    assert f"    ({n}, {k}): {{" not in m[0], f"main already has ({n}, {k}): stop and check"
    body += f"    # {role}.\n    ({n}, {k}): {{\n" + "".join(line(c) for c in sorted(cfgs, key=lambda c: c["num_rows"])) + "    },\n"
open(dst, "w").write(src[: m.end() - 2] + body + src[m.end() - 2 :])
print(f"added {len(groups)} shapes, {sum(map(len, groups.values()))} entries -> {dst}")
