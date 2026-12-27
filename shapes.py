"""Start Qwen4-35B-A3B-FP8 with dummy weights and list the linear layers that are still BF16 on each rank. Usage: shapes.py <TP> <out.json> [model]"""
import collections
import json
import os
import re
import sys

os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
os.environ["PYTHONPATH"] = os.path.dirname(os.path.abspath(__file__)) + os.pathsep + os.environ.get("PYTHONPATH", "")  # apply_model sends the function to every worker


def main():
    from shapes_fn import collect
    from vllm import LLM

    tp, path = int(sys.argv[1]), sys.argv[2]
    model = sys.argv[3] if len(sys.argv) > 3 else "Qwen/Qwen4-35B-A3B-FP8"
    llm = LLM(model=model, tensor_parallel_size=tp, load_format="dummy", enforce_eager=True, trust_remote_code=True, language_model_only=True,
              max_model_len=4096, max_num_seqs=8, max_num_batched_tokens=2048, gpu_memory_utilization=0.95,
              kv_cache_dtype="fp8", engram_config={"cpu_offload": True, "dp_shared_memory": False})
    groups = collections.defaultdict(list)
    for name, n, k in llm.apply_model(collect)[0]:
        groups[(n, k)].append(name)
    rows = [{"n": n, "k": k, "count": len(v), "roles": sorted({re.sub(r"\.\d+\.", ".*.", x) for x in v})}
            for (n, k), v in sorted(groups.items())]
    json.dump(rows, open(path, "w"), indent=1)
    for r in rows:
        print(f"TP={tp}  ({r['n']}, {r['k']})  ×{r['count']}  {', '.join(r['roles'])}")


if __name__ == "__main__":
    main()
