"""
Reproducible Stock XLA vs Pallas Mosaic TPU v6e benchmark for AlphaFold 3 + OpenBind-0.

Reports BOTH:
  - warm_infer_ms: device-side apply_jit + block_until_ready (apples-to-apples with GPU inference benchmarks)
  - warm_e2e_ms:   H2D transfer + inference + D2H transfer + postprocessing + mmCIF serialization/write
  - featurise_ms:  CPU input featurisation time (reported separately)

Example:
  python3 bench_openbind0_tpu.py \
    --weights /tmp/openbind0.int8.bin \
    --inputs-dir /tmp/inputs \
    --lengths 200,600,1000 \
    --recycles 10 --samples 5 \
    --out-dir /tmp/out_cifs
"""
import argparse
import functools
import os
import time

os.environ.setdefault(
    "LIBTPU_INIT_ARGS",
    "--xla_jf_conv_input_fusion=false --xla_jf_conv_output_fusion=false",
)

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.data import featurisation
from alphafold3.model import model
from alphafold3.model.components import utils

from af3_tpu_pallas import (
    HOOK_COUNTS,
    compute_active_atom_subsets,
    enable_pallas_tpu,
    load_openbind0_haiku_params,
    patch_openbind0_diffusion_head,
    select_best_result,
    set_active_atom_subsets,
)


def next_bucket_128(length: int) -> int:
    return max(128, ((length + 127) // 128) * 128)


def extract_ca_and_plddt(cif_str: str):
    ca, plddts = [], []
    for line in cif_str.splitlines():
        if line.startswith("ATOM "):
            p = line.split()
            plddts.append(float(p[14]))
            if p[3] == "CA":
                ca.append([float(p[10]), float(p[11]), float(p[12])])
    return np.asarray(ca, dtype=np.float64), float(np.mean(plddts))


def run_variant(
    L: int,
    tag: str,
    use_pallas: bool,
    params,
    seeds: list[int],
    featurised_examples: list[dict],
    fold_input,
    dev,
    recycles: int,
    samples: int,
    out_dir: str,
    tpu_rate_usd_hr: float,
    featurise_ms: float,
):
    enable_pallas_tpu(use_pallas)
    set_active_atom_subsets(compute_active_atom_subsets(featurised_examples[0]) if use_pallas else None)
    config = model.Model.Config()
    config.global_config.flash_attention_implementation = "xla"
    config.heads.diffusion.eval.num_samples = samples
    config.num_recycles = recycles
    if use_pallas:
        config.global_config.pair_attention_chunk_size = [(1536, 1536)]
        config.global_config.pair_transition_shard_spec = [(1536, 1536)]

    @hk.transform
    def forward_fn(batch):
        return model.Model(config)(batch)

    apply_jit = jax.jit(functools.partial(forward_fn.apply, params), device=dev)

    # Cold compile + warmup on first seed
    first_dev = jax.device_put(
        jax.tree_util.tree_map(jnp.asarray, utils.remove_invalidly_typed_feats(featurised_examples[0])),
        dev,
    )
    t0 = time.perf_counter()
    res = apply_jit(jax.random.PRNGKey(int(seeds[0])), first_dev)
    jax.block_until_ready(res)
    cold_s = time.perf_counter() - t0

    # Warm inference-only timing (2x runs on first seed for apples-to-apples device timing)
    infer_runs = []
    for _ in range(2):
        tw = time.perf_counter()
        res = apply_jit(jax.random.PRNGKey(int(seeds[0])), first_dev)
        jax.block_until_ready(res)
        infer_runs.append((time.perf_counter() - tw) * 1000.0)
    warm_infer_ms = min(infer_runs)

    # Full warm end-to-end pass across all requested seeds (H2D + infer + D2H + postprocess + mmCIF write)
    t_e2e_0 = time.perf_counter()
    all_results = []
    for seed, batch_np in zip(seeds, featurised_examples):
        batch_dev = jax.device_put(
            jax.tree_util.tree_map(jnp.asarray, utils.remove_invalidly_typed_feats(batch_np)),
            dev,
        )
        res = apply_jit(jax.random.PRNGKey(int(seed)), batch_dev)
        jax.block_until_ready(res)
        res_np = jax.tree_util.tree_map(np.asarray, res)
        res_np = jax.tree_util.tree_map(
            lambda x: x.astype(np.float32) if x.dtype == jnp.bfloat16 else x,
            res_np,
        )
        res_np = dict(res_np)
        res_np["__identifier__"] = b"openbind"
        all_results.extend(
            model.Model.get_inference_result(
                batch=batch_np, result=res_np, target_name=fold_input.name
            )
        )

    best = select_best_result(all_results)
    cif_str = best.predicted_structure.to_mmcif()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"bench7_{L}_{tag}.cif")
    with open(out_path, "w") as f:
        f.write(cif_str)
    warm_e2e_ms = (time.perf_counter() - t_e2e_0) * 1000.0

    ca, mean_plddt = extract_ca_and_plddt(cif_str)
    ptm = float(best.metadata.get("ptm", float("nan")))
    ranking_score = float(best.metadata.get("ranking_score", float("nan")))
    cost_1k_infer = (warm_infer_ms / 1000.0) * 1000.0 / 3600.0 * tpu_rate_usd_hr
    cost_1k_e2e = ((warm_e2e_ms + featurise_ms) / 1000.0) * 1000.0 / 3600.0 * tpu_rate_usd_hr
    print(
        f"[L={L} {tag}] cold={cold_s:.2f}s | warm_infer={warm_infer_ms:.1f} ms "
        f"(runs={[round(t, 1) for t in infer_runs]}) | warm_e2e={warm_e2e_ms:.1f} ms | "
        f"feat={featurise_ms:.1f} ms | $/1kF_infer=${cost_1k_infer:.3f} | $/1kF_e2e=${cost_1k_e2e:.3f} | "
        f"rank={ranking_score:.4f} | pTM={ptm:.4f} | mean_pLDDT={mean_plddt:.2f} | "
        f"CA={len(ca)} | hooks={dict(HOOK_COUNTS)}",
        flush=True,
    )
    return warm_infer_ms, warm_e2e_ms, ptm, mean_plddt, cost_1k_infer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Path to openbind0.int8.bin")
    ap.add_argument("--inputs-dir", required=True, help="Directory with job_<L>.json files")
    ap.add_argument("--lengths", default="200,600,1000", help="Comma-separated lengths")
    ap.add_argument("--recycles", type=int, default=10)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--out-dir", default="/tmp/openbind0_tpu_cifs")
    ap.add_argument("--tpu-rate", type=float, default=0.81, help="TPU hourly rate in USD")
    args = ap.parse_args()

    print("JAX:", jax.__version__, "DEVICES:", jax.devices(), flush=True)
    dev = jax.devices()[0]
    params = load_openbind0_haiku_params(args.weights)
    patch_openbind0_diffusion_head(params)

    for raw_l in args.lengths.split(","):
        L = int(raw_l.strip())
        bucket = next_bucket_128(L)
        job_path = os.path.join(args.inputs_dir, f"job_{L}.json")
        print(f"\n=== L={L} (bucket={bucket}, R{args.recycles} S{args.samples}) ===", flush=True)
        with open(job_path, "r") as f:
            fold_input = folding_input.Input.from_json(f.read())
        ccd = chemical_components.Ccd(user_ccd=fold_input.user_ccd)
        t_f0 = time.perf_counter()
        featurised_examples = featurisation.featurise_input(
            fold_input=fold_input, buckets=[bucket], ccd=ccd, verbose=False
        )
        featurise_ms = (time.perf_counter() - t_f0) * 1000.0
        seeds = list(getattr(fold_input, "rng_seeds", None) or [1])
        if len(seeds) != len(featurised_examples):
            seeds = (seeds * len(featurised_examples))[: len(featurised_examples)]

        ms_s, e2e_s, ptm_s, pl_s, c_s = run_variant(
            L, "stock", False, params, seeds, featurised_examples, fold_input, dev,
            args.recycles, args.samples, args.out_dir, args.tpu_rate, featurise_ms,
        )
        ms_p, e2e_p, ptm_p, pl_p, c_p = run_variant(
            L, "pallas", True, params, seeds, featurised_examples, fold_input, dev,
            args.recycles, args.samples, args.out_dir, args.tpu_rate, featurise_ms,
        )
        print(
            f"[SUMMARY L={L}] infer: {ms_s:.1f} ms -> {ms_p:.1f} ms ({ms_s/ms_p:.2f}x) | "
            f"e2e: {e2e_s:.1f} ms -> {e2e_p:.1f} ms | $/1kF_infer: ${c_s:.2f} -> ${c_p:.2f} | "
            f"pTM: {ptm_s:.4f} -> {ptm_p:.4f} | pLDDT: {pl_s:.2f} -> {pl_p:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
