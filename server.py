"""
Warm TPU v6e HTTP folding worker for openbind0-tpu-pallas.

Keeps weights resident in TPU HBM and caches compiled XLA/Pallas executables
per 128-aligned token bucket so repeated folds skip cold compilation.

Endpoints:
  GET  /health   -> runtime status and cached bucket list
  POST /v1/fold  -> accepts AF3/OpenBind-0 JSON input, returns mmCIF + pTM + pLDDT + timings

Example:
  python3 server.py --weights /path/to/openbind0.int8.bin --port 8091
  curl -s http://127.0.0.1:8091/v1/fold -H "Content-Type: application/json" --data-binary @job_200.json
"""
import argparse
import functools
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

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
    enable_pallas_tpu,
    load_openbind0_haiku_params,
    patch_openbind0_diffusion_head,
    sanitize_finite_float,
    select_best_result,
)

SUPPORTED_BUCKETS = (128, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536)
MAX_SUPPORTED_TOKENS = SUPPORTED_BUCKETS[-1]


def select_buckets_for_length(est_tokens: int) -> list[int]:
    """Return strictly increasing 128-aligned buckets supported by the TPU kernels."""
    if est_tokens > MAX_SUPPORTED_TOKENS:
        raise ValueError(
            f"Input exceeds max supported TPU bucket size ({est_tokens} > {MAX_SUPPORTED_TOKENS} tokens)"
        )
    buckets = [b for b in SUPPORTED_BUCKETS if b >= est_tokens]
    if not buckets:
        raise ValueError(
            f"Input exceeds max supported TPU bucket size ({est_tokens} > {MAX_SUPPORTED_TOKENS} tokens)"
        )
    return buckets


def extract_bucket_size(batch_np: dict) -> int:
    """Extract padded token length from an AF3 featurised batch dict."""
    for key in ("seq_mask", "aatype", "token_mask"):
        if key in batch_np:
            return int(batch_np[key].shape[0])
    raise KeyError(f"Could not determine bucket size from batch keys: {sorted(batch_np.keys())}")


class WarmOpenBind0Engine:
    def __init__(self, weights_path: str, recycles: int, samples: int, use_pallas: bool):
        self.dev = jax.devices()[0]
        self.recycles = recycles
        self.samples = samples
        self.use_pallas = use_pallas
        self.params = load_openbind0_haiku_params(weights_path)
        patch_openbind0_diffusion_head(self.params)
        enable_pallas_tpu(use_pallas)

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

        self.apply_jit = jax.jit(functools.partial(forward_fn.apply, self.params), device=self.dev)
        self.compiled_buckets: set[int] = set()

    def fold_json(self, raw_json: str) -> dict:
        t_e2e_0 = time.perf_counter()
        fold_input = folding_input.Input.from_json(raw_json)
        ccd = chemical_components.Ccd(user_ccd=fold_input.user_ccd)

        t_feat_0 = time.perf_counter()
        featurised = featurisation.featurise_input(
            fold_input=fold_input,
            buckets=list(SUPPORTED_BUCKETS),
            ccd=ccd,
            verbose=False,
        )
        featurise_ms = (time.perf_counter() - t_feat_0) * 1000.0

        seeds = list(getattr(fold_input, "rng_seeds", None) or [1])
        if len(seeds) != len(featurised):
            seeds = (seeds * len(featurised))[: len(featurised)]

        all_results = []
        seed_summaries = []
        total_infer_ms = 0.0
        any_cold = False
        actual_bucket = 0

        for seed, batch_np in zip(seeds, featurised):
            actual_bucket = extract_bucket_size(batch_np)
            if actual_bucket > MAX_SUPPORTED_TOKENS:
                raise ValueError(
                    f"Featurised token length ({actual_bucket}) exceeds max supported bucket ({MAX_SUPPORTED_TOKENS})"
                )
            batch_dev = jax.device_put(
                jax.tree_util.tree_map(jnp.asarray, utils.remove_invalidly_typed_feats(batch_np)),
                self.dev,
            )

            is_cold = actual_bucket not in self.compiled_buckets
            any_cold = any_cold or is_cold
            t0 = time.perf_counter()
            res = self.apply_jit(jax.random.PRNGKey(int(seed)), batch_dev)
            jax.block_until_ready(res)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            total_infer_ms += infer_ms
            self.compiled_buckets.add(actual_bucket)

            res_np = jax.tree_util.tree_map(np.asarray, res)
            res_np = jax.tree_util.tree_map(
                lambda x: x.astype(np.float32) if x.dtype == jnp.bfloat16 else x,
                res_np,
            )
            res_np = dict(res_np)
            res_np["__identifier__"] = b"openbind"
            inf_results = list(
                model.Model.get_inference_result(
                    batch=batch_np, result=res_np, target_name=fold_input.name
                )
            )
            try:
                seed_best = select_best_result(inf_results)
                seed_rank = sanitize_finite_float(seed_best.metadata.get("ranking_score"))
                seed_ptm = sanitize_finite_float(seed_best.metadata.get("ptm"))
            except ValueError:
                seed_rank = None
                seed_ptm = None
            all_results.extend(inf_results)
            seed_summaries.append(
                {
                    "seed": int(seed),
                    "infer_ms": round(infer_ms, 2),
                    "ranking_score": seed_rank,
                    "ptm": seed_ptm,
                }
            )

        best = select_best_result(all_results)
        cif_str = best.predicted_structure.to_mmcif()
        e2e_ms = (time.perf_counter() - t_e2e_0) * 1000.0

        plddts = [
            float(line.split()[14])
            for line in cif_str.splitlines()
            if line.startswith("ATOM ")
        ]
        mean_plddt = sanitize_finite_float(np.mean(plddts)) if plddts else None
        return {
            "name": fold_input.name,
            "bucket": actual_bucket,
            "cold_compile": any_cold,
            "featurise_ms": round(featurise_ms, 2),
            "infer_ms": round(total_infer_ms, 2),
            "e2e_ms": round(e2e_ms, 2),
            "ranking_score": sanitize_finite_float(best.metadata.get("ranking_score")),
            "ptm": sanitize_finite_float(best.metadata.get("ptm")),
            "mean_plddt": round(mean_plddt, 2) if mean_plddt is not None else None,
            "atoms": len(plddts),
            "seeds": seed_summaries,
            "cif": cif_str,
        }


def make_handler(engine: WarmOpenBind0Engine):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict):
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "device": str(engine.dev),
                        "pallas": engine.use_pallas,
                        "recycles": engine.recycles,
                        "samples": engine.samples,
                        "supported_buckets": list(SUPPORTED_BUCKETS),
                        "compiled_buckets": sorted(engine.compiled_buckets),
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/fold":
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                out = engine.fold_json(raw)
                self._send_json(200, out)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Path to openbind0.int8.bin")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--recycles", type=int, default=10)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--no-pallas", action="store_true")
    args = ap.parse_args()

    engine = WarmOpenBind0Engine(
        weights_path=args.weights,
        recycles=args.recycles,
        samples=args.samples,
        use_pallas=not args.no_pallas,
    )
    httpd = HTTPServer((args.host, args.port), make_handler(engine))
    print(
        f"[openbind0-tpu] Listening on http://{args.host}:{args.port} "
        f"(device={engine.dev}, pallas={engine.use_pallas}, R{args.recycles} S{args.samples})",
        flush=True,
    )
    httpd.serve_forever()


if __name__ == "__main__":
    main()
