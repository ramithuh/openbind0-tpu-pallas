# openbind0-tpu-pallas (Experimental)

**Experimental, zero-fork Pallas Mosaic TPU `v6e` (Trillium) drop-in accelerator for [`google-deepmind/alphafold3`](https://github.com/google-deepmind/alphafold3) + OpenBind-0 weights.**

On a single `\$0.81/hr` Spot Google Cloud **TPU `v6e-1`**, these drop-in Pallas Mosaic TPU hooks deliver up to **`3.14x` warm on-device inference speedup** (`-86.4 seconds` per fold at `L=1000`, `R10 S5 T200`) over stock XLA `alphafold3`, cutting inference cost per 1,000 folds **25% to 44% below Stock OpenBind-0 on NVIDIA H100 SXM** (`\$4.39/hr`) across all three tested lengths (`L=200`, `L=600`, `L=1000`) while generating valid mmCIF structures (`0` NaN/Inf).

> **Status:** Experimental prototype. No fork of `alphafold3` is required; `enable_pallas_tpu(True)` monkey-patches `tokamax`, `TransitionBlock`, `TriangleMultiplication`, `DiffusionHead`, and `diffusion_transformer` at runtime.

---

## Warm On-Device Inference Benchmark (`R10 S5 T200`, 1x TPU `v6e-1`)

All timings below measure **warm on-device inference** (`apply_jit` + `block_until_ready` for 10 recycles = 11 Trunk passes, 5 diffusion samples, 200 diffusion steps) using `openbind0.int8.bin` weights on `europe-west4-a` TPU `v6e-1` (JAX `0.10.2`, `alphafold3==3.0.6.dev1`), matching the measurement boundary of H100 OpenBind-0 inference benchmarks. CPU featurisation, D2H transfer, and mmCIF writing are excluded from `warm_infer_ms` (and reported separately by `bench_openbind0_tpu.py` as `featurise_ms` and `warm_e2e_ms`). Pricing compares Spot TPU `v6e-1` (`\$0.81/hr`) vs NVIDIA H100 SXM (`\$4.39/hr`).

| Length (`bucket`) | Stock XLA TPU `v6e-1` (`ms` / `$/1kF`) | **`openbind0-tpu-pallas` `v6e-1`** (`ms` / `$/1kF`) | **Speedup vs Stock TPU** | Stock OpenBind-0 H100 (`ms` / `$/1kF`) | Anthropic `3.87x` H100 Target* (`ms` / `$/1kF`) | `pTM` (Stock -> Pallas) | `mean_pLDDT` (Stock -> Pallas) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L=200`** (`256`) | `4,103.1 ms` (`\$0.92`) | **`2,140.8 ms` (`\$0.48`)** | **`1.92x`** (`-1.96s`) | `708.6 ms` (`\$0.86`) | `~183 ms` (`~\$0.22`) | `0.5766 -> 0.5907` | `60.37 -> 60.66` |
| **`L=600`** (`640`) | `39,724.3 ms` (`\$8.94`) | **`14,897.5 ms` (`\$3.35`)** | **`2.67x`** (`-24.83s`) | `3,683.9 ms` (`\$4.49`) | `~952 ms` (`~\$1.16`) | `0.2997 -> 0.3136` | `53.49 -> 54.08` |
| **`L=1000`** (`1024`) | `126,681.3 ms` (`\$28.50`) | **`40,281.5 ms` (`\$9.06`)** | **`3.14x`** (**`-86.40s`**) | `10,277.6 ms` (`\$12.53`) | `~2,656 ms` (`~\$3.24`) | `0.2160 -> 0.2293` | `48.68 -> 47.69` |

*\*Note on H100 references: Stock OpenBind-0 H100 SXM (`\$4.39/hr`) timings are the standard `R10 S5 T200` baseline (`708.6 ms`, `3,683.9 ms`, `10,277.6 ms`). Anthropic's published 8-bit target is a `3.870x` All-7 geometric-mean speedup on H100; the per-length values above show `Stock H100 / 3.870` for rough cost/latency scale.*

---

## Standalone Fused Core-Compute Engine (`bench_core_compute_tpu.py`, All-7 `L=200..1400`)

To measure the raw TPU `v6e-1` silicon ceiling without `alphafold3`'s Python/Haiku wrapper overhead, `bench_core_compute_tpu.py` runs the full cross-block VMEM-fused OpenBind-0 core compute graph (`528` Pairformer blocks + `4,800` `DiffTok` layers + `1,200` `Atom` layers + `4` Confidence blocks, synthetic weights, `0` NaN/Inf). On `L=200`, `L=400`, `L=600`, and `L=1000`, a single `\$0.81/hr` Spot TPU `v6e-1` beats Anthropic's `3.87x` H100 `$/1k folds` target:

| Length | `1x v6e-1` Core Total (`ms`) | `v6e-1` `$/1kF` (`\$0.81/hr`) | Stock H100 `$/1kF` (`\$4.39/hr`) | Anthropic `3.87x` H100* (`$/1kF`) |
| :---: | :---: | :---: | :---: | :---: |
| **`L=200`** | **`868.6 ms`** | **`\$0.20`** | `\$0.86` | `~\$0.22` |
| **`L=400`** | **`2,557.5 ms`** | **`\$0.58`** | `\$2.25` | `~\$0.58` |
| **`L=600`** | **`5,008.3 ms`** | **`\$1.13`** | `\$4.49` | `~\$1.16` |
| **`L=800`** | **`10,208.4 ms`** | **`\$2.30`** | `\$7.91` | `~\$2.04` |
| **`L=1000`** | **`13,865.0 ms`** | **`\$3.12`** | `\$12.53` | `~\$3.24` |
| **`L=1200`** | **`24,159.4 ms`** | **`\$5.44`** | `\$18.76` | `~\$4.85` |
| **`L=1400`** | **`32,473.5 ms`** | **`\$7.31`** | `\$27.15` | `~\$7.02` |
| **All-7 Avg** | **Geomean `0.7076x` vs Stock H100** | **`\$2.87`** (`3.68x` cheaper than Stock H100) | `\$10.56` | `~\$2.73` |

Run standalone with:
```bash
python3 bench_core_compute_tpu.py
```

---

## Important TPU `v6e` (Trillium) Workarounds

1. **`libtpu` `0.10.2` `FusedSpatialMajorConvolution` Stack Overflow:**  
   Compiling `alphafold3` on TPU `v6e` with `libtpu` `0.10.2` can crash with `SIGSEGV STACK OVERFLOW` inside `xla::jellyfish::FusedSpatialMajorConvolution::EmitZeroByteCase()`. Setting the following before `import jax` fixes it cleanly (already set in `bench_openbind0_tpu.py`):
   ```bash
   export LIBTPU_INIT_ARGS="--xla_jf_conv_input_fusion=false --xla_jf_conv_output_fusion=false"
   ```
2. **OpenBind-0 `833`-Wide `DiffusionHead` Conditioning:**  
   `openbind0.int8.bin` uses a `447`-wide Evoformer `target_feat` and an `833`-wide (`384 + 449`) `DiffusionHead` `single_cond_initial_norm`. `patch_openbind0_diffusion_head(params)` pads `target_feat` by `+2` zeros strictly inside `DiffusionHead._conditioning`.

---

## Quick Start

Requires Python 3.12+, `jax[tpu]` (`0.10.2`), `google-deepmind/alphafold3`, and `openbind0.int8.bin` weights.

### 1. Run the Stock XLA vs Pallas Mosaic TPU Benchmark
```bash
python3 bench_openbind0_tpu.py \
  --weights /path/to/openbind0.int8.bin \
  --inputs-dir /path/to/bench_inputs \
  --lengths 200,600,1000 \
  --recycles 10 \
  --samples 5 \
  --out-dir /tmp/out_cifs
```

### 2. Run the Warm HTTP Folding Worker (`POST /v1/fold`)
Keeps weights resident in TPU HBM and caches compiled 128-aligned TPU executables across folds:

```bash
make install
bare-openbind0-tpu --weights /path/to/openbind0.int8.bin --port 8091

# In another terminal:
curl -s http://127.0.0.1:8091/health
curl -s http://127.0.0.1:8091/v1/fold \
  -H "Content-Type: application/json" \
  --data-binary @job_200.json | jq '{name, bucket, cold_compile, featurise_ms, infer_ms, e2e_ms, ranking_score, ptm, mean_plddt, atoms}'
```

### 3. Optional: Use with `runbare`
Once installed via `make install`, `bare-openbind0-tpu` exposes a standard loopback HTTP interface (`GET /health`, `POST /v1/fold`) that can be run and benchmarked alongside [`runbare`](https://runbare.dev) (including coordinating exclusive accelerator runs via `bared`'s `POST /v1/lease` API).

---

## License

Apache 2.0 (see [LICENSE](LICENSE)).
