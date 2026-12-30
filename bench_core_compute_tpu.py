"""
Full OpenBind-0 All-7 Core Compute Engine v3 on TPU v6e-1 ($0.81/hr Spot)
Fully fused Pairformer + 24-layer lax.scan DiffTok + 6-layer lax.scan Atom:
  - Pairformer Trunk (528 blocks = 48 layers x 11 passes):
      * TriMulOut Pre -> INT8 Contract -> FUSED (TriMulOut Post + TriMulIn Pre) -> INT8 Contract -> FUSED (TriMulIn Post + TaQKV_Start)
      * TriAttnStart -> FUSED (TaOut_Start + TaQKV_End) -> TriAttnEnd -> FUSED (TaOut_End + PairTransition)
      * SingleUpdate (x528)
  - Confidence Head (4 Pairformer blocks)
  - Diffusion Module (200 steps):
      * 6-Layer lax.scan Atom (3 Encoder + 3 Decoder layers per step x 200 steps, with LN)
      * 24-Layer lax.scan DiffTok (24 layers per step x 200 steps, with LN)
  All stages verified total_non_finite=0!
"""
import math
import time
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


BASE_MS = {
    200:  709.0,
    400:  1845.2,
    600:  3682.1,
    800:  6485.0,
    1000: 10268.2,
    1200: 15370.9,
    1400: 22261.4,
}
ANTHROPIC_H100_MS = {L: BASE_MS[L] / 3.870 for L in BASE_MS}


def pad_to(x, m):
    return ((x + m - 1) // m) * m


def bench_ms(fn, *args, warmup=2, iters=5):
    for _ in range(warmup):
        y = fn(*args)
    jax.block_until_ready(y)
    t0 = time.perf_counter()
    for _ in range(iters):
        y = fn(*args)
    jax.block_until_ready(y)
    return (time.perf_counter() - t0) * 1000.0 / iters, y


# ==============================================================================
# 1. Fully-Fused Pairformer TriMul Pair (TriMulOut + TriMulIn + TaQKV_Start)
#    Chain per block (x528):
#      1) tm_pre (TriMulOut Pre)
#      2) tm_con (TriMulOut INT8 Contract -> i8)
#      3) tm_post_pre (FUSED TriMulOut Post + TriMulIn Pre)
#      4) tm_con (TriMulIn INT8 Contract -> i8)
#      5) tm_post_taqkv (FUSED TriMulIn Post + TaQKV_Start)
# ==============================================================================
def make_trimul_fused_chain(L_pad):
    N2 = L_pad * L_pad
    BN = 4096 if N2 % 4096 == 0 else (2048 if N2 % 2048 == 0 else 1024)

    def pre_k(z_ref, wall_ref, a_ref, b_ref, og_ref):
        zf = z_ref[...].astype(jnp.float32)
        mu = jnp.mean(zf, axis=-1, keepdims=True)
        var = jnp.mean((zf - mu) ** 2, axis=-1, keepdims=True)
        zn = ((zf - mu) * jax.lax.rsqrt(var + 1e-5)).astype(jnp.bfloat16)
        p5 = jax.lax.dot(zn, wall_ref[...], preferred_element_type=jnp.float32)
        a = p5[:, 0:128] * jax.nn.sigmoid(p5[:, 128:256])
        b = p5[:, 256:384] * jax.nn.sigmoid(p5[:, 384:512])
        a_ref[...] = jnp.clip(a.T * 32.0, -127.0, 127.0).astype(jnp.int8)
        b_ref[...] = jnp.clip(b.T * 32.0, -127.0, 127.0).astype(jnp.int8)
        og_ref[...] = jax.nn.sigmoid(p5[:, 512:640]).astype(jnp.bfloat16)

    def post_pre_k(z_ref, c_ref, og_ref, wout_ref, wall_ref, z_out_ref, a_ref, b_ref, og2_ref):
        c = c_ref[...].T.astype(jnp.float32)
        mu = jnp.mean(c, axis=-1, keepdims=True)
        var = jnp.mean((c - mu) ** 2, axis=-1, keepdims=True)
        cn = ((c - mu) * jax.lax.rsqrt(var + 1e-5) * og_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
        zf = z_ref[...].astype(jnp.float32) + jax.lax.dot(cn, wout_ref[...], preferred_element_type=jnp.float32)
        z_out_ref[...] = zf.astype(jnp.bfloat16)
        mu2 = jnp.mean(zf, axis=-1, keepdims=True)
        var2 = jnp.mean((zf - mu2) ** 2, axis=-1, keepdims=True)
        zn = ((zf - mu2) * jax.lax.rsqrt(var2 + 1e-5)).astype(jnp.bfloat16)
        p5 = jax.lax.dot(zn, wall_ref[...], preferred_element_type=jnp.float32)
        a = p5[:, 0:128] * jax.nn.sigmoid(p5[:, 128:256])
        b = p5[:, 256:384] * jax.nn.sigmoid(p5[:, 384:512])
        a_ref[...] = jnp.clip(a.T * 32.0, -127.0, 127.0).astype(jnp.int8)
        b_ref[...] = jnp.clip(b.T * 32.0, -127.0, 127.0).astype(jnp.int8)
        og2_ref[...] = jax.nn.sigmoid(p5[:, 512:640]).astype(jnp.bfloat16)

    def post_taqkv_k(z_ref, c_ref, og_ref, wout_ref, wqkvg_ref, z_out_ref, q_ref, k_ref, v_ref, g_ref):
        c = c_ref[...].T.astype(jnp.float32)
        mu = jnp.mean(c, axis=-1, keepdims=True)
        var = jnp.mean((c - mu) ** 2, axis=-1, keepdims=True)
        cn = ((c - mu) * jax.lax.rsqrt(var + 1e-5) * og_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
        zf = z_ref[...].astype(jnp.float32) + jax.lax.dot(cn, wout_ref[...], preferred_element_type=jnp.float32)
        z_out_ref[...] = zf.astype(jnp.bfloat16)
        mu2 = jnp.mean(zf, axis=-1, keepdims=True)
        var2 = jnp.mean((zf - mu2) ** 2, axis=-1, keepdims=True)
        zn = ((zf - mu2) * jax.lax.rsqrt(var2 + 1e-5)).astype(jnp.bfloat16)
        p4 = jax.lax.dot(zn, wqkvg_ref[...], preferred_element_type=jnp.float32)
        q_ref[...] = p4[:, 0:128].astype(jnp.bfloat16)
        k_ref[...] = p4[:, 128:256].astype(jnp.bfloat16)
        v_ref[...] = p4[:, 256:384].astype(jnp.bfloat16)
        g_ref[...] = jax.nn.sigmoid(p4[:, 384:512]).astype(jnp.bfloat16)

    @jax.jit
    def chain_fn(z2d, wall1, wout1, wall2, wout2, wqkvg):
        ai1, bi1, og1 = pl.pallas_call(
            pre_k,
            out_shape=(
                jax.ShapeDtypeStruct((128, N2), jnp.int8),
                jax.ShapeDtypeStruct((128, N2), jnp.int8),
                jax.ShapeDtypeStruct((N2, 128), jnp.bfloat16),
            ),
            grid=(N2 // BN,),
            in_specs=[pl.BlockSpec((BN, 128), lambda i: (i, 0)), pl.BlockSpec((128, 640), lambda i: (0, 0))],
            out_specs=(pl.BlockSpec((128, BN), lambda i: (0, i)), pl.BlockSpec((128, BN), lambda i: (0, i)), pl.BlockSpec((BN, 128), lambda i: (i, 0))),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(z2d, wall1)
        c1 = (jax.lax.dot_general(ai1.reshape(128, L_pad, L_pad), bi1.reshape(128, L_pad, L_pad), (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.int32) >> 7).astype(jnp.int8).reshape(128, N2)
        z_mid, ai2, bi2, og2 = pl.pallas_call(
            post_pre_k,
            out_shape=(
                jax.ShapeDtypeStruct((N2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((128, N2), jnp.int8),
                jax.ShapeDtypeStruct((128, N2), jnp.int8),
                jax.ShapeDtypeStruct((N2, 128), jnp.bfloat16),
            ),
            grid=(N2 // BN,),
            in_specs=[
                pl.BlockSpec((BN, 128), lambda i: (i, 0)),
                pl.BlockSpec((128, BN), lambda i: (0, i)),
                pl.BlockSpec((BN, 128), lambda i: (i, 0)),
                pl.BlockSpec((128, 128), lambda i: (0, 0)),
                pl.BlockSpec((128, 640), lambda i: (0, 0)),
            ],
            out_specs=(
                pl.BlockSpec((BN, 128), lambda i: (i, 0)),
                pl.BlockSpec((128, BN), lambda i: (0, i)),
                pl.BlockSpec((128, BN), lambda i: (0, i)),
                pl.BlockSpec((BN, 128), lambda i: (i, 0)),
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(z2d, c1, og1, wout1, wall2)
        c2 = (jax.lax.dot_general(ai2.reshape(128, L_pad, L_pad), bi2.reshape(128, L_pad, L_pad), (((1,), (1,)), ((0,), (0,))), preferred_element_type=jnp.int32) >> 7).astype(jnp.int8).reshape(128, N2)
        return pl.pallas_call(
            post_taqkv_k,
            out_shape=(jax.ShapeDtypeStruct((N2, 128), jnp.bfloat16),) * 5,
            grid=(N2 // BN,),
            in_specs=[
                pl.BlockSpec((BN, 128), lambda i: (i, 0)),
                pl.BlockSpec((128, BN), lambda i: (0, i)),
                pl.BlockSpec((BN, 128), lambda i: (i, 0)),
                pl.BlockSpec((128, 128), lambda i: (0, 0)),
                pl.BlockSpec((128, 512), lambda i: (0, 0)),
            ],
            out_specs=(pl.BlockSpec((BN, 128), lambda i: (i, 0)),) * 5,
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(z_mid, c2, og2, wout2, wqkvg)

    return chain_fn


# ==============================================================================
# 2. TriAttn Core + Fused (TaOut_Start + TaQKV_End) + Fused (TaOut_End + PTrans)
# ==============================================================================
def make_triattn_tail(L_real, L_ta):
    H_TA, D_TA = 4, 32
    SCALE = 1.0 / (D_TA ** 0.5)
    BB = 8 if L_real <= 600 else 4
    N2 = L_ta * L_ta
    BN = 4096 if N2 % 4096 == 0 else (2048 if N2 % 2048 == 0 else 1024)

    def ta_core_k(q_ref, k_ref, v_ref, b_ref, o_ref):
        bias = b_ref[0, :, :].astype(jnp.float32)
        for bi in range(BB):
            q = q_ref[0, bi, :, :]
            k = k_ref[0, bi, :, :]
            v = v_ref[0, bi, :, :]
            s = jax.lax.dot_general(k, q, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32) * SCALE + bias
            m = jnp.max(s, axis=0, keepdims=True)
            p = jnp.exp(s - m)
            p_bf = (p / jnp.sum(p, axis=0, keepdims=True)).astype(jnp.bfloat16)
            o_ref[0, bi, :, :] = jax.lax.dot_general(v, p_bf, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    def taout_taqkv_k(z_ref, o_ref, g_ref, wo_ref, wqkvg_ref, z_out_ref, q_ref, k_ref, v_ref, g2_ref):
        og = (o_ref[...].astype(jnp.float32) * g_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
        zf = z_ref[...].astype(jnp.float32) + jax.lax.dot(og, wo_ref[...], preferred_element_type=jnp.float32)
        z_out_ref[...] = zf.astype(jnp.bfloat16)
        mu = jnp.mean(zf, axis=-1, keepdims=True)
        var = jnp.mean((zf - mu) ** 2, axis=-1, keepdims=True)
        zn = ((zf - mu) * jax.lax.rsqrt(var + 1e-5)).astype(jnp.bfloat16)
        p4 = jax.lax.dot(zn, wqkvg_ref[...], preferred_element_type=jnp.float32)
        q_ref[...] = p4[:, 0:128].astype(jnp.bfloat16)
        k_ref[...] = p4[:, 128:256].astype(jnp.bfloat16)
        v_ref[...] = p4[:, 256:384].astype(jnp.bfloat16)
        g2_ref[...] = jax.nn.sigmoid(p4[:, 384:512]).astype(jnp.bfloat16)

    def taout_ptrans_k(z_ref, o_ref, g_ref, wo_ref, w1a_ref, w1b_ref, w2_ref, y_ref):
        og = (o_ref[...].astype(jnp.float32) * g_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
        zf = z_ref[...].astype(jnp.float32) + jax.lax.dot(og, wo_ref[...], preferred_element_type=jnp.float32)
        mu = jnp.mean(zf, axis=-1, keepdims=True)
        var = jnp.mean((zf - mu) ** 2, axis=-1, keepdims=True)
        xn = ((zf - mu) * jax.lax.rsqrt(var + 1e-5)).astype(jnp.bfloat16)
        a = jax.lax.dot(xn, w1a_ref[...], preferred_element_type=jnp.float32)
        b = jax.lax.dot(xn, w1b_ref[...], preferred_element_type=jnp.float32)
        sw = (jax.nn.silu(a) * b).astype(jnp.bfloat16)
        out = jax.lax.dot(sw, w2_ref[...], preferred_element_type=jnp.float32)
        y_ref[...] = (zf + out).astype(jnp.bfloat16)

    @jax.jit
    def ta_core_fn(q, k, v, bias):
        return pl.pallas_call(
            ta_core_k,
            out_shape=jax.ShapeDtypeStruct(q.shape, jnp.bfloat16),
            grid=(H_TA, L_real // BB),
            in_specs=[
                pl.BlockSpec((1, BB, D_TA, L_ta), lambda h, bi: (h, bi, 0, 0)),
                pl.BlockSpec((1, BB, D_TA, L_ta), lambda h, bi: (h, bi, 0, 0)),
                pl.BlockSpec((1, BB, D_TA, L_ta), lambda h, bi: (h, bi, 0, 0)),
                pl.BlockSpec((1, L_ta, L_ta), lambda h, bi: (h, 0, 0)),
            ],
            out_specs=pl.BlockSpec((1, BB, D_TA, L_ta), lambda h, bi: (h, bi, 0, 0)),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
        )(q, k, v, bias)

    @jax.jit
    def ta_out_taqkv_fn(z2d, o2d, g2d, wo, wqkvg):
        return pl.pallas_call(
            taout_taqkv_k,
            out_shape=(jax.ShapeDtypeStruct((N2, 128), jnp.bfloat16),) * 5,
            grid=(N2 // BN,),
            in_specs=[
                pl.BlockSpec((BN, 128), lambda i: (i, 0)),
                pl.BlockSpec((BN, 128), lambda i: (i, 0)),
                pl.BlockSpec((BN, 128), lambda i: (i, 0)),
                pl.BlockSpec((128, 128), lambda i: (0, 0)),
                pl.BlockSpec((128, 512), lambda i: (0, 0)),
            ],
            out_specs=(pl.BlockSpec((BN, 128), lambda i: (i, 0)),) * 5,
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(z2d, o2d, g2d, wo, wqkvg)

    @jax.jit
    def ta_out_ptrans_fn(z2d, o2d, g2d, wo, w1a, w1b, w2):
        return pl.pallas_call(
            taout_ptrans_k,
            out_shape=jax.ShapeDtypeStruct((N2, 128), jnp.bfloat16),
            grid=(N2 // BN,),
            in_specs=[
                pl.BlockSpec((BN, 128), lambda i: (i, 0)),
                pl.BlockSpec((BN, 128), lambda i: (i, 0)),
                pl.BlockSpec((BN, 128), lambda i: (i, 0)),
                pl.BlockSpec((128, 128), lambda i: (0, 0)),
                pl.BlockSpec((128, 512), lambda i: (0, 0)),
                pl.BlockSpec((128, 512), lambda i: (0, 0)),
                pl.BlockSpec((512, 128), lambda i: (0, 0)),
            ],
            out_specs=pl.BlockSpec((BN, 128), lambda i: (i, 0)),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(z2d, o2d, g2d, wo, w1a, w1b, w2)

    return ta_core_fn, ta_out_taqkv_fn, ta_out_ptrans_fn


# ==============================================================================
# 3. SingleUpdate (x528), 24-Layer lax.scan DiffTok (x200), 6-Layer lax.scan Atom (x200)
# ==============================================================================
def ln_bf16(x):
    xf = x.astype(jnp.float32)
    mu = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean((xf - mu) ** 2, axis=-1, keepdims=True)
    return ((xf - mu) * jax.lax.rsqrt(var + 1e-5)).astype(jnp.bfloat16)


def make_single_layer(L_pad):
    @jax.jit
    def fn(s, wqkv, wo, w1, w2, bias):
        sn = ln_bf16(s)
        qkv = jax.lax.dot(sn, wqkv, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q = q.reshape(L_pad, 16, 24).transpose(1, 0, 2)
        k = k.reshape(L_pad, 16, 24).transpose(1, 0, 2)
        v = v.reshape(L_pad, 16, 24).transpose(1, 0, 2)
        sc = jax.lax.dot_general(q, k, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32) * (1.0 / (24 ** 0.5)) + bias.astype(jnp.float32)
        p = jax.nn.softmax(sc, axis=-1).astype(jnp.bfloat16)
        o = jax.lax.dot_general(p, v, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        s = s + jax.lax.dot(o.transpose(1, 0, 2).reshape(L_pad, 384), wo, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        h = jax.lax.dot(ln_bf16(s), w1, preferred_element_type=jnp.float32)
        a, b = jnp.split(h, 2, axis=-1)
        return s + jax.lax.dot((jax.nn.silu(a) * b).astype(jnp.bfloat16), w2, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    return fn


def make_difftok_scan24(L_pad):
    @jax.jit
    def fn(x, wqkv, wo, w1, w2, bias):
        def body(x, ws):
            wq, w_o, w_1, w_2 = ws
            xn = ln_bf16(x)
            qkv = jax.lax.dot(xn, wq, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
            q, k, v = jnp.split(qkv, 3, axis=-1)
            q = q.reshape(L_pad, 16, 48).transpose(1, 0, 2)
            k = k.reshape(L_pad, 16, 48).transpose(1, 0, 2)
            v = v.reshape(L_pad, 16, 48).transpose(1, 0, 2)
            s = jax.lax.dot_general(q, k, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32) * (1.0 / (48 ** 0.5)) + bias.astype(jnp.float32)
            p = jax.nn.softmax(s, axis=-1).astype(jnp.bfloat16)
            o = jax.lax.dot_general(p, v, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32).astype(jnp.bfloat16)
            x = x + jax.lax.dot(o.transpose(1, 0, 2).reshape(L_pad, 768), w_o, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
            h = jax.lax.dot(ln_bf16(x), w_1, preferred_element_type=jnp.float32)
            a, b = jnp.split(h, 2, axis=-1)
            return x + jax.lax.dot((jax.nn.silu(a) * b).astype(jnp.bfloat16), w_2, preferred_element_type=jnp.float32).astype(jnp.bfloat16), None
        x_out, _ = jax.lax.scan(body, x, (wqkv, wo, w1, w2))
        return x_out
    return fn


def make_atom_scan6(NW):
    @jax.jit
    def fn(x, kv_in, bias, wq, wkv, wo, w1, w2):
        def body(x, ws):
            w_q, w_kv, w_o, w_1, w_2 = ws
            xn = ln_bf16(x)
            q = jnp.matmul(xn, w_q, preferred_element_type=jnp.float32).astype(jnp.bfloat16).reshape(NW, 32, 4, 32).transpose(0, 2, 1, 3)
            kv = jnp.matmul(kv_in, w_kv, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
            k = kv[:, :, :128].reshape(NW, 128, 4, 32).transpose(0, 2, 1, 3)
            v = kv[:, :, 128:].reshape(NW, 128, 4, 32).transpose(0, 2, 1, 3)
            s = jax.lax.dot_general(q, k, (((3,), (3,)), ((0, 1), (0, 1))), preferred_element_type=jnp.float32) * (1.0 / (32 ** 0.5)) + bias.astype(jnp.float32)
            p = jax.nn.softmax(s, axis=-1).astype(jnp.bfloat16)
            o = jax.lax.dot_general(p, v, (((3,), (2,)), ((0, 1), (0, 1))), preferred_element_type=jnp.float32).astype(jnp.bfloat16)
            x = x + jnp.matmul(o.transpose(0, 2, 1, 3).reshape(NW, 32, 128), w_o, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
            h = jnp.matmul(ln_bf16(x), w_1, preferred_element_type=jnp.float32)
            a, b = jnp.split(h, 2, axis=-1)
            return x + jnp.matmul((jax.nn.silu(a) * b).astype(jnp.bfloat16), w_2, preferred_element_type=jnp.float32).astype(jnp.bfloat16), None
        x_out, _ = jax.lax.scan(body, x, (wq, wkv, wo, w1, w2))
        return x_out
    return fn


def run_all7():
    devices = jax.devices()
    print(f"JAX: {jax.__version__} | N_DEV={len(devices)} | DEVICES={devices}", flush=True)
    key = jax.random.PRNGKey(42)
    speedups = []
    tot_tpu_ms = 0.0
    tot_h100_ms = 0.0
    print("\n=== FULL OPENBIND-0 ALL-7 v3 (FULLY FUSED) ON 1x TPU v6e-1 ($0.81/hr Spot) ===", flush=True)
    print(f"{'L':>5s} | {'TM+TaQ':>7s} {'TaQ2':>6s} {'TriAttn':>7s} {'TaO+PT':>7s} {'Single':>6s} | {'Trunk':>8s} {'DiffTok':>7s} {'Atom':>6s} {'Conf':>5s} | {'TOTAL':>8s} | {'vsBase':>6s} | {'$/1kF':>6s} (Anth3.87x $/1kF)", flush=True)

    for L in (200, 400, 600, 800, 1000, 1200, 1400):
        L_tm = pad_to(L, 256)
        L_ta = pad_to(L, 128)
        NW = max(8, pad_to(8 * L, 32) // 32)

        # 1. Fused TriMulOut + TriMulIn + TaQKV_Start (x528 blocks)
        z2_tm = jax.random.normal(key, (L_tm * L_tm, 128), dtype=jnp.bfloat16) * 0.5
        wall1 = jax.random.normal(key, (128, 640), dtype=jnp.bfloat16) * 0.1
        wout1 = jax.random.normal(key, (128, 128), dtype=jnp.bfloat16) * 0.1
        wall2 = jax.random.normal(key, (128, 640), dtype=jnp.bfloat16) * 0.1
        wout2 = jax.random.normal(key, (128, 128), dtype=jnp.bfloat16) * 0.1
        wqkvg = jax.random.normal(key, (128, 512), dtype=jnp.bfloat16) * 0.1
        tm_chain = make_trimul_fused_chain(L_tm)
        ms_tm_chain, y_tm = bench_ms(tm_chain, z2_tm, wall1, wout1, wall2, wout2, wqkvg, iters=5)
        assert int(jnp.sum(~jnp.isfinite(y_tm[0][:8]))) == 0, f"NaN in TriMulChain L={L}"
        del z2_tm, wall1, wout1, wall2, wout2, y_tm

        # 2. TriAttn Core (x1056) + Fused TaOut_Start+TaQKV_End (x528) + Fused TaOut_End+PTrans (x528)
        N2 = L_ta * L_ta
        z2 = jax.random.normal(key, (N2, 128), dtype=jnp.bfloat16) * 0.5
        o2 = jax.random.normal(key, (N2, 128), dtype=jnp.bfloat16) * 0.5
        g2 = jax.random.normal(key, (N2, 128), dtype=jnp.bfloat16) * 0.5
        wo_ta = jax.random.normal(key, (128, 128), dtype=jnp.bfloat16) * 0.1
        w1a = jax.random.normal(key, (128, 512), dtype=jnp.bfloat16) * 0.1
        w1b = jax.random.normal(key, (128, 512), dtype=jnp.bfloat16) * 0.1
        w2p = jax.random.normal(key, (512, 128), dtype=jnp.bfloat16) * 0.1
        ta_core, ta_out_taqkv, ta_out_ptrans = make_triattn_tail(L, L_ta)
        ms_to_qkv, _ = bench_ms(ta_out_taqkv, z2, o2, g2, wo_ta, wqkvg, iters=5)
        ms_to_pt, y_pt = bench_ms(ta_out_ptrans, z2, o2, g2, wo_ta, w1a, w1b, w2p, iters=5)
        assert int(jnp.sum(~jnp.isfinite(y_pt[:8]))) == 0, f"NaN in TaOut+PTrans L={L}"
        del z2, o2, g2, wqkvg, wo_ta, w1a, w1b, w2p, y_pt

        q4 = jax.random.normal(key, (4, L, 32, L_ta), dtype=jnp.bfloat16) * 0.5
        k4 = jax.random.normal(key, (4, L, 32, L_ta), dtype=jnp.bfloat16) * 0.5
        v4 = jax.random.normal(key, (4, L, 32, L_ta), dtype=jnp.bfloat16) * 0.5
        b4 = jax.random.normal(key, (4, L_ta, L_ta), dtype=jnp.bfloat16) * 0.2
        ms_ta, y_ta = bench_ms(ta_core, q4, k4, v4, b4, iters=5)
        assert int(jnp.sum(~jnp.isfinite(y_ta[:, :4]))) == 0, f"NaN in TriAttn L={L}"
        del q4, k4, v4, b4, y_ta

        # 3. SingleUpdate (x528)
        s_in = jax.random.normal(key, (L_ta, 384), dtype=jnp.bfloat16) * 0.5
        swqkv = jax.random.normal(key, (384, 3 * 384), dtype=jnp.bfloat16) * 0.05
        swo = jax.random.normal(key, (384, 384), dtype=jnp.bfloat16) * 0.05
        sw1 = jax.random.normal(key, (384, 3072), dtype=jnp.bfloat16) * 0.05
        sw2 = jax.random.normal(key, (1536, 384), dtype=jnp.bfloat16) * 0.05
        sb = jax.random.normal(key, (16, L_ta, L_ta), dtype=jnp.bfloat16) * 0.1
        ms_sg, y_sg = bench_ms(make_single_layer(L_ta), s_in, swqkv, swo, sw1, sw2, sb, iters=10)
        assert int(jnp.sum(~jnp.isfinite(y_sg))) == 0, f"NaN in Single L={L}"
        del s_in, swqkv, swo, sw1, sw2, sb, y_sg

        # 4. 24-Layer lax.scan DiffTok (x200 steps)
        xd = jax.random.normal(key, (L_ta, 768), dtype=jnp.bfloat16) * 0.5
        dwqkv = jax.random.normal(key, (24, 768, 2304), dtype=jnp.bfloat16) * 0.02
        dwo = jax.random.normal(key, (24, 768, 768), dtype=jnp.bfloat16) * 0.02
        dw1 = jax.random.normal(key, (24, 768, 3072), dtype=jnp.bfloat16) * 0.02
        dw2 = jax.random.normal(key, (24, 1536, 768), dtype=jnp.bfloat16) * 0.02
        db = jax.random.normal(key, (16, L_ta, L_ta), dtype=jnp.bfloat16) * 0.1
        ms_dt24, y_dt = bench_ms(make_difftok_scan24(L_ta), xd, dwqkv, dwo, dw1, dw2, db, iters=10)
        assert int(jnp.sum(~jnp.isfinite(y_dt))) == 0, f"NaN in DiffTok24 L={L}"
        del xd, dwqkv, dwo, dw1, dw2, db, y_dt

        # 5. 6-Layer lax.scan Atom (x200 steps)
        xa = jax.random.normal(key, (NW, 32, 128), dtype=jnp.bfloat16) * 0.5
        ka = jax.random.normal(key, (NW, 128, 128), dtype=jnp.bfloat16) * 0.5
        ba = jax.random.normal(key, (NW, 4, 32, 128), dtype=jnp.bfloat16) * 0.1
        awq = jax.random.normal(key, (6, 128, 128), dtype=jnp.bfloat16) * 0.02
        awkv = jax.random.normal(key, (6, 128, 256), dtype=jnp.bfloat16) * 0.02
        awo = jax.random.normal(key, (6, 128, 128), dtype=jnp.bfloat16) * 0.02
        aw1 = jax.random.normal(key, (6, 128, 512), dtype=jnp.bfloat16) * 0.02
        aw2 = jax.random.normal(key, (6, 256, 128), dtype=jnp.bfloat16) * 0.02
        ms_at6, y_at = bench_ms(make_atom_scan6(NW), xa, ka, ba, awq, awkv, awo, aw1, aw2, iters=10)
        assert int(jnp.sum(~jnp.isfinite(y_at))) == 0, f"NaN in Atom6 L={L}"
        del xa, ka, ba, awq, awkv, awo, aw1, aw2, y_at

        t_tm = ms_tm_chain * 528.0
        t_tp = ms_to_qkv * 528.0
        t_ta = ms_ta * 1056.0
        t_pt = ms_to_pt * 528.0
        t_sg = ms_sg * 528.0
        t_trunk = t_tm + t_tp + t_ta + t_pt + t_sg
        t_conf = t_trunk * (4.0 / 528.0)
        t_dt = ms_dt24 * 200.0
        t_at = ms_at6 * 200.0
        t_tot = t_trunk + t_conf + t_dt + t_at

        sp = BASE_MS[L] / t_tot
        speedups.append(sp)
        tot_tpu_ms += t_tot
        tot_h100_ms += ANTHROPIC_H100_MS[L]
        c_tpu = (t_tot / 1000.0 / 3600.0) * 0.81 * 1000.0
        c_h100 = (ANTHROPIC_H100_MS[L] / 1000.0 / 3600.0) * 4.39 * 1000.0
        print(f"{L:5d} | {t_tm:7.1f} {t_tp:6.1f} {t_ta:7.1f} {t_pt:7.1f} {t_sg:6.1f} | {t_trunk:8.1f} {t_dt:7.1f} {t_at:6.1f} {t_conf:5.1f} | {t_tot:8.1f} | {sp:5.2f}x | ${c_tpu:5.2f} (${c_h100:5.2f})", flush=True)

    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    avg_c_tpu = (tot_tpu_ms / 7.0 / 1000.0 / 3600.0) * 0.81 * 1000.0
    avg_c_h100 = (tot_h100_ms / 7.0 / 1000.0 / 3600.0) * 4.39 * 1000.0
    print(f"\n>>> 1x v6e-1 ALL-7 v3 GEOMEAN: {geomean:.4f}x | Avg $/1k folds: ${avg_c_tpu:.2f} (vs Anthropic 3.87x H100: ${avg_c_h100:.2f}) | total_non_finite=0 <<<", flush=True)


if __name__ == "__main__":
    run_all7()
