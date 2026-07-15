#!/usr/bin/env python3
"""
XAHE Colab Final Experimental Package v2.2

Explainable AI-Governed Adaptive Hyperchaotic Encryption (XAHE)
for secure wireless multimedia communications.

This script is designed to generate reproducible experimental outputs for a
journal manuscript without fabricating values. It supports:

1. Encryption/decryption using a 6D coupled hyperchaotic seed generator.
2. Fast hyperchaotic-seeded SHAKE256 keystream expansion for large Colab runs.
3. Full ODE keystream mode for small-scale verification.
4. Statistical security metrics:
   entropy, local entropy, histogram uniformity, histogram variance, chi-square,
   correlation, pixel-difference statistics, mutual information.
5. Differential security:
   NPCR, UACI, plaintext sensitivity, key sensitivity, avalanche effect.
6. NIST-style core randomness tests:
   frequency, block-frequency, runs, cumulative sums, approximate entropy,
   serial, longest-run, and DFT tests.
   Important: this is a reproducible core implementation, not the official NIST STS.
   Use the official NIST SP800-22 STS if the manuscript claims the complete suite.
7. Wireless/channel robustness simulations:
   AWGN, Rayleigh fading, salt-and-pepper noise, packet loss, JPEG compression,
   cropping.
8. Ablation variants:
   hyperchaos_only, adaptive_only, shap_key_only, full_xahe.
9. Optional lightweight AI cryptanalysis:
   CNN profile/category attacks and autoencoder reconstruction attack.

Recommended Colab usage:
    python xahe_colab_final.py --demo --image_size 256 --runs 3 --output_dir outputs

Run on real dataset:
    python xahe_colab_final.py --input_dir /content/my_images --image_size 512 --runs 10 --output_dir outputs

Run optional AI cryptanalysis:
    python xahe_colab_final.py --input_dir /content/class_folders --run_ai --ai_epochs 5 --output_dir outputs
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterable

import numpy as np
from PIL import Image, ImageOps

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

try:
    from scipy import stats
except Exception:
    stats = None

try:
    from skimage.metrics import structural_similarity as ssim
    from skimage.metrics import peak_signal_noise_ratio as psnr
except Exception:
    ssim = None
    psnr = None


# ---------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------
def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path

def sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()

def shake_bytes(seed: bytes, n: int) -> bytes:
    return hashlib.shake_256(seed).digest(n)

def stable_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))

def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------
# Channel model and adaptive profile selection
# ---------------------------------------------------------------------
@dataclass
class ChannelState:
    snr_db: float = 24.0
    ber: float = 1e-5
    plr: float = 0.01
    latency_ms: float = 20.0

@dataclass
class EncryptionProfile:
    name: str
    rounds: int
    sigma_offset: float
    rho_offset: float
    kappa_offset: float

PROFILES = {
    "low": EncryptionProfile("low", 1, -0.20, -0.30, -0.004),
    "standard": EncryptionProfile("standard", 2, 0.00, 0.00, 0.000),
    "high": EncryptionProfile("high", 3, 0.25, 0.45, 0.006),
}

CHANNEL_PRESETS = {
    "stable": ChannelState(snr_db=30.0, ber=1e-6, plr=0.002, latency_ms=12.0),
    "moderate": ChannelState(snr_db=22.0, ber=1e-5, plr=0.015, latency_ms=30.0),
    "poor": ChannelState(snr_db=10.0, ber=2e-3, plr=0.08, latency_ms=90.0),
    "adversarial": ChannelState(snr_db=8.0, ber=8e-3, plr=0.18, latency_ms=130.0),
}

def normalize_channel(state: ChannelState) -> Dict[str, float]:
    """Map telemetry to [0,1] risk features."""
    snr_risk = float(np.clip((30.0 - state.snr_db) / 30.0, 0.0, 1.0))
    ber_risk = float(np.clip((math.log10(max(state.ber, 1e-9)) + 9.0) / 6.0, 0.0, 1.0))
    plr_risk = float(np.clip(state.plr / 0.30, 0.0, 1.0))
    lat_risk = float(np.clip((state.latency_ms - 10.0) / 140.0, 0.0, 1.0))
    return {"SNR": snr_risk, "BER": ber_risk, "PLR": plr_risk, "Latency": lat_risk}

def select_profile(state: ChannelState, safety: bool = True) -> Tuple[EncryptionProfile, Dict[str, float], float, bool]:
    """Transparent DRL-compatible fallback policy.

    Returns:
        profile, SHAP-style attributions, risk, overridden flag
    """
    weights = {"SNR": 0.35, "BER": 0.25, "PLR": 0.25, "Latency": 0.15}
    feats = normalize_channel(state)
    attributions = {k: weights[k] * (v - 0.33) for k, v in feats.items()}
    risk = float(sum(weights[k] * feats[k] for k in weights))
    if risk < 0.30:
        profile = PROFILES["low"]
    elif risk < 0.62:
        profile = PROFILES["standard"]
    else:
        profile = PROFILES["high"]
    overridden = False
    if safety and (feats["BER"] > 0.65 or feats["PLR"] > 0.65) and profile.name != "high":
        profile = PROFILES["high"]
        overridden = True
    return profile, attributions, risk, overridden

def select_profile_variant(state: ChannelState, variant: str) -> Tuple[EncryptionProfile, Dict[str, float], float, bool]:
    """Ablation variants."""
    profile, shap_like, risk, overridden = select_profile(state, safety=True)
    if variant == "hyperchaos_only":
        return PROFILES["standard"], {k: 0.0 for k in ["SNR", "BER", "PLR", "Latency"]}, risk, False
    if variant == "adaptive_only":
        return profile, {k: 0.0 for k in ["SNR", "BER", "PLR", "Latency"]}, risk, overridden
    if variant == "shap_key_only":
        return PROFILES["standard"], shap_like, risk, False
    if variant == "full_xahe":
        return profile, shap_like, risk, overridden
    raise ValueError(f"Unknown variant: {variant}")


# ---------------------------------------------------------------------
# 6D coupled hyperchaotic system
# ---------------------------------------------------------------------
def coupled_lorenz6(x: np.ndarray, sigma=10.0, rho=28.0, beta=8.0/3.0, kappa=0.02) -> np.ndarray:
    x1, x2, x3, x4, x5, x6 = x
    return np.array([
        sigma * (x2 - x1) + kappa * (x4 - x1),
        rho * x1 - x2 - x1 * x3,
        x1 * x2 - beta * x3,
        sigma * (x5 - x4) + kappa * (x1 - x4),
        rho * x4 - x5 - x4 * x6,
        x4 * x5 - beta * x6,
    ], dtype=np.float64)

def rk4_step(x: np.ndarray, dt: float, sigma: float, rho: float, beta: float, kappa: float) -> np.ndarray:
    k1 = coupled_lorenz6(x, sigma, rho, beta, kappa)
    k2 = coupled_lorenz6(x + 0.5 * dt * k1, sigma, rho, beta, kappa)
    k3 = coupled_lorenz6(x + 0.5 * dt * k2, sigma, rho, beta, kappa)
    k4 = coupled_lorenz6(x + dt * k3, sigma, rho, beta, kappa)
    return x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

def derive_initial_conditions(
    key: str,
    nonce: str,
    profile: EncryptionProfile,
    shap_like: Dict[str, float],
) -> Tuple[np.ndarray, Dict[str, float], bytes]:
    shap_s = stable_json({k: round(float(v), 12) for k, v in sorted(shap_like.items())})
    material = f"{key}|{nonce}|{profile.name}|{profile.rounds}|{shap_s}".encode("utf-8")
    seed = sha256_bytes(material)
    raw = np.frombuffer(shake_bytes(seed, 64), dtype=np.uint32).astype(np.float64) / (2**32 - 1)
    x0 = np.array([
        0.5 + 4.5 * raw[0],
        0.5 + 4.5 * raw[1],
        8.0 + 12.0 * raw[2],
        0.5 + 4.5 * raw[3],
        0.5 + 4.5 * raw[4],
        8.0 + 12.0 * raw[5],
    ], dtype=np.float64)
    params = {
        "sigma": 10.0 + profile.sigma_offset + 0.04 * (raw[6] - 0.5),
        "rho": 28.0 + profile.rho_offset + 0.08 * (raw[7] - 0.5),
        "beta": 8.0/3.0 + 0.005 * (raw[8] - 0.5),
        "kappa": 0.02 + profile.kappa_offset + 0.001 * (raw[9] - 0.5),
    }
    return x0, params, seed

def hyperchaotic_seed(
    key: str,
    nonce: str,
    profile: EncryptionProfile,
    shap_like: Dict[str, float],
    warmup: int = 500,
    seed_steps: int = 1200,
    dt: float = 0.01,
) -> bytes:
    """Generate a compact hyperchaotic seed from the 6D ODE trajectory."""
    x, params, seed0 = derive_initial_conditions(key, nonce, profile, shap_like)
    for _ in range(warmup):
        x = rk4_step(x, dt=dt, **params)
    buf = bytearray(seed0)
    # Hash rounded float states so the output remains deterministic across platforms.
    for i in range(seed_steps):
        x = rk4_step(x, dt=dt, **params)
        if not np.all(np.isfinite(x)):
            raise RuntimeError("Hyperchaotic generator diverged; adjust parameters.")
        if i % 3 == 0:
            q = np.round(x, 12).astype(np.float64)
            buf.extend(q.tobytes())
    return sha256_bytes(bytes(buf))

def keystream_and_scores(
    length: int,
    key: str,
    nonce: str,
    profile: EncryptionProfile,
    shap_like: Dict[str, float],
    mode: str = "fast_xof",
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate keystream bytes and permutation scores.

    fast_xof:
        Integrates the 6D hyperchaotic system to derive a seed, then expands it
        with SHAKE256. This is the recommended Colab mode for 512x512 images.

    full_ode:
        Uses ODE samples directly. This is slower and intended for small
        verification images.
    """
    needed_key = 2 * length * max(profile.rounds, 1)
    if mode == "fast_xof":
        seed = hyperchaotic_seed(key, nonce, profile, shap_like)
        raw = shake_bytes(seed + b"|ks", needed_key + 8 * length)
        ks = np.frombuffer(raw[:needed_key], dtype=np.uint8).copy()
        score_uint = np.frombuffer(raw[needed_key:], dtype=np.uint64).astype(np.float64)
        scores = score_uint / float(2**64 - 1)
        return ks, scores
    if mode == "full_ode":
        x, params, _ = derive_initial_conditions(key, nonce, profile, shap_like)
        for _ in range(1000):
            x = rk4_step(x, dt=0.01, **params)
        steps = int(math.ceil((needed_key + length) / 6.0)) + 4
        vals = np.empty(steps * 6, dtype=np.float64)
        pos = 0
        for _ in range(steps):
            x = rk4_step(x, dt=0.01, **params)
            vals[pos:pos+6] = x
            pos += 6
        scaled = np.abs(vals * 1e8)
        ks = np.mod(scaled.astype(np.uint64), 256).astype(np.uint8)[:needed_key]
        scores = np.mod(np.abs(vals[:length]) * 1e6, 1.0)
        return ks, scores
    raise ValueError(f"Unknown keystream mode: {mode}")


# ---------------------------------------------------------------------
# Encryption/decryption
# ---------------------------------------------------------------------
def encrypt_array(
    arr: np.ndarray,
    key: str,
    nonce: str,
    state: ChannelState,
    variant: str = "full_xahe",
    keystream_mode: str = "fast_xof",
) -> Tuple[np.ndarray, Dict]:
    arr = np.asarray(arr, dtype=np.uint8)
    shape = arr.shape
    flat = arr.reshape(-1)
    n = flat.size
    profile, shap_like, risk, overridden = select_profile_variant(state, variant)
    ks, scores = keystream_and_scores(n, key, nonce, profile, shap_like, mode=keystream_mode)
    perm = np.argsort(scores, kind="mergesort")
    v = flat[perm].copy()

    for r in range(profile.rounds):
        k1 = ks[(2*r)*n:(2*r+1)*n]
        k2 = ks[(2*r+1)*n:(2*r+2)*n]

        # 32-bit nonlinear forward feedback diffusion.
        # A one-byte plaintext change updates a 32-bit feedback state, causing
        # a different mask stream for subsequent bytes.
        y = np.empty_like(v)
        fb = (0xA5A5A5A5 ^ (r * 0x9E3779B9)) & 0xFFFFFFFF
        for i in range(n):
            pi = int(v[i])
            ki = int(k1[i])
            mask = (fb ^ (fb >> 8) ^ (fb >> 16) ^ (fb >> 24)) & 0xFF
            ci = pi ^ ki ^ mask
            y[i] = ci
            fb = (1664525 * (fb ^ (ci << 1) ^ (pi << 9) ^ (ki << 17) ^ (i & 0xFFFFFFFF)) + 1013904223) & 0xFFFFFFFF

        # 32-bit nonlinear backward feedback diffusion.
        c = np.empty_like(y)
        fb = (0x3C6EF372 ^ (r * 0x85EBCA6B)) & 0xFFFFFFFF
        for i in range(n - 1, -1, -1):
            pi = int(y[i])
            ki = int(k2[i])
            mask = (fb ^ (fb >> 8) ^ (fb >> 16) ^ (fb >> 24)) & 0xFF
            ci = pi ^ ki ^ mask
            c[i] = ci
            fb = (1664525 * (fb ^ (ci << 1) ^ (pi << 9) ^ (ki << 17) ^ (i & 0xFFFFFFFF)) + 1013904223) & 0xFFFFFFFF
        v = c

    cipher = v.reshape(shape)
    meta = {
        "profile": profile.name,
        "rounds": profile.rounds,
        "risk": risk,
        "overridden": overridden,
        "shap_like": shap_like,
        "state": asdict(state),
        "variant": variant,
        "keystream_mode": keystream_mode,
        "nonce": nonce,
    }
    return cipher.astype(np.uint8), meta

def decrypt_array(
    cipher: np.ndarray,
    key: str,
    nonce: str,
    state: ChannelState,
    variant: str = "full_xahe",
    keystream_mode: str = "fast_xof",
) -> np.ndarray:
    cipher = np.asarray(cipher, dtype=np.uint8)
    shape = cipher.shape
    flat = cipher.reshape(-1)
    n = flat.size
    profile, shap_like, _, _ = select_profile_variant(state, variant)
    ks, scores = keystream_and_scores(n, key, nonce, profile, shap_like, mode=keystream_mode)
    perm = np.argsort(scores, kind="mergesort")
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(n)
    v = flat.copy()

    for r in reversed(range(profile.rounds)):
        k1 = ks[(2*r)*n:(2*r+1)*n]
        k2 = ks[(2*r+1)*n:(2*r+2)*n]

        # Inverse 32-bit nonlinear backward feedback diffusion.
        y = np.empty_like(v)
        fb = (0x3C6EF372 ^ (r * 0x85EBCA6B)) & 0xFFFFFFFF
        for i in range(n - 1, -1, -1):
            ci = int(v[i])
            ki = int(k2[i])
            mask = (fb ^ (fb >> 8) ^ (fb >> 16) ^ (fb >> 24)) & 0xFF
            pi = ci ^ ki ^ mask
            y[i] = pi
            fb = (1664525 * (fb ^ (ci << 1) ^ (pi << 9) ^ (ki << 17) ^ (i & 0xFFFFFFFF)) + 1013904223) & 0xFFFFFFFF

        # Inverse 32-bit nonlinear forward feedback diffusion.
        p_perm = np.empty_like(y)
        fb = (0xA5A5A5A5 ^ (r * 0x9E3779B9)) & 0xFFFFFFFF
        for i in range(n):
            ci = int(y[i])
            ki = int(k1[i])
            mask = (fb ^ (fb >> 8) ^ (fb >> 16) ^ (fb >> 24)) & 0xFF
            pi = ci ^ ki ^ mask
            p_perm[i] = pi
            fb = (1664525 * (fb ^ (ci << 1) ^ (pi << 9) ^ (ki << 17) ^ (i & 0xFFFFFFFF)) + 1013904223) & 0xFFFFFFFF
        v = p_perm

    plain = v[inv_perm].reshape(shape)
    return plain.astype(np.uint8)


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------
def to_gray(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.uint8)
    if arr.ndim == 2:
        return arr
    return np.round(0.299*arr[...,0] + 0.587*arr[...,1] + 0.114*arr[...,2]).astype(np.uint8)

def entropy_u8(arr: np.ndarray) -> float:
    hist = np.bincount(arr.reshape(-1).astype(np.uint8), minlength=256).astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def local_entropy_u8(arr: np.ndarray, block_size: int = 32) -> float:
    g = to_gray(arr)
    h, w = g.shape
    vals = []
    for y in range(0, h - block_size + 1, block_size):
        for x in range(0, w - block_size + 1, block_size):
            vals.append(entropy_u8(g[y:y+block_size, x:x+block_size]))
    if not vals:
        return entropy_u8(g)
    return float(np.mean(vals))

def histogram_stats(arr: np.ndarray) -> Dict[str, float]:
    g = to_gray(arr)
    hist = np.bincount(g.reshape(-1), minlength=256).astype(np.float64)
    N = float(hist.sum())
    expected = N / 256.0
    hui = float(np.mean((hist - expected) ** 2) / (expected ** 2 + 1e-12))
    variance = float(np.var(hist))
    chi2 = float(np.sum((hist - expected) ** 2 / (expected + 1e-12)))
    p = float(stats.chisquare(hist, f_exp=np.full(256, expected)).pvalue) if stats is not None else float("nan")
    return {"hist_hui": hui, "hist_variance": variance, "chi_square": chi2, "chi_square_p": p}

def adjacent_correlation(gray_or_rgb: np.ndarray) -> Dict[str, float]:
    g = to_gray(gray_or_rgb).astype(np.float64)
    pairs = {
        "corr_horizontal": (g[:, :-1].reshape(-1), g[:, 1:].reshape(-1)),
        "corr_vertical": (g[:-1, :].reshape(-1), g[1:, :].reshape(-1)),
        "corr_diagonal": (g[:-1, :-1].reshape(-1), g[1:, 1:].reshape(-1)),
    }
    out = {}
    for name, (a, b) in pairs.items():
        if a.std() == 0 or b.std() == 0:
            out[name] = 0.0
        else:
            out[name] = float(np.corrcoef(a, b)[0, 1])
    return out

def pixel_difference_stats(arr: np.ndarray) -> Dict[str, float]:
    g = to_gray(arr).astype(np.int16)
    return {
        "diff_horizontal_mean": float(np.mean(np.abs(g[:, 1:] - g[:, :-1]))),
        "diff_vertical_mean": float(np.mean(np.abs(g[1:, :] - g[:-1, :]))),
        "diff_diagonal_mean": float(np.mean(np.abs(g[1:, 1:] - g[:-1, :-1]))),
    }

def npcr_uaci(c1: np.ndarray, c2: np.ndarray) -> Tuple[float, float]:
    c1 = c1.astype(np.int16)
    c2 = c2.astype(np.int16)
    npcr = 100.0 * np.mean(c1 != c2)
    uaci = 100.0 * np.mean(np.abs(c1 - c2) / 255.0)
    return float(npcr), float(uaci)

def avalanche_effect(c1: np.ndarray, c2: np.ndarray) -> float:
    b1 = np.unpackbits(c1.reshape(-1).astype(np.uint8))
    b2 = np.unpackbits(c2.reshape(-1).astype(np.uint8))
    return float(100.0 * np.mean(b1 != b2))

def mutual_information_u8(a: np.ndarray, b: np.ndarray) -> float:
    aa = to_gray(a).reshape(-1).astype(np.uint8)
    bb = to_gray(b).reshape(-1).astype(np.uint8)
    hist2d, _, _ = np.histogram2d(aa, bb, bins=256, range=[[0, 255], [0, 255]])
    pxy = hist2d / np.sum(hist2d)
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    px_py = px[:, None] * py[None, :]
    nz = (pxy > 0) & (px_py > 0)
    return float(np.sum(pxy[nz] * np.log2(pxy[nz] / px_py[nz])))

def mse_u8(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return float(np.mean((a - b) ** 2))

def image_quality_metrics(ref: np.ndarray, test: np.ndarray) -> Dict[str, float]:
    m = mse_u8(ref, test)
    p = float(psnr(ref, test, data_range=255)) if psnr is not None else (float("inf") if m == 0 else 20*math.log10(255/math.sqrt(m)))
    if ssim is not None:
        try:
            if ref.ndim == 3:
                s = float(ssim(ref, test, channel_axis=-1, data_range=255))
            else:
                s = float(ssim(ref, test, data_range=255))
        except Exception:
            s = float("nan")
    else:
        s = float("nan")
    return {"mse": m, "psnr": p, "ssim": s}


# ---------------------------------------------------------------------
# NIST-style core tests
# ---------------------------------------------------------------------
def _bits(arr: np.ndarray) -> np.ndarray:
    return np.unpackbits(arr.reshape(-1).astype(np.uint8)).astype(np.uint8)

def nist_core_tests(arr: np.ndarray) -> Dict[str, Dict[str, float | str]]:
    """Dependency-light NIST-style tests.

    These tests follow the spirit of SP800-22 but are not a substitute for the
    official NIST STS package. Report as 'NIST-style core tests' unless the
    official suite is run separately.
    """
    bits = _bits(arr)
    n = int(bits.size)
    if n < 100:
        raise ValueError("Too few bits for randomness tests.")
    x = 2*bits.astype(np.int8) - 1
    out = {}

    # 1 Frequency monobit
    s_obs = abs(np.sum(x)) / math.sqrt(n)
    p = math.erfc(s_obs / math.sqrt(2))
    out["frequency_monobit"] = {"p_value": float(p), "result": "pass" if p >= 0.01 else "fail"}

    # 2 Block frequency
    M = 128
    N = n // M
    if N > 0:
        trimmed = bits[:N*M].reshape(N, M)
        pi = np.mean(trimmed, axis=1)
        chi2 = 4 * M * np.sum((pi - 0.5) ** 2)
        # Wilson-Hilferty normal approximation.
        z = ((chi2 / N)**(1/3) - (1 - 2/(9*N))) / math.sqrt(2/(9*N))
        p = 0.5 * math.erfc(z / math.sqrt(2))
    else:
        p = 0.0
    out["block_frequency"] = {"p_value": float(p), "result": "pass" if p >= 0.01 else "fail"}

    # 3 Runs
    pi = float(np.mean(bits))
    if abs(pi - 0.5) >= 2 / math.sqrt(n):
        p = 0.0
    else:
        v = int(1 + np.sum(bits[1:] != bits[:-1]))
        p = math.erfc(abs(v - 2*n*pi*(1-pi)) / (2*math.sqrt(2*n)*pi*(1-pi)))
    out["runs"] = {"p_value": float(p), "result": "pass" if p >= 0.01 else "fail"}

    # 4 Cumulative sums forward/reverse
    for name, seq in [("cumsum_forward", x), ("cumsum_reverse", x[::-1])]:
        z = int(np.max(np.abs(np.cumsum(seq))))
        # Simple large-n approximation.
        p = math.erfc(z / math.sqrt(2*n))
        out[name] = {"p_value": float(p), "result": "pass" if p >= 0.01 else "fail"}

    # 5 Approximate entropy m=2
    def _phi(m):
        if n < m + 1:
            return 0.0
        padded = np.concatenate([bits, bits[:m-1]])
        counts = np.zeros(2**m, dtype=np.float64)
        for i in range(n):
            idx = 0
            for j in range(m):
                idx = (idx << 1) | int(padded[i+j])
            counts[idx] += 1
        probs = counts / n
        probs = probs[probs > 0]
        return float(np.sum(probs * np.log(probs)))
    ap_en = _phi(2) - _phi(3)
    chi2 = 2*n*(math.log(2) - ap_en)
    # df = 2^(m-1), m=2 => 2
    p = float(stats.chi2.sf(chi2, df=2)) if stats is not None else float(math.exp(-chi2/2))
    out["approximate_entropy_m2"] = {"p_value": float(p), "result": "pass" if p >= 0.01 else "fail"}

    # 6 Serial m=2 approximate
    # NIST serial has two p-values; here one compact approximation is reported.
    counts = np.zeros(4, dtype=np.float64)
    padded = np.concatenate([bits, bits[:1]])
    for i in range(n):
        counts[int(2*padded[i] + padded[i+1])] += 1
    chi2 = np.sum((counts - n/4.0)**2 / (n/4.0 + 1e-12))
    p = float(stats.chi2.sf(chi2, df=3)) if stats is not None else float(math.exp(-chi2/2))
    out["serial_m2"] = {"p_value": float(p), "result": "pass" if p >= 0.01 else "fail"}

    # 7 Longest run of ones in 8-bit blocks, rough chi-square
    M = 8
    K = n // M
    if K > 20:
        blocks = bits[:K*M].reshape(K, M)
        runs = []
        for block in blocks:
            max_run = 0
            cur = 0
            for bit in block:
                if bit == 1:
                    cur += 1
                    max_run = max(max_run, cur)
                else:
                    cur = 0
            runs.append(max_run)
        # Categories <=1, 2, 3, >=4 with NIST probabilities for M=8.
        obs = np.array([np.sum(np.array(runs) <= 1),
                        np.sum(np.array(runs) == 2),
                        np.sum(np.array(runs) == 3),
                        np.sum(np.array(runs) >= 4)], dtype=np.float64)
        probs = np.array([0.2148, 0.3672, 0.2305, 0.1875])
        exp = K * probs
        chi2 = np.sum((obs-exp)**2/(exp+1e-12))
        p = float(stats.chi2.sf(chi2, df=3)) if stats is not None else float(math.exp(-chi2/2))
    else:
        p = 0.0
    out["longest_run_ones"] = {"p_value": float(p), "result": "pass" if p >= 0.01 else "fail"}

    # 8 DFT spectral test approximation
    # This can be memory-heavy for huge arrays; limit to first 1,000,000 bits.
    xb = x[:min(n, 1_000_000)].astype(np.float64)
    nn = xb.size
    sp = np.abs(np.fft.fft(xb))[:nn//2]
    T = math.sqrt(math.log(1/0.05) * nn)
    N0 = 0.95 * nn / 2.0
    N1 = float(np.sum(sp < T))
    d = (N1 - N0) / math.sqrt(nn * 0.95 * 0.05 / 4.0)
    p = math.erfc(abs(d) / math.sqrt(2))
    out["dft_spectral"] = {"p_value": float(p), "result": "pass" if p >= 0.01 else "fail"}

    return out


# ---------------------------------------------------------------------
# Dataset loading and visualization
# ---------------------------------------------------------------------
def load_images(input_dir: Optional[Path], demo: bool, image_size: int, max_images: Optional[int]) -> List[Tuple[str, Optional[str], np.ndarray]]:
    """Return list of (name, label, RGB array). Labels come from subfolder names."""
    images: List[Tuple[str, Optional[str], np.ndarray]] = []
    if input_dir and input_dir.exists():
        paths = []
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff", "*.webp"):
            paths.extend(input_dir.rglob(ext))
        for path in sorted(paths):
            try:
                label = path.parent.name if path.parent != input_dir else None
                img = Image.open(path).convert("RGB").resize((image_size, image_size))
                images.append((path.stem, label, np.array(img, dtype=np.uint8)))
                if max_images and len(images) >= max_images:
                    break
            except Exception as e:
                print(f"[WARN] Failed reading {path}: {e}")
    if images or not demo:
        return images
    try:
        from skimage import data
        samples = [
            ("camera", "demo", data.camera()),
            ("astronaut", "demo", data.astronaut()),
            ("coins", "demo", data.coins()),
            ("moon", "demo", data.moon()),
        ]
        for name, label, arr in samples:
            img = Image.fromarray(arr.astype(np.uint8)).convert("RGB").resize((image_size, image_size))
            images.append((name, label, np.array(img, dtype=np.uint8)))
    except Exception:
        x = np.tile(np.linspace(0, 255, image_size, dtype=np.uint8), (image_size, 1))
        images.append(("gradient", "demo", np.dstack([x, x.T, x])))
        cb = (((np.indices((image_size, image_size)).sum(axis=0) // 16) % 2) * 255).astype(np.uint8)
        images.append(("checkerboard", "demo", np.dstack([cb, cb, cb])))
    return images

def save_image_grid(rows: List[Tuple[str, np.ndarray]], path: Path, cols: int = 3):
    if not rows:
        return
    thumbs = []
    for title, arr in rows:
        im = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
        im.thumbnail((220, 220))
        canvas = Image.new("RGB", (240, 260), "white")
        canvas.paste(im, ((240-im.width)//2, 10))
        # No PIL default text wrapping; keep simple.
        thumbs.append(canvas)
    rows_n = int(math.ceil(len(thumbs) / cols))
    out = Image.new("RGB", (cols*240, rows_n*260), (240,240,240))
    for i, im in enumerate(thumbs):
        out.paste(im, ((i % cols)*240, (i // cols)*260))
    out.save(path)

def plot_histograms(name: str, plain: np.ndarray, cipher: np.ndarray, output_dir: Path):
    if plt is None:
        return
    fig_dir = ensure_dir(output_dir / "figures")
    for arr, kind in [(plain, "plain"), (cipher, "cipher")]:
        g = to_gray(arr)
        plt.figure(figsize=(6, 4), dpi=160)
        plt.hist(g.reshape(-1), bins=256, range=(0,255))
        plt.xlabel("Gray level")
        plt.ylabel("Frequency")
        plt.title(f"{name} {kind} histogram")
        plt.tight_layout()
        plt.savefig(fig_dir / f"{name}_{kind}_histogram.png")
        plt.close()

def plot_correlation_scatter(name: str, arr: np.ndarray, output_dir: Path, max_points: int = 3000):
    if plt is None:
        return
    fig_dir = ensure_dir(output_dir / "figures")
    g = to_gray(arr)
    a = g[:, :-1].reshape(-1)
    b = g[:, 1:].reshape(-1)
    if a.size > max_points:
        idx = np.random.default_rng(0).choice(a.size, max_points, replace=False)
        a = a[idx]; b = b[idx]
    plt.figure(figsize=(5, 5), dpi=160)
    plt.scatter(a, b, s=2, alpha=0.4)
    plt.xlabel("Pixel i")
    plt.ylabel("Pixel i+1")
    plt.title(f"{name} cipher horizontal correlation")
    plt.tight_layout()
    plt.savefig(fig_dir / f"{name}_cipher_corr_scatter.png")
    plt.close()


# ---------------------------------------------------------------------
# Wireless/channel perturbations
# ---------------------------------------------------------------------
def apply_awgn(arr: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    arr_f = arr.astype(np.float64)
    signal_power = np.mean(arr_f**2) + 1e-12
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    noisy = arr_f + rng.normal(0, math.sqrt(noise_power), arr_f.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)

def apply_rayleigh(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    arr_f = arr.astype(np.float64)
    fading = rng.rayleigh(scale=1.0, size=arr_f.shape)
    faded = arr_f * fading
    # Normalize mean level to avoid systematic darkening/brightening.
    faded = faded / (np.mean(fading) + 1e-12)
    return np.clip(faded, 0, 255).astype(np.uint8)

def apply_salt_pepper(arr: np.ndarray, amount: float, rng: np.random.Generator) -> np.ndarray:
    out = arr.copy()
    mask = rng.random(arr.shape[:2])
    salt = mask < amount/2
    pepper = (mask >= amount/2) & (mask < amount)
    if arr.ndim == 3:
        out[salt, :] = 255
        out[pepper, :] = 0
    else:
        out[salt] = 255
        out[pepper] = 0
    return out

def apply_packet_loss(arr: np.ndarray, block: int, loss_prob: float, rng: np.random.Generator) -> np.ndarray:
    out = arr.copy()
    h, w = arr.shape[:2]
    for y in range(0, h, block):
        for x in range(0, w, block):
            if rng.random() < loss_prob:
                out[y:y+block, x:x+block] = 0
    return out

def apply_crop(arr: np.ndarray, frac: float, rng: np.random.Generator) -> np.ndarray:
    out = arr.copy()
    h, w = arr.shape[:2]
    ch = max(1, int(h * frac))
    cw = max(1, int(w * frac))
    y = int(rng.integers(0, max(1, h - ch + 1)))
    x = int(rng.integers(0, max(1, w - cw + 1)))
    out[y:y+ch, x:x+cw] = 0
    return out

def apply_jpeg(arr: np.ndarray, quality: int) -> np.ndarray:
    im = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)


# ---------------------------------------------------------------------
# Experiment routines
# ---------------------------------------------------------------------
def write_csv(rows: List[Dict], path: Path):
    ensure_dir(path.parent)
    if not rows:
        return
    keys = sorted(set().union(*(r.keys() for r in rows)))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

def flatten_nist_result(image_name: str, run_id: int, nist: Dict[str, Dict]) -> List[Dict]:
    rows = []
    for test, res in nist.items():
        rows.append({
            "image": image_name,
            "run_id": run_id,
            "test": test,
            "p_value": res["p_value"],
            "threshold": 0.01,
            "result": res["result"],
            "suite": "NIST-style core implementation; not official NIST STS",
        })
    return rows

def evaluate_single(
    name: str,
    label: Optional[str],
    arr: np.ndarray,
    run_id: int,
    key: str,
    state: ChannelState,
    variant: str,
    output_dir: Path,
    keystream_mode: str,
    save_samples: bool,
) -> Tuple[Dict, List[Dict], np.ndarray, np.ndarray]:
    nonce = f"{name}|run={run_id}|variant={variant}"
    t0 = time.perf_counter()
    cipher, meta = encrypt_array(arr, key, nonce, state, variant=variant, keystream_mode=keystream_mode)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    dec = decrypt_array(cipher, key, nonce, state, variant=variant, keystream_mode=keystream_mode)
    dec_ms = (time.perf_counter() - t1) * 1000.0
    ok = bool(np.array_equal(arr, dec))

    # Plaintext perturbation.
    arr_p = arr.copy().reshape(-1)
    arr_p[0] ^= 1
    arr_p = arr_p.reshape(arr.shape)
    c_plain, _ = encrypt_array(arr_p, key, nonce, state, variant=variant, keystream_mode=keystream_mode)
    npcr_plain, uaci_plain = npcr_uaci(cipher, c_plain)
    avalanche_plain = avalanche_effect(cipher, c_plain)

    # Key perturbation.
    c_key, _ = encrypt_array(arr, key + "|one-bit-proxy", nonce, state, variant=variant, keystream_mode=keystream_mode)
    npcr_key, uaci_key = npcr_uaci(cipher, c_key)
    avalanche_key = avalanche_effect(cipher, c_key)

    row = {
        "image": name,
        "label": label or "",
        "run_id": run_id,
        "variant": variant,
        "profile": meta["profile"],
        "rounds": meta["rounds"],
        "risk": meta["risk"],
        "safety_overridden": meta["overridden"],
        "keystream_mode": keystream_mode,
        "snr_db": state.snr_db,
        "ber": state.ber,
        "plr": state.plr,
        "latency_ms": state.latency_ms,
        "entropy_plain": entropy_u8(arr),
        "entropy_cipher": entropy_u8(cipher),
        "local_entropy_cipher": local_entropy_u8(cipher),
        "mutual_information_plain_cipher": mutual_information_u8(arr, cipher),
        "encryption_time_ms": enc_ms,
        "decryption_time_ms": dec_ms,
        "decrypt_ok": ok,
        "npcr_plaintext_sensitivity": npcr_plain,
        "uaci_plaintext_sensitivity": uaci_plain,
        "avalanche_plaintext_sensitivity": avalanche_plain,
        "npcr_key_sensitivity": npcr_key,
        "uaci_key_sensitivity": uaci_key,
        "avalanche_key_sensitivity": avalanche_key,
    }
    row.update(histogram_stats(cipher))
    row.update(adjacent_correlation(cipher))
    row.update(pixel_difference_stats(cipher))

    nist_rows = flatten_nist_result(name, run_id, nist_core_tests(cipher))

    if save_samples:
        img_dir = ensure_dir(output_dir / "images")
        Image.fromarray(arr).save(img_dir / f"{name}_run{run_id}_{variant}_plain.png")
        Image.fromarray(cipher).save(img_dir / f"{name}_run{run_id}_{variant}_cipher.png")
        Image.fromarray(dec).save(img_dir / f"{name}_run{run_id}_{variant}_decrypted.png")
        plot_histograms(f"{name}_run{run_id}_{variant}", arr, cipher, output_dir)
        plot_correlation_scatter(f"{name}_run{run_id}_{variant}", cipher, output_dir)

    return row, nist_rows, cipher, dec

def run_main_experiments(
    images: List[Tuple[str, Optional[str], np.ndarray]],
    output_dir: Path,
    key: str,
    runs: int,
    variant: str,
    keystream_mode: str,
    channel_preset: str,
):
    metric_rows: List[Dict] = []
    nist_rows: List[Dict] = []
    samples_for_grid = []
    state = CHANNEL_PRESETS[channel_preset]
    for run_id in range(runs):
        for idx, (name, label, arr) in enumerate(images):
            save_samples = (run_id == 0 and idx < 4)
            row, nr, cipher, dec = evaluate_single(
                name, label, arr, run_id, key + f"|run={run_id}", state, variant, output_dir, keystream_mode, save_samples
            )
            metric_rows.append(row)
            nist_rows.extend(nr)
            if save_samples:
                samples_for_grid.extend([
                    (f"{name} plain", arr),
                    (f"{name} cipher", cipher),
                    (f"{name} dec", dec),
                ])
            print(f"[main] {name} run={run_id} variant={variant} profile={row['profile']} ok={row['decrypt_ok']}")
    write_csv(metric_rows, output_dir / "tables" / "main_security_metrics.csv")
    write_csv(nist_rows, output_dir / "tables" / "nist_core_results.csv")
    if samples_for_grid:
        save_image_grid(samples_for_grid, output_dir / "figures" / "plain_cipher_decrypted_grid.png")
    return metric_rows, nist_rows

def run_ablation(
    images: List[Tuple[str, Optional[str], np.ndarray]],
    output_dir: Path,
    key: str,
    keystream_mode: str,
    channel_preset: str,
):
    rows = []
    state = CHANNEL_PRESETS[channel_preset]
    variants = ["hyperchaos_only", "adaptive_only", "shap_key_only", "full_xahe"]
    for variant in variants:
        for idx, (name, label, arr) in enumerate(images):
            row, _, _, _ = evaluate_single(
                name, label, arr, 0, key + "|ablation", state, variant, output_dir, keystream_mode, save_samples=False
            )
            rows.append(row)
            print(f"[ablation] {variant} {name} entropy={row['entropy_cipher']:.4f}")
    write_csv(rows, output_dir / "tables" / "ablation_results.csv")
    return rows

def run_wireless_robustness(
    images: List[Tuple[str, Optional[str], np.ndarray]],
    output_dir: Path,
    key: str,
    keystream_mode: str,
    channel_preset: str,
):
    rows = []
    rng = np.random.default_rng(42)
    state = CHANNEL_PRESETS[channel_preset]
    for name, label, arr in images[: min(len(images), 6)]:
        nonce = f"{name}|wireless"
        cipher, _ = encrypt_array(arr, key, nonce, state, variant="full_xahe", keystream_mode=keystream_mode)
        attacks = {
            "awgn_20db": apply_awgn(cipher, 20.0, rng),
            "rayleigh": apply_rayleigh(cipher, rng),
            "salt_pepper_001": apply_salt_pepper(cipher, 0.01, rng),
            "packet_loss_005": apply_packet_loss(cipher, block=16, loss_prob=0.05, rng=rng),
            "jpeg_q70": apply_jpeg(cipher, quality=70),
            "crop_005": apply_crop(cipher, frac=0.05, rng=rng),
        }
        for attack_name, c_att in attacks.items():
            try:
                recovered = decrypt_array(c_att, key, nonce, state, variant="full_xahe", keystream_mode=keystream_mode)
                q = image_quality_metrics(arr, recovered)
                rows.append({
                    "image": name,
                    "label": label or "",
                    "attack": attack_name,
                    **q,
                })
            except Exception as e:
                rows.append({"image": name, "label": label or "", "attack": attack_name, "error": str(e)})
        print(f"[wireless] {name} done")
    write_csv(rows, output_dir / "tables" / "wireless_robustness_results.csv")
    return rows


# ---------------------------------------------------------------------
# Optional AI cryptanalysis
# ---------------------------------------------------------------------
def make_patches(arr: np.ndarray, patch_size: int = 64, stride: int = 64) -> List[np.ndarray]:
    h, w = arr.shape[:2]
    out = []
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            out.append(arr[y:y+patch_size, x:x+patch_size])
    if not out:
        im = Image.fromarray(arr).resize((patch_size, patch_size))
        out.append(np.array(im, dtype=np.uint8))
    return out

def run_ai_cryptanalysis(
    images: List[Tuple[str, Optional[str], np.ndarray]],
    output_dir: Path,
    key: str,
    keystream_mode: str,
    channel_preset: str,
    epochs: int = 3,
):
    """Lightweight AI attacks. Requires TensorFlow. Designed for Colab GPU."""
    try:
        import tensorflow as tf
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import LabelEncoder
        from sklearn.metrics import accuracy_score, f1_score, mean_squared_error
    except Exception as e:
        print(f"[AI] TensorFlow/sklearn unavailable: {e}")
        write_csv([{"status": "skipped", "reason": str(e)}], output_dir / "tables" / "ai_cryptanalysis_results.csv")
        return []

    state = CHANNEL_PRESETS[channel_preset]
    X = []
    y_cat = []
    y_profile = []
    X_plain = []
    profile_states = {
        "low": CHANNEL_PRESETS["stable"],
        "standard": CHANNEL_PRESETS["moderate"],
        "high": CHANNEL_PRESETS["poor"],
    }

    for name, label, arr in images:
        cat_label = label or name
        for prof_name, st in profile_states.items():
            cipher, _ = encrypt_array(arr, key, f"{name}|ai|{prof_name}", st, variant="full_xahe", keystream_mode=keystream_mode)
            for cp, pp in zip(make_patches(cipher), make_patches(arr)):
                X.append(cp.astype(np.float32) / 255.0)
                y_cat.append(cat_label)
                y_profile.append(prof_name)
                X_plain.append(pp.astype(np.float32) / 255.0)

    X = np.array(X, dtype=np.float32)
    X_plain = np.array(X_plain, dtype=np.float32)
    if len(X) < 12:
        msg = "Too few patches for AI cryptanalysis; provide more images or use smaller patch size."
        print("[AI]", msg)
        write_csv([{"status": "skipped", "reason": msg, "n_samples": len(X)}], output_dir / "tables" / "ai_cryptanalysis_results.csv")
        return []

    results = []

    def build_cnn(num_classes: int):
        inp = tf.keras.Input(shape=X.shape[1:])
        z = tf.keras.layers.Conv2D(16, 3, activation="relu", padding="same")(inp)
        z = tf.keras.layers.MaxPooling2D()(z)
        z = tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same")(z)
        z = tf.keras.layers.GlobalAveragePooling2D()(z)
        z = tf.keras.layers.Dense(32, activation="relu")(z)
        out = tf.keras.layers.Dense(num_classes, activation="softmax")(z)
        model = tf.keras.Model(inp, out)
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    for target_name, labels in [("category_inference", y_cat), ("profile_inference", y_profile)]:
        le = LabelEncoder()
        yy = le.fit_transform(labels)
        classes = len(le.classes_)
        if classes < 2:
            results.append({"attack": target_name, "status": "skipped", "reason": "less_than_two_classes"})
            continue
        Xtr, Xte, ytr, yte = train_test_split(X, yy, test_size=0.3, random_state=42, stratify=yy if min(np.bincount(yy)) >= 2 else None)
        model = build_cnn(classes)
        hist = model.fit(Xtr, ytr, validation_data=(Xte, yte), epochs=epochs, batch_size=16, verbose=0)
        pred = np.argmax(model.predict(Xte, verbose=0), axis=1)
        results.append({
            "attack": target_name,
            "status": "completed",
            "n_samples": len(X),
            "classes": classes,
            "accuracy": float(accuracy_score(yte, pred)),
            "macro_f1": float(f1_score(yte, pred, average="macro")),
            "random_baseline": float(1.0 / classes),
            "epochs": epochs,
        })

    # Autoencoder cipher->plain reconstruction
    try:
        Xtr, Xte, Ptr, Pte = train_test_split(X, X_plain, test_size=0.3, random_state=42)
        inp = tf.keras.Input(shape=X.shape[1:])
        z = tf.keras.layers.Conv2D(16, 3, activation="relu", padding="same")(inp)
        z = tf.keras.layers.MaxPooling2D()(z)
        z = tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same")(z)
        z = tf.keras.layers.UpSampling2D()(z)
        out = tf.keras.layers.Conv2D(3, 3, activation="sigmoid", padding="same")(z)
        ae = tf.keras.Model(inp, out)
        ae.compile(optimizer="adam", loss="mse")
        ae.fit(Xtr, Ptr, validation_data=(Xte, Pte), epochs=epochs, batch_size=16, verbose=0)
        rec = ae.predict(Xte, verbose=0)
        mse = float(np.mean((rec - Pte) ** 2))
        # PSNR on [0,1]
        psnr_rec = float(10 * math.log10(1.0 / (mse + 1e-12)))
        results.append({
            "attack": "autoencoder_reconstruction",
            "status": "completed",
            "n_samples": len(X),
            "mse_0_1": mse,
            "psnr_db_0_1": psnr_rec,
            "epochs": epochs,
        })
    except Exception as e:
        results.append({"attack": "autoencoder_reconstruction", "status": "failed", "reason": str(e)})

    write_csv(results, output_dir / "tables" / "ai_cryptanalysis_results.csv")
    return results


# ---------------------------------------------------------------------
# Summary and plotting
# ---------------------------------------------------------------------
def write_summary_markdown(output_dir: Path, args, n_images: int):
    text = f"""# XAHE Colab Experimental Output Summary

Generated by `xahe_colab_final.py`.

## Run configuration

- Number of images loaded: {n_images}
- Image size: {args.image_size} × {args.image_size}
- Runs per image: {args.runs}
- Channel preset: {args.channel_preset}
- Keystream mode: {args.keystream_mode}
- Main variant: {args.variant}
- AI cryptanalysis enabled: {args.run_ai}

## Important reporting rule

Only report values that appear in the generated CSV files. Do not report placeholder
tables, assumed p-values, or 'Pass' labels that were not generated by this run.

## NIST note

The file `nist_core_results.csv` contains a dependency-light NIST-style core
implementation. It is useful for reproducible screening. If the manuscript states
that the complete official NIST SP800-22 suite was used, run the official NIST STS
separately and replace the NIST table with the official p-values.

## Main output files

- `tables/main_security_metrics.csv`
- `tables/nist_core_results.csv`
- `tables/ablation_results.csv` if ablation was enabled
- `tables/wireless_robustness_results.csv` if wireless robustness was enabled
- `tables/ai_cryptanalysis_results.csv` if AI cryptanalysis was enabled
- `images/` and `figures/` for manuscript figures
"""
    (output_dir / "RUN_SUMMARY.md").write_text(text, encoding="utf-8")

def aggregate_results(output_dir: Path):
    # Create a compact manuscript-ready mean/std table from main metrics.
    path = output_dir / "tables" / "main_security_metrics.csv"
    if not path.exists():
        return
    try:
        import pandas as pd
        df = pd.read_csv(path)
        numeric = [
            "entropy_cipher", "local_entropy_cipher", "corr_horizontal",
            "corr_vertical", "corr_diagonal", "npcr_plaintext_sensitivity",
            "uaci_plaintext_sensitivity", "avalanche_plaintext_sensitivity",
            "npcr_key_sensitivity", "uaci_key_sensitivity",
            "avalanche_key_sensitivity", "mutual_information_plain_cipher",
            "encryption_time_ms", "decryption_time_ms", "hist_hui",
            "hist_variance", "chi_square", "chi_square_p"
        ]
        rows = []
        for col in numeric:
            if col in df.columns:
                rows.append({"metric": col, "mean": float(df[col].mean()), "std": float(df[col].std(ddof=0))})
        pd.DataFrame(rows).to_csv(output_dir / "tables" / "manuscript_summary_mean_std.csv", index=False)
    except Exception as e:
        print(f"[WARN] Could not aggregate results: {e}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=str, default=None)
    ap.add_argument("--output_dir", type=str, default="xahe_colab_outputs")
    ap.add_argument("--demo", action="store_true", help="Use built-in demo images if no input_dir is provided.")
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--max_images", type=int, default=None)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--key", type=str, default="change-this-secret-key-before-submission")
    ap.add_argument("--variant", type=str, default="full_xahe",
                    choices=["hyperchaos_only", "adaptive_only", "shap_key_only", "full_xahe"])
    ap.add_argument("--keystream_mode", type=str, default="fast_xof", choices=["fast_xof", "full_ode"])
    ap.add_argument("--channel_preset", type=str, default="moderate",
                    choices=list(CHANNEL_PRESETS.keys()))
    ap.add_argument("--run_ablation", action="store_true")
    ap.add_argument("--run_wireless", action="store_true")
    ap.add_argument("--run_ai", action="store_true")
    ap.add_argument("--ai_epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_global_seed(args.seed)
    output_dir = ensure_dir(Path(args.output_dir))
    ensure_dir(output_dir / "tables")
    ensure_dir(output_dir / "figures")
    ensure_dir(output_dir / "images")

    images = load_images(Path(args.input_dir) if args.input_dir else None, args.demo or args.input_dir is None, args.image_size, args.max_images)
    if not images:
        raise RuntimeError("No images found. Provide --input_dir or use --demo.")
    print(f"[INFO] Loaded {len(images)} images.")

    config = vars(args).copy()
    config["loaded_images"] = [{"name": n, "label": l, "shape": list(a.shape)} for n, l, a in images]
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    main_rows, nist_rows = run_main_experiments(
        images, output_dir, args.key, args.runs, args.variant, args.keystream_mode, args.channel_preset
    )

    if args.run_ablation:
        run_ablation(images, output_dir, args.key, args.keystream_mode, args.channel_preset)

    if args.run_wireless:
        run_wireless_robustness(images, output_dir, args.key, args.keystream_mode, args.channel_preset)

    if args.run_ai:
        run_ai_cryptanalysis(images, output_dir, args.key, args.keystream_mode, args.channel_preset, epochs=args.ai_epochs)

    aggregate_results(output_dir)
    write_summary_markdown(output_dir, args, len(images))
    print(f"[DONE] Outputs saved to: {output_dir.resolve()}")

if __name__ == "__main__":
    main()
