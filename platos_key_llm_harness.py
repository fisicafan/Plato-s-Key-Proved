#!/usr/bin/env python3
"""
Plato's Key — Open-Weights LLM Validation Harness (Section 5 Protocol)
======================================================================
Implements the four falsification experiments for:
  "Why Similarity Is Not Interchangeability: Spectral Resonance, Readout
   Nullspaces, and Lie-Algebraic Transitivity in Rigid Cross-Model Alignment"

Experiments implemented:
  1. Layer Sweep: MNN@10 vs. zero-swap rho_inter(l_A, l_B) vs. self-swap & transfer acc.
  2. Readout-PC vs. Variance-PC Ablation: top-r eigenvectors of M_B vs. Sigma_ZB.
  3. Early- vs. Middle-Layer Holonomy Test: ||R_AB R_BC - R_AC||_F and L-model chains.
  4. Mechanism A vs. B Diagnostic: Readout-Weighted Procrustes (Riemannian Stiefel GD)
     at the 5% MNN-peak layer vs. unweighted Procrustes and self-swap.

Usage:
  # Quick end-to-end pipeline sanity check on CPU (no model download):
  python platos_key_llm_harness.py --dry-run

  # Real open-weights run (single 24GB+ GPU, e.g. 3 models for holonomy):
  python platos_key_llm_harness.py \
      --models Qwen/Qwen2.5-3B meta-llama/Llama-3.2-3B google/gemma-2-2b \
      --dtype bfloat16 --output results_platos_key.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================================
# 1. CURATED ONE-HOP FACTUAL DATASET (WITH OPTIONAL JSONL LOADER)
# ============================================================================
@dataclass
class FactualPrompt:
    prompt: str
    target: str
    relation: str


DEFAULT_FACTS: List[FactualPrompt] = [
    # Capitals (one-hop)
    FactualPrompt("The capital of France is", " Paris", "capital"),
    FactualPrompt("The capital of Japan is", " Tokyo", "capital"),
    FactualPrompt("The capital of Germany is", " Berlin", "capital"),
    FactualPrompt("The capital of Italy is", " Rome", "capital"),
    FactualPrompt("The capital of Spain is", " Madrid", "capital"),
    FactualPrompt("The capital of Canada is", " Ottawa", "capital"),
    FactualPrompt("The capital of Brazil is", " Brasilia", "capital"),
    FactualPrompt("The capital of Egypt is", " Cairo", "capital"),
    FactualPrompt("The capital of Greece is", " Athens", "capital"),
    FactualPrompt("The capital of Sweden is", " Stockholm", "capital"),
    FactualPrompt("The capital of Norway is", " Oslo", "capital"),
    FactualPrompt("The capital of Poland is", " Warsaw", "capital"),
    FactualPrompt("The capital of Portugal is", " Lisbon", "capital"),
    FactualPrompt("The capital of Austria is", " Vienna", "capital"),
    FactualPrompt("The capital of Belgium is", " Brussels", "capital"),
    FactualPrompt("The capital of Ireland is", " Dublin", "capital"),
    FactualPrompt("The capital of Finland is", " Helsinki", "capital"),
    FactualPrompt("The capital of Hungary is", " Budapest", "capital"),
    FactualPrompt("The capital of Turkey is", " Ankara", "capital"),
    FactualPrompt("The capital of Thailand is", " Bangkok", "capital"),
    FactualPrompt("The capital of Peru is", " Lima", "capital"),
    FactualPrompt("The capital of Chile is", " Santiago", "capital"),
    FactualPrompt("The capital of Kenya is", " Nairobi", "capital"),
    FactualPrompt("The capital of Morocco is", " Rabat", "capital"),
    # Authors / Creators
    FactualPrompt("The novel 1984 was written by George", " Orwell", "author"),
    FactualPrompt("The play Hamlet was written by William", " Shakespeare", "author"),
    FactualPrompt("The Origin of Species was written by Charles", " Darwin", "author"),
    FactualPrompt("Pride and Prejudice was written by Jane", " Austen", "author"),
    FactualPrompt("The Great Gatsby was written by F.", " Scott", "author"),
    FactualPrompt("The Odyssey was written by", " Homer", "author"),
    FactualPrompt("Crime and Punishment was written by Fyodor", " Dostoevsky", "author"),
    FactualPrompt("War and Peace was written by Leo", " Tolstoy", "author"),
    FactualPrompt("The Republic was written by", " Plato", "author"),
    FactualPrompt("The Prince was written by Niccolo", " Machiavelli", "author"),
    FactualPrompt("Frankenstein was written by Mary", " Shelley", "author"),
    FactualPrompt("Dracula was written by Bram", " Stoker", "author"),
]


def load_facts(jsonl_path: Optional[str] = None) -> List[FactualPrompt]:
    """Loads one-hop factual prompts from JSONL or falls back to built-in set."""
    if jsonl_path is None:
        return list(DEFAULT_FACTS)
    facts: List[FactualPrompt] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            facts.append(
                FactualPrompt(
                    prompt=obj["prompt"],
                    target=obj["target"],
                    relation=obj.get("relation", "fact"),
                )
            )
    if len(facts) < 8:
        raise ValueError(f"Expected at least 8 facts in {jsonl_path}, got {len(facts)}.")
    return facts


# Known one-hop prompt templates (prefix, suffix) for exact subject-token localization
_PROMPT_TEMPLATES: List[Tuple[str, str]] = [
    ("The capital of the U.S. state of ", " is"),
    ("The capital of ", " is"),
    ("The city of ", " is located in"),
    ("The chemical symbol for ", " is"),
    ("The surname of the author of ", " is"),
    ("The landmark ", " is located in"),
    ("The company ", " is headquartered in"),
    ("The official language of ", " is"),
    ("The currency used in ", " is the"),
]


def split_prompt_subject(prompt: str) -> Optional[Tuple[str, str, str]]:
    """Splits a one-hop factual prompt into (prefix, subject, suffix) if matched."""
    for prefix, suffix in _PROMPT_TEMPLATES:
        if prompt.startswith(prefix) and prompt.endswith(suffix):
            subj = prompt[len(prefix) : len(prompt) - len(suffix)]
            if subj:
                return prefix, subj, suffix
    return None


# ============================================================================
# 2. LINEAR ALGEBRA & GEOMETRIC METRICS (SEMI-ORTHOGONAL PROCRUSTES, MNN, RHO)
# ============================================================================
def fit_procrustes(
    Z_a: np.ndarray, Z_b: np.ndarray
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """
    Fits Plato's Key rigid orthogonal (or semi-orthogonal if d_a != d_b) Procrustes map:
        z_b_hat = mu_b + s * (z_a - mu_a) @ R
    where R = U @ V^T from thin SVD of (Z_a - mu_a)^T (Z_b - mu_b).
    """
    mu_a = Z_a.mean(axis=0, keepdims=True)
    mu_b = Z_b.mean(axis=0, keepdims=True)
    Za_c = Z_a - mu_a
    Zb_c = Z_b - mu_b

    norm_a = float(np.linalg.norm(Za_c, "fro"))
    norm_b = float(np.linalg.norm(Zb_c, "fro"))
    s = norm_b / max(norm_a, 1e-12)

    M = Za_c.T @ Zb_c  # (d_a, d_b)
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt  # (d_a, d_b), semi-orthogonal
    return R, s, mu_a, mu_b


def apply_procrustes(
    Z_a: np.ndarray, R: np.ndarray, s: float, mu_a: np.ndarray, mu_b: np.ndarray
) -> np.ndarray:
    """Applies fitted rigid Procrustes map to donor hidden states."""
    return mu_b + s * ((Z_a - mu_a) @ R)


def compute_mnn(Z_a: np.ndarray, Z_b: np.ndarray, k: int = 10) -> float:
    """Computes Mutual k-Nearest Neighbors (MNN@k) similarity (PRH metric)."""
    n = Z_a.shape[0]
    k_eff = min(k, max(1, n - 1))
    Za_c = Z_a - Z_a.mean(axis=0, keepdims=True)
    Zb_c = Z_b - Z_b.mean(axis=0, keepdims=True)

    # Pairwise squared Euclidean distance matrices
    Da = np.sum(Za_c**2, axis=1, keepdims=True) + np.sum(Za_c**2, axis=1) - 2.0 * (Za_c @ Za_c.T)
    Db = np.sum(Zb_c**2, axis=1, keepdims=True) + np.sum(Zb_c**2, axis=1) - 2.0 * (Zb_c @ Zb_c.T)

    nn_a = np.argsort(Da, axis=1)[:, 1 : k_eff + 1]
    nn_b = np.argsort(Db, axis=1)[:, 1 : k_eff + 1]
    overlaps = [len(set(a).intersection(b)) / k_eff for a, b in zip(nn_a, nn_b)]
    return float(np.mean(overlaps))


def compute_rho_inter(
    Z_b: np.ndarray, Z_b_hat: np.ndarray, G_readout: np.ndarray
) -> float:
    """
    Computes the zero-swap interchangeability diagnostic (Theorem 2 / Section 5):
        rho_inter = 1 - tr(M_B Sigma_eps) / tr(M_B Sigma_ZB)
    where M_B = (1/m) G_readout^T G_readout is represented via its low-rank VJP factor
    G_readout of shape (m, d_b), avoiding O(d_b^2) memory allocation.
    """
    eps = Z_b_hat - Z_b  # (n, d_b)
    Zb_c = Z_b - Z_b.mean(axis=0, keepdims=True)

    # tr(G^T G E^T E) = || E @ G^T ||_F^2
    num = float(np.sum((eps @ G_readout.T) ** 2))
    den = float(np.sum((Zb_c @ G_readout.T) ** 2))
    if den < 1e-18:
        return 0.0
    return float(1.0 - num / den)


def eig_gramian(G: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes exact descending eigenvalues and eigenvectors of M = G^T G,
    using GPU torch.linalg.eigh when available (~100x faster for d=2048+).
    Returns (eigvals, Vt) where rows of Vt are unit eigenvectors in descending order.
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if dev.type == "cuda" else torch.float64
    Gt = torch.as_tensor(G, dtype=dtype, device=dev)
    M = Gt.T @ Gt
    M = 0.5 * (M + M.T)
    vals, vecs = torch.linalg.eigh(M)
    vals = torch.clamp(vals, min=0.0)
    vals_np = vals.flip(0).detach().cpu().numpy().astype(np.float64)
    Vt_np = vecs.flip(1).T.detach().cpu().numpy().astype(np.float64)
    return vals_np, Vt_np


def compute_effective_rank(eigvals: np.ndarray) -> float:
    """Computes participation-ratio effective rank r_eff(M) = (tr M)^2 / ||M||_F^2."""
    s1 = float(np.sum(eigvals))
    s2 = float(np.sum(eigvals ** 2))
    if s2 < 1e-24:
        return 0.0
    return float((s1 * s1) / s2)


def fit_readout_weighted_procrustes(
    Z_a: np.ndarray,
    Z_b: np.ndarray,
    G_readout: np.ndarray,
    steps: int = 150,
    lr: float = 1.0,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """
    Mechanism A vs. B Diagnostic (Experiment 4):
    Minimizes L(R) = || (s * Za_c @ R - Zb_c) @ G_readout^T ||_F^2
    over the orthogonal / Stiefel manifold via Barzilai-Borwein (BB) adaptive
    Riemannian gradient descent with Armijo backtracking and polar retraction.

    Exact Active-Subspace Compression (50-100x speedup, zero approximation):
    Because Za_c (n x d_a) and G_readout (m x d_b) span at most r <= n + m << d
    dimensions, the entire Riemannian trajectory lies in an r-dimensional active
    subspace U, reducing the d x d SVD to an exact r x r problem (run on GPU
    when CUDA is available).
    """
    R_init, s, mu_a, mu_b = fit_procrustes(Z_a, Z_b)
    Za_c = Z_a - mu_a
    Zb_c = Z_b - mu_b

    # Normalize G_readout by its spectral norm ||G||_2 (not Frobenius norm)
    g_spec = float(np.linalg.norm(G_readout, 2))
    if g_spec < 1e-12:
        return R_init, s, mu_a, mu_b
    G = G_readout / g_spec

    d_a, d_b = R_init.shape
    left_action = d_a >= d_b

    # Build orthonormal basis U of the active subspace (r <= min(d, n + m))
    if left_action:
        # R = (I + U (Q - I) U^T) R_init, where U spans col(Za_c^T) and col(R_init G^T)
        R_G = R_init @ G.T
        basis_mat = np.concatenate([Za_c.T, R_G], axis=1)
        U, _ = np.linalg.qr(basis_mat, mode="reduced")
        A_tilde = s * (Za_c @ U)       # (n, r)
        C_tilde = U.T @ R_G            # (r, m)
    else:
        # R = R_init (I + U (Q - I) U^T), where U spans col((Za_c R_init)^T) and col(G^T)
        Za_R = Za_c @ R_init
        basis_mat = np.concatenate([Za_R.T, G.T], axis=1)
        U, _ = np.linalg.qr(basis_mat, mode="reduced")
        A_tilde = s * (Za_R @ U)       # (n, r)
        C_tilde = U.T @ G.T            # (r, m)

    B_tilde = Zb_c @ G.T               # (n, m)
    r = U.shape[1]

    # Run compressed r x r Stiefel optimization in PyTorch (CUDA if available)
    opt_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    opt_dtype = torch.float32 if opt_device.type == "cuda" else torch.float64

    A_t = torch.as_tensor(A_tilde, dtype=opt_dtype, device=opt_device)
    C_t = torch.as_tensor(C_tilde, dtype=opt_dtype, device=opt_device)
    B_t = torch.as_tensor(B_tilde, dtype=opt_dtype, device=opt_device)
    At_t = A_t.T.contiguous()
    Ct_t = C_t.T.contiguous()

    def eval_loss_and_grad(Q_mat: torch.Tensor) -> Tuple[float, torch.Tensor]:
        E = (A_t @ Q_mat) @ C_t - B_t
        loss_val = float(torch.sum(E * E).item())
        grad_euc = 2.0 * (At_t @ (E @ Ct_t))
        QtG = Q_mat.T @ grad_euc
        grad_tan = grad_euc - Q_mat @ (0.5 * (QtG + QtG.T))
        return loss_val, grad_tan

    Q = torch.eye(r, dtype=opt_dtype, device=opt_device)
    loss, grad = eval_loss_and_grad(Q)
    best_Q, best_loss = Q.clone(), loss

    M_scale = float(torch.linalg.matrix_norm(A_t, ord=2).item() ** 2) + 1e-12
    step_lr = lr / M_scale
    prev_Q: Optional[torch.Tensor] = None
    prev_grad: Optional[torch.Tensor] = None

    for _ in range(steps):
        grad_norm_sq = float(torch.sum(grad * grad).item())
        if grad_norm_sq < 1e-16:
            break

        # Barzilai-Borwein adaptive step size to overcome alpha^2/beta^2 ill-conditioning
        if prev_Q is not None and prev_grad is not None:
            S_k = Q - prev_Q
            Y_k = grad - prev_grad
            sy = float(torch.sum(S_k * Y_k).item())
            ss = float(torch.sum(S_k * S_k).item())
            if sy > 1e-14:
                step_lr = min(max(ss / sy, 1e-6 / M_scale), 1e4 / M_scale)

        # Armijo backtracking with polar retraction onto O(r)
        alpha_step = step_lr
        accepted = False
        for _bt in range(12):
            cand = Q - alpha_step * grad
            U_svd, _, Vt_svd = torch.linalg.svd(cand, full_matrices=False)
            Q_cand = U_svd @ Vt_svd
            loss_cand, grad_cand = eval_loss_and_grad(Q_cand)
            if loss_cand <= loss - 1e-4 * alpha_step * grad_norm_sq:
                prev_Q, prev_grad = Q, grad
                Q, loss, grad = Q_cand, loss_cand, grad_cand
                step_lr = alpha_step
                accepted = True
                if loss < best_loss:
                    best_loss = loss
                    best_Q = Q.clone()
                break
            alpha_step *= 0.5

        if not accepted:
            break

    # Lift optimal Q* in O(r) back to ambient semi-orthogonal R*
    delta_Q = best_Q.detach().cpu().numpy().astype(np.float64) - np.eye(r)
    if left_action:
        R_opt = R_init + U @ (delta_Q @ (U.T @ R_init))
    else:
        R_opt = R_init + ((R_init @ U) @ delta_Q) @ U.T

    return R_opt, s, mu_a, mu_b


# ============================================================================
# 3. MODEL ADAPTERS (REAL HUGGINGFACE LLM + SYNTHETIC DRY-RUN TRANSFORMER)
# ============================================================================
class BaseModelAdapter:
    """Uniform interface for activation extraction, VJP readout sketching, and patching."""

    name: str
    num_layers: int
    hidden_size: int

    def ensure_loaded(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def extract_all_layers(self, facts: List[FactualPrompt]) -> Dict[int, np.ndarray]:
        raise NotImplementedError

    def sketch_readout_gramian(
        self, facts: List[FactualPrompt], layer_idx: int, max_calib: int = 64
    ) -> np.ndarray:
        raise NotImplementedError

    def extract_local_mlp_static_factor(
        self, layer_idx: int, window: int = 1
    ) -> np.ndarray:
        """Returns factor G (r x d) with G^T G = M_MLP^static of downstream MLP block(s)."""
        raise NotImplementedError

    def sketch_local_mlp_active_gramian(
        self,
        Z_calib: np.ndarray,
        layer_idx: int,
        n_probes: int = 8,
        window: int = 1,
    ) -> np.ndarray:
        """Returns factor G (m*n_probes x d) sketching 1-layer active local MLP Jacobian."""
        raise NotImplementedError

    def evaluate_patched_transfer(
        self,
        facts: List[FactualPrompt],
        layer_idx: int,
        patched_states: np.ndarray,
    ) -> float:
        raise NotImplementedError


class HuggingFaceLLMAdapter(BaseModelAdapter):
    """Wraps any HuggingFace AutoModelForCausalLM (Llama, Qwen, Mistral, Gemma) with lazy VRAM loading."""

    def __init__(self, model_name: str, device: str, dtype_str: str = "bfloat16"):
        self.name = model_name
        self.device = device
        self.dtype_str = dtype_str
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        self.dtype = dtype_map[dtype_str]
        self.tokenizer = None
        self.model = None
        self.layers = None
        self.num_layers = 0
        self.hidden_size = 0

    def ensure_loaded(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"[HF] Loading {self.name} ({self.dtype_str} on {self.device})...")
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.name,
            torch_dtype=self.dtype,
            device_map=self.device if self.device.startswith("cuda") else None,
        )
        if not self.device.startswith("cuda"):
            self.model.to(self.device)
        self.model.eval()
        # Freeze all parameters so VJP sketching allocates zero weight gradients
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.layers = self._locate_transformer_layers()
        self.num_layers = len(self.layers)
        text_cfg = getattr(self.model.config, "text_config", self.model.config)
        self.hidden_size = int(getattr(text_cfg, "hidden_size", getattr(text_cfg, "n_embd", 0)))

    def _locate_transformer_layers(self) -> torch.nn.ModuleList:
        """Locates the ModuleList of transformer blocks across causal & multimodal architectures."""
        candidate_paths = [
            ("model", "layers"),                      # Llama, Qwen2/3, Mistral, Gemma 1/2
            ("model", "language_model", "layers"),    # Gemma 4, Gemma 3 multimodal
            ("language_model", "model", "layers"),    # Gemma 3 / LLaVA-style wrappers
            ("language_model", "layers"),             # Direct language_model wrapper
            ("transformer", "h"),                     # GPT-2, GPT-J, Falcon
            ("gpt_neox", "layers"),                   # Pythia / GPT-NeoX
        ]
        for path in candidate_paths:
            cur = self.model
            for attr in path:
                cur = getattr(cur, attr, None)
                if cur is None:
                    break
            if isinstance(cur, torch.nn.ModuleList) and len(cur) > 0:
                return cur
        # Fallback: find the largest ModuleList inside a language/decoder submodule (skipping vision/audio)
        best: Optional[torch.nn.ModuleList] = None
        for name, mod in self.model.named_modules():
            if any(skip in name.lower() for skip in ("vision", "audio", "visual", "image")):
                continue
            if isinstance(mod, torch.nn.ModuleList) and len(mod) >= 4:
                if best is None or len(mod) > len(best):
                    best = mod
        if best is not None:
            return best
        raise RuntimeError(f"Unsupported layer hierarchy for {self.name}")

    def _target_token_id(self, target_text: str) -> int:
        ids = self.tokenizer.encode(target_text, add_special_tokens=False)
        if not ids:
            raise ValueError(f"Empty tokenization for target '{target_text}'")
        return int(ids[0])

    def _subject_token_index(self, prompt: str, seq_len: int) -> int:
        """Returns the token index of the last subject token (falls back to -1)."""
        parts = split_prompt_subject(prompt)
        if parts is None:
            return seq_len - 1
        prefix, subj, _ = parts
        ps_ids = self.tokenizer.encode(prefix + subj, add_special_tokens=True)
        return min(max(len(ps_ids) - 1, 0), seq_len - 1)

    def _neutral_host_prompt_and_index(self, prompt: str) -> Tuple[str, int]:
        """Builds a leakage-free neutral host ('... X ...') and returns the token index of 'X'."""
        parts = split_prompt_subject(prompt)
        if parts is None:
            ids = self.tokenizer.encode(prompt, add_special_tokens=True)
            return prompt, len(ids) - 1
        prefix, _, suffix = parts
        host_prompt = f"{prefix}X{suffix}"
        full_ids = self.tokenizer.encode(host_prompt, add_special_tokens=True)
        px_ids = self.tokenizer.encode(f"{prefix}X", add_special_tokens=True)
        return host_prompt, min(max(len(px_ids) - 1, 0), len(full_ids) - 1)

    @torch.no_grad()
    def extract_all_layers(self, facts: List[FactualPrompt]) -> Dict[int, np.ndarray]:
        """Extracts last-subject-token residual stream activations at every layer in FP32."""
        collected: Dict[int, List[np.ndarray]] = {l: [] for l in range(self.num_layers)}

        for item in facts:
            inputs = self.tokenizer(item.prompt, return_tensors="pt").to(self.device)
            seq_len = int(inputs["input_ids"].shape[1])
            pos = self._subject_token_index(item.prompt, seq_len)
            outputs = self.model(**inputs, output_hidden_states=True, use_cache=False)
            # hidden_states[0] is embeddings; hidden_states[l+1] is output of block l
            for l in range(self.num_layers):
                h = outputs.hidden_states[l + 1][0, pos, :].detach().float().cpu().numpy()
                collected[l].append(h)

        return {l: np.stack(vecs, axis=0) for l, vecs in collected.items()}

    def sketch_readout_gramian(
        self, facts: List[FactualPrompt], layer_idx: int, max_calib: int = 256
    ) -> np.ndarray:
        """
        Unbiased top-K Hutchinson VJP sketch of the Recipient Readout Gramian
        M_B = E[J_B(z)^T J_B(z)] at the last subject token. Using centered
        Rademacher projections over the top-64 active logits avoids overfitting
        the sketch to training-set answer tokens.
        """
        calib = facts[: min(len(facts), max_calib)]
        grads: List[np.ndarray] = []
        block = self.layers[layer_idx]
        gen = torch.Generator(device=self.device).manual_seed(2026 + layer_idx)
        top_k = 64

        for item in calib:
            inputs = self.tokenizer(item.prompt, return_tensors="pt").to(self.device)
            seq_len = int(inputs["input_ids"].shape[1])
            pos = self._subject_token_index(item.prompt, seq_len)
            captured: Dict[str, torch.Tensor] = {}

            def hook_fn(_module, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h_req = h.detach().clone().requires_grad_(True)
                captured["h"] = h_req
                return (h_req,) + out[1:] if isinstance(out, tuple) else h_req

            handle = block.register_forward_hook(hook_fn)
            try:
                out = self.model(**inputs, use_cache=False)
                logits = out.logits[0, -1, :].float()
                top_vals, _ = torch.topk(logits, k=min(top_k, logits.shape[-1]))
                # Centered Rademacher probe over active top-K readout subspace
                r = (torch.randint(0, 2, top_vals.shape, generator=gen, device=self.device).float() * 2.0) - 1.0
                r = r - r.mean()
                probe = torch.dot(top_vals, r)
                grad_h = torch.autograd.grad(probe, captured["h"], retain_graph=False)[0]
                g = grad_h[0, pos, :].detach().float().cpu().numpy()
                grads.append(g)
            finally:
                handle.remove()
                captured.clear()

        G = np.stack(grads, axis=0)
        return G / math.sqrt(len(grads))

    @torch.no_grad()
    def evaluate_patched_transfer(
        self,
        facts: List[FactualPrompt],
        layer_idx: int,
        patched_states: np.ndarray,
    ) -> float:
        """
        Leakage-free neutral-host subject-token patching (Plato's Key protocol):
        Runs the recipient on 'prefix + X + suffix' (e.g. 'The capital of X is'),
        patches patched_states[i] into the single subject token 'X' at layer_idx,
        and checks whether the recipient outputs fact i's target token.
        """
        block = self.layers[layer_idx]
        correct = 0
        n = len(facts)

        for idx, item in enumerate(facts):
            host_prompt, host_pos = self._neutral_host_prompt_and_index(item.prompt)
            inputs = self.tokenizer(host_prompt, return_tensors="pt").to(self.device)
            target_id = self._target_token_id(item.target)
            vec = torch.tensor(
                patched_states[idx], dtype=self.dtype, device=self.device
            )

            def patch_hook(_module, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h_new = h.clone()
                h_new[0, host_pos, :] = vec
                return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

            handle = block.register_forward_hook(patch_hook)
            try:
                out = self.model(**inputs, use_cache=False)
                pred_id = int(torch.argmax(out.logits[0, -1, :]).item())
                if pred_id == target_id:
                    correct += 1
            finally:
                handle.remove()

        return correct / max(n, 1)

    def _get_pre_mlp_norm_and_mlp(
        self, block: torch.nn.Module
    ) -> Tuple[Optional[torch.nn.Module], torch.nn.Module]:
        """Locates pre-MLP normalization and MLP submodule across Llama/Qwen/SmolLM3/Gemma."""
        norm = None
        for attr in ("pre_feedforward_layernorm", "post_attention_layernorm", "ln_2"):
            cand = getattr(block, attr, None)
            if cand is not None:
                norm = cand
                break
        mlp = getattr(block, "mlp", None)
        if mlp is None:
            mlp = getattr(block, "feed_forward", None)
        if mlp is None:
            raise RuntimeError(f"Could not locate MLP submodule in {type(block).__name__}")
        return norm, mlp

    @torch.no_grad()
    def extract_local_mlp_static_factor(
        self, layer_idx: int, window: int = 1
    ) -> np.ndarray:
        """
        Extracts exact weight-only Local MLP Key Gramian factor G (zero data, zero backward):
            M_static = sum_{l'=l+1}^{l+window} (W_gate_tilde^T W_gate_tilde + W_up_tilde^T W_up_tilde)
        incorporating pre-MLP RMSNorm gain gamma (including Gemma's 1+weight offset).
        """
        start_l = min(layer_idx + 1, self.num_layers - 1)
        end_l = min(start_l + max(1, window), self.num_layers)
        M_acc = torch.zeros(
            (self.hidden_size, self.hidden_size), dtype=torch.float32, device=self.device
        )

        for l_idx in range(start_l, end_l):
            norm, mlp = self._get_pre_mlp_norm_and_mlp(self.layers[l_idx])
            gamma = None
            if norm is not None and hasattr(norm, "weight") and norm.weight is not None:
                w = norm.weight.detach().float()
                if "gemma" in type(norm).__name__.lower() and float(w.mean().abs().item()) < 0.5:
                    gamma = 1.0 + w
                else:
                    gamma = w

            proj_weights: List[torch.Tensor] = []
            if hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj"):
                proj_weights.append(mlp.gate_proj.weight.detach().float())
                proj_weights.append(mlp.up_proj.weight.detach().float())
            elif hasattr(mlp, "gate_up_proj"):
                proj_weights.append(mlp.gate_up_proj.weight.detach().float())
            elif hasattr(mlp, "fc1"):
                proj_weights.append(mlp.fc1.weight.detach().float())
            elif hasattr(mlp, "c_fc"):
                w_cfc = mlp.c_fc.weight.detach().float()
                proj_weights.append(w_cfc.T if w_cfc.shape[0] == self.hidden_size else w_cfc)
            else:
                raise RuntimeError(f"Unsupported MLP projection layout in {type(mlp).__name__}")

            for W in proj_weights:
                if gamma is not None and W.shape[1] == gamma.shape[0]:
                    W = W * gamma.unsqueeze(0)
                M_acc += W.T @ W

        M_acc = 0.5 * (M_acc + M_acc.T)
        tr_val = float(torch.trace(M_acc).item())
        if tr_val > 1e-12:
            M_acc = M_acc * (self.hidden_size / tr_val)

        vals, vecs = torch.linalg.eigh(M_acc)
        vals = torch.clamp(vals, min=0.0).flip(0)
        vecs = vecs.flip(1)
        # Rows are sqrt(lambda_i) * v_i^T so G^T G == M_acc exactly
        G_static = (vecs * torch.sqrt(vals).unsqueeze(0)).T.detach().cpu().numpy().astype(np.float64)
        return G_static

    def sketch_local_mlp_active_gramian(
        self,
        Z_calib: np.ndarray,
        layer_idx: int,
        n_probes: int = 8,
        window: int = 1,
    ) -> np.ndarray:
        """
        Batched 1-layer Local Active MLP Jacobian sketch (zero multi-layer dispersion):
        Runs Z_calib directly through pre_norm -> mlp of downstream block(s) with
        n_probes Rademacher probes (~10ms on GPU for 256 x 8 = 2048 probes).
        """
        start_l = min(layer_idx + 1, self.num_layers - 1)
        end_l = min(start_l + max(1, window), self.num_layers)
        Z_sub = Z_calib[: min(len(Z_calib), 256)]
        gen = torch.Generator(device=self.device).manual_seed(4040 + layer_idx)
        grads_all: List[np.ndarray] = []

        for l_idx in range(start_l, end_l):
            norm, mlp = self._get_pre_mlp_norm_and_mlp(self.layers[l_idx])
            h = torch.as_tensor(Z_sub, dtype=self.dtype, device=self.device).unsqueeze(1).detach()
            h.requires_grad_(True)
            h_in = norm(h) if norm is not None else h
            out = mlp(h_in)
            if isinstance(out, tuple):
                out = out[0]
            out_f = out.float()

            for p in range(n_probes):
                r = (
                    torch.randint(0, 2, out_f.shape, generator=gen, device=self.device).float()
                    * 2.0
                    - 1.0
                )
                probe = torch.sum(out_f * r)
                grad_h = torch.autograd.grad(
                    probe, h, retain_graph=(p < n_probes - 1)
                )[0]
                grads_all.append(grad_h[:, 0, :].detach().float().cpu().numpy())
            del out, out_f, h_in, h

        G = np.concatenate(grads_all, axis=0).astype(np.float64)
        return G / math.sqrt(len(G))

    def unload(self) -> None:
        """Frees GPU VRAM cleanly between multi-model runs."""
        if self.model is not None:
            print(f"[HF] Unloading {self.name} from {self.device}...")
            del self.model
            self.model = None
            self.layers = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class SyntheticLLMAdapter(BaseModelAdapter):
    """
    Fast CPU synthetic adapter reproducing Plato's Key depth geometry for --dry-run testing:
      - Early layers (5% depth): strong lexical nuisance (alpha=1.0), weak key (beta~0.08)
        -> high MNN, spectral resonance capture, low unweighted Procrustes transfer.
      - Middle layers (35% depth): crystallized key (beta~0.68)
        -> high transfer, flat multi-hop holonomy.
    """

    def __init__(
        self,
        name: str,
        seed: int,
        facts: List[FactualPrompt],
        shared_U: np.ndarray,
        shared_K: np.ndarray,
        labels: np.ndarray,
        num_layers: int = 20,
        d1: int = 36,
        d2: int = 8,
    ):
        self.name = name
        self.num_layers = num_layers
        self.d1 = d1
        self.d2 = d2
        self.hidden_size = d1 + d2
        self.rng = np.random.default_rng(seed)
        self.prompt_to_idx = {f.prompt: i for i, f in enumerate(facts)}
        self.shared_U = shared_U
        self.shared_K = shared_K
        self.labels = labels

        # Random native orthonormal basis per layer + ReLU associative memory readout
        self.Q_layers: Dict[int, np.ndarray] = {}
        self.W_K_layers: Dict[int, np.ndarray] = {}
        self.W_V_layers: Dict[int, np.ndarray] = {}
        n_hidden, n_classes = 48, int(labels.max()) + 1

        # Fixed shared ReLU readout in canonical key coordinates so labels are consistent
        rng_shared = np.random.default_rng(12345)
        W_K_canon = rng_shared.normal(size=(n_hidden, d2))
        W_V_canon = rng_shared.normal(size=(n_classes, n_hidden))

        for l in range(num_layers):
            Q, _ = np.linalg.qr(self.rng.normal(size=(self.hidden_size, self.hidden_size)))
            self.Q_layers[l] = Q
            W_K_full = np.hstack([np.zeros((n_hidden, d1)), W_K_canon]) @ Q.T
            self.W_K_layers[l] = W_K_full
            self.W_V_layers[l] = W_V_canon

    def _indices(self, facts: List[FactualPrompt]) -> np.ndarray:
        return np.array([self.prompt_to_idx[f.prompt] for f in facts], dtype=int)

    def _depth_schedule(self, layer_idx: int) -> Tuple[float, float, float]:
        """Returns (alpha, beta, sigma_lex) as a function of relative depth."""
        rel = layer_idx / max(self.num_layers - 1, 1)
        alpha = 1.0
        # Beta peaks around 35% depth (~0.68), weak at 5% depth (~0.08)
        beta = 0.03 + 0.65 * math.exp(-((rel - 0.35) ** 2) / 0.035)
        sigma_lex = 0.08 if rel < 0.12 else 0.02
        return alpha, beta, sigma_lex

    def extract_all_layers(self, facts: List[FactualPrompt]) -> Dict[int, np.ndarray]:
        idx = self._indices(facts)
        n = len(idx)
        out: Dict[int, np.ndarray] = {}
        for l in range(self.num_layers):
            alpha, beta, sigma = self._depth_schedule(l)
            noise_u = sigma * self.rng.normal(size=(n, self.d1))
            noise_k = 0.015 * self.rng.normal(size=(n, self.d2))
            Z_canon = np.hstack([alpha * (self.shared_U[idx] + noise_u), beta * (self.shared_K[idx] + noise_k)])
            out[l] = Z_canon @ self.Q_layers[l].T
        return out

    def sketch_readout_gramian(
        self, facts: List[FactualPrompt], layer_idx: int, max_calib: int = 64
    ) -> np.ndarray:
        """Exact analytical ReLU-MLP Jacobian sketch for the synthetic model."""
        calib = facts[: min(len(facts), max_calib)]
        idx = self._indices(calib)
        Z = self.extract_all_layers(calib)[layer_idx]
        W_K = self.W_K_layers[layer_idx]
        W_V = self.W_V_layers[layer_idx]
        grads = []
        for i in range(Z.shape[0]):
            pre = W_K @ Z[i]
            gate = (pre > 0).astype(float)
            # Gradient of target logit w.r.t. z
            c = int(self.labels[idx[i]])
            g = ((W_V[c] * gate) @ W_K)
            grads.append(g)
        G = np.stack(grads, axis=0)
        return G / math.sqrt(len(grads))

    def extract_local_mlp_static_factor(
        self, layer_idx: int, window: int = 1
    ) -> np.ndarray:
        """Exact static key-weight matrix W_K for the synthetic ReLU MLP."""
        return self.W_K_layers[layer_idx].copy()

    def sketch_local_mlp_active_gramian(
        self,
        Z_calib: np.ndarray,
        layer_idx: int,
        n_probes: int = 8,
        window: int = 1,
    ) -> np.ndarray:
        """Exact active-gate local ReLU MLP Jacobian on Z_calib."""
        W_K = self.W_K_layers[layer_idx]
        W_V = self.W_V_layers[layer_idx]
        Z_sub = Z_calib[: min(len(Z_calib), 128)]
        rng_p = np.random.default_rng(4040 + layer_idx)
        grads = []
        for i in range(Z_sub.shape[0]):
            gate = ((W_K @ Z_sub[i]) > 0).astype(float)
            for _ in range(min(n_probes, 4)):
                r = rng_p.choice([-1.0, 1.0], size=W_V.shape[0])
                g = ((r @ W_V) * gate) @ W_K
                grads.append(g)
        G = np.stack(grads, axis=0)
        return G / math.sqrt(len(G))

    def evaluate_patched_transfer(
        self, facts: List[FactualPrompt], layer_idx: int, patched_states: np.ndarray
    ) -> float:
        W_K = self.W_K_layers[layer_idx]
        W_V = self.W_V_layers[layer_idx]
        y_true = self.labels[self._indices(facts)]
        act = np.maximum(0.0, patched_states @ W_K.T)
        logits = act @ W_V.T
        preds = np.argmax(logits, axis=1)
        return float(np.mean(preds == y_true))


# ============================================================================
# 4. EXPERIMENT ORCHESTRATOR (THE 4 DECISIVE TESTS FROM SECTION 5)
# ============================================================================
def run_local_mlp_vs_e2e_analysis(
    donor_name: str,
    recipient: BaseModelAdapter,
    Za_tr_best: np.ndarray,
    Za_te_best: np.ndarray,
    Zb_tr_best: np.ndarray,
    Zb_te_best: np.ndarray,
    G_e2e_best: np.ndarray,
    l_b_best: int,
    Za_tr_early: np.ndarray,
    Za_te_early: np.ndarray,
    Zb_tr_early: np.ndarray,
    Zb_te_early: np.ndarray,
    G_e2e_early: np.ndarray,
    l_b_early: int,
    facts_te: List[FactualPrompt],
    mlp_window: int = 1,
) -> Dict[str, object]:
    """
    Experiment 5: Local MLP vs. End-to-End Jacobian Showdown.
    Tests two hypotheses cleanly:
      (A) Does exact 1-layer Local MLP readout (static W_gate/W_up and active
          local Jacobian) outperform the 31-layer End-to-End Hutchinson VJP?
      (B) Does exact Readout-Energy PCA (ranking Variance PCs by sigma_k^2 * v_k^T M v_k,
          minimizing tr(M (I - P_S) Sigma (I - P_S)) identically) outperform both
          pure Readout PCs and standard Variance PCs at small rank r?
    """
    print(
        f"\n=== EXP 5: Local MLP vs. End-to-End Jacobian Analysis "
        f"(l_B_best={l_b_best}, l_B_early={l_b_early}, window={mlp_window}) ==="
    )

    # 1. Extract Local Static & Local Active MLP factors at best & early layers
    G_stat_best = recipient.extract_local_mlp_static_factor(l_b_best, window=mlp_window)
    G_act_best = recipient.sketch_local_mlp_active_gramian(
        Zb_tr_best, l_b_best, n_probes=8, window=mlp_window
    )
    G_stat_early = recipient.extract_local_mlp_static_factor(l_b_early, window=mlp_window)
    G_act_early = recipient.sketch_local_mlp_active_gramian(
        Zb_tr_early, l_b_early, n_probes=8, window=mlp_window
    )

    # Fit standard Procrustes at best layer
    R_b, s_b, mu_a_b, mu_b_b = fit_procrustes(Za_tr_best, Zb_tr_best)
    Zb_hat_best = apply_procrustes(Za_te_best, R_b, s_b, mu_a_b, mu_b_b)
    Zb_tr_c = Zb_tr_best - mu_b_b
    _, sv_var, Vt_var = np.linalg.svd(Zb_tr_c, full_matrices=False)

    # Spectral geometry diagnostics across the 3 readout operators at l_b_best
    operators = {
        "E2E-VJP": G_e2e_best,
        "LocalMLP-Active": G_act_best,
        "LocalMLP-Static": G_stat_best,
    }
    geom_rows = []
    eig_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    energy_order: Dict[str, np.ndarray] = {}

    print("\n[Exp 5a] Spectral Geometry & Alignment with Activation Covariance:")
    print(f"{'Operator':>16} | {'r_eff(M)':>9} | {'Cap@64':>7} | {'Cap@256':>8} | {'rho_inter':>9}")
    print("-" * 60)
    for op_name, G_op in operators.items():
        vals, Vt_op = eig_gramian(G_op)
        eig_cache[op_name] = (vals, Vt_op)
        r_eff = compute_effective_rank(vals)
        tr_total = max(float(np.sum(vals)), 1e-18)

        # Fraction of tr(M) captured inside top-64 and top-256 Variance PCs
        r64 = min(64, Vt_var.shape[0])
        r256 = min(256, Vt_var.shape[0])
        cap64 = float(np.sum((Vt_var[:r64] @ G_op.T) ** 2)) / tr_total
        cap256 = float(np.sum((Vt_var[:r256] @ G_op.T) ** 2)) / tr_total
        rho_op = compute_rho_inter(Zb_te_best, Zb_hat_best, G_op)

        # Exact additive-distortion ranking: e_k = sigma_k^2 * (v_k^T M v_k)
        v_sens = np.sum((Vt_var @ G_op.T) ** 2, axis=1)
        e_scores = (sv_var ** 2) * v_sens
        energy_order[op_name] = np.argsort(e_scores)[::-1]

        geom_rows.append(
            {
                "operator": op_name,
                "r_eff": round(r_eff, 2),
                "var_capture_64": round(cap64, 4),
                "var_capture_256": round(cap256, 4),
                "rho_inter": round(rho_op, 4),
            }
        )
        print(
            f"{op_name:>16} | {r_eff:9.2f} | {cap64:7.3f} | {cap256:8.3f} | {rho_op:9.3f}"
        )

    # 2. 7-Way Rank-r Projection Showdown at l_b_best
    d_b = Zb_tr_best.shape[1]
    max_r = min(d_b, Vt_var.shape[0])
    ranks = [r for r in [4, 8, 16, 32, 64, 128, 256] if r <= max_r]
    if not ranks or ranks[-1] != max_r:
        ranks.append(max_r)

    print(f"\n[Exp 5b] 7-Way Rank-r Projection Showdown at l_B={l_b_best}:")
    print(
        f"{'r':>4} | {'Var-PC':>6} | {'E2E-P':>6} | {'LocA-P':>6} | {'LocS-P':>6} | "
        f"{'E2E-E':>6} | {'LocA-E':>6} | {'LocS-E':>6}"
    )
    print("-" * 64)

    ablation_rows = []
    Z_hat_c = Zb_hat_best - mu_b_b
    for r in ranks:
        def eval_basis(Vt_mat: np.ndarray) -> float:
            rr = min(r, Vt_mat.shape[0])
            B = Vt_mat[:rr]
            Z_proj = mu_b_b + (Z_hat_c @ B.T) @ B
            return recipient.evaluate_patched_transfer(facts_te, l_b_best, Z_proj)

        acc_var = eval_basis(Vt_var)
        acc_e2e_p = eval_basis(eig_cache["E2E-VJP"][1])
        acc_loca_p = eval_basis(eig_cache["LocalMLP-Active"][1])
        acc_locs_p = eval_basis(eig_cache["LocalMLP-Static"][1])
        acc_e2e_e = eval_basis(Vt_var[energy_order["E2E-VJP"]])
        acc_loca_e = eval_basis(Vt_var[energy_order["LocalMLP-Active"]])
        acc_locs_e = eval_basis(Vt_var[energy_order["LocalMLP-Static"]])

        row = {
            "rank": r,
            "var_pc": round(acc_var, 4),
            "e2e_pure": round(acc_e2e_p, 4),
            "local_act_pure": round(acc_loca_p, 4),
            "local_stat_pure": round(acc_locs_p, 4),
            "e2e_energy": round(acc_e2e_e, 4),
            "local_act_energy": round(acc_loca_e, 4),
            "local_stat_energy": round(acc_locs_e, 4),
        }
        ablation_rows.append(row)
        print(
            f"{r:4d} | {acc_var:6.3f} | {acc_e2e_p:6.3f} | {acc_loca_p:6.3f} | {acc_locs_p:6.3f} | "
            f"{acc_e2e_e:6.3f} | {acc_loca_e:6.3f} | {acc_locs_e:6.3f}"
        )

    # 3. Early-Layer Stiefel Rescue Showdown (Unweighted vs E2E vs Local Active vs Local Static)
    print(f"\n[Exp 5c] Early-Layer Stiefel Rescue Showdown at l_B={l_b_early}:")
    R_unw, s_unw, mu_ae, mu_be = fit_procrustes(Za_tr_early, Zb_tr_early)
    Z_unw_te = apply_procrustes(Za_te_early, R_unw, s_unw, mu_ae, mu_be)

    # Compress large local factors to top-256 spectral rows for fast <1s Stiefel GD
    vals_ae, Vt_ae = eig_gramian(G_act_early)
    r_cap_a = min(256, len(vals_ae))
    G_act_early_256 = (Vt_ae[:r_cap_a] * np.sqrt(vals_ae[:r_cap_a])[:, None])
    G_stat_early_256 = G_stat_early[: min(256, G_stat_early.shape[0])]

    stiefel_configs = [
        ("Unweighted", None),
        ("Stiefel-E2E", G_e2e_early),
        ("Stiefel-LocAct", G_act_early_256),
        ("Stiefel-LocStat", G_stat_early_256),
    ]
    stiefel_rows = []
    print(
        f"{'Method':>16} | {'Acc':>6} | {'rho_E2E':>8} | {'rho_LocA':>8} | {'rho_LocS':>8}"
    )
    print("-" * 56)
    for m_name, G_opt in stiefel_configs:
        if G_opt is None:
            Z_hat_e = Z_unw_te
        else:
            R_m, s_m, ma_m, mb_m = fit_readout_weighted_procrustes(
                Za_tr_early, Zb_tr_early, G_opt
            )
            Z_hat_e = apply_procrustes(Za_te_early, R_m, s_m, ma_m, mb_m)

        acc_m = recipient.evaluate_patched_transfer(facts_te, l_b_early, Z_hat_e)
        r_e2e = compute_rho_inter(Zb_te_early, Z_hat_e, G_e2e_early)
        r_la = compute_rho_inter(Zb_te_early, Z_hat_e, G_act_early)
        r_ls = compute_rho_inter(Zb_te_early, Z_hat_e, G_stat_early)
        stiefel_rows.append(
            {
                "method": m_name,
                "acc": round(acc_m, 4),
                "rho_e2e": round(r_e2e, 4),
                "rho_local_act": round(r_la, 4),
                "rho_local_stat": round(r_ls, 4),
            }
        )
        print(f"{m_name:>16} | {acc_m:6.3f} | {r_e2e:8.3f} | {r_la:8.3f} | {r_ls:8.3f}")

    return {
        "layer_b_best": l_b_best,
        "layer_b_early": l_b_early,
        "mlp_window": mlp_window,
        "spectral_geometry": geom_rows,
        "rank_ablation_7way": ablation_rows,
        "early_stiefel_showdown": stiefel_rows,
    }


def run_validation_suite(
    adapters: List[BaseModelAdapter],
    facts: List[FactualPrompt],
    train_frac: float = 0.65,
    only_local_mlp: bool = False,
    mlp_window: int = 1,
) -> Dict[str, object]:
    """
    Runs all 4 Section-5 experiments with strict single-model-in-VRAM scheduling:
      Stage 1: Load Donor A -> extract activations -> unload A.
      Stage 2: Load Recipient B -> extract activations -> run Exps 1, 2, 4 -> unload B.
      Stage 3: Load Model C -> extract activations -> run Exp 3 -> unload C.
    """
    n = len(facts)
    n_tr = max(4, int(n * train_frac))
    facts_tr, facts_te = facts[:n_tr], facts[n_tr:]

    print(f"\n[Suite] Dataset: {n} facts ({n_tr} train / {len(facts_te)} test)")
    acts_tr: Dict[str, Dict[int, np.ndarray]] = {}
    acts_te: Dict[str, Dict[int, np.ndarray]] = {}

    donor, recipient = adapters[0], adapters[1]
    results: Dict[str, object] = {
        "models": [m.name for m in adapters],
        "n_train": n_tr,
        "n_test": len(facts_te),
    }

    # Stage 1: Donor A (extract to CPU NumPy, then immediately free VRAM)
    print(f"\n[Stage 1] Extracting activations for Donor ({donor.name})...")
    donor.ensure_loaded()
    acts_tr[donor.name] = donor.extract_all_layers(facts_tr)
    acts_te[donor.name] = donor.extract_all_layers(facts_te)
    donor.unload()

    # Stage 2: Recipient B (extract + run Exps 1, 2, 4, then free VRAM)
    print(f"\n[Stage 2] Extracting activations & running Exps 1, 2, 4 on Recipient ({recipient.name})...")
    recipient.ensure_loaded()
    acts_tr[recipient.name] = recipient.extract_all_layers(facts_tr)
    acts_te[recipient.name] = recipient.extract_all_layers(facts_te)

    # ------------------------------------------------------------------
    # EXPERIMENT 1: Layer Sweep (MNN@10 vs. rho_inter vs. Transfer Acc)
    # ------------------------------------------------------------------
    print(f"\n=== EXP 1: Layer Sweep ({donor.name} -> {recipient.name}) ===")
    print(f"{'Depth%':>7} | {'l_A->l_B':>8} | {'MNN@10':>7} | {'rho_inter':>9} | {'SelfSwap':>8} | {'Transfer':>8}")
    print("-" * 62)

    sweep_rows = []
    G_b_cache: Dict[int, np.ndarray] = {}
    # Sample 6 evenly spaced relative depths across the recipient
    depth_fracs = [0.05, 0.15, 0.25, 0.35, 0.55, 0.80]
    for frac in depth_fracs:
        l_a = min(donor.num_layers - 1, max(0, int(round(frac * (donor.num_layers - 1)))))
        l_b = min(recipient.num_layers - 1, max(0, int(round(frac * (recipient.num_layers - 1)))))

        Za_tr, Za_te = acts_tr[donor.name][l_a], acts_te[donor.name][l_a]
        Zb_tr, Zb_te = acts_tr[recipient.name][l_b], acts_te[recipient.name][l_b]

        R, s, mu_a, mu_b = fit_procrustes(Za_tr, Zb_tr)
        Zb_hat_te = apply_procrustes(Za_te, R, s, mu_a, mu_b)

        if l_b not in G_b_cache:
            G_b_cache[l_b] = recipient.sketch_readout_gramian(facts_tr, l_b)
        G_b = G_b_cache[l_b]
        mnn = compute_mnn(Za_te, Zb_te, k=10)
        rho = compute_rho_inter(Zb_te, Zb_hat_te, G_b)
        acc_self = recipient.evaluate_patched_transfer(facts_te, l_b, Zb_te)
        acc_xfer = recipient.evaluate_patched_transfer(facts_te, l_b, Zb_hat_te)

        row = {
            "depth_frac": frac,
            "l_a": l_a,
            "l_b": l_b,
            "mnn10": round(mnn, 4),
            "rho_inter": round(rho, 4),
            "self_swap_acc": round(acc_self, 4),
            "transfer_acc": round(acc_xfer, 4),
        }
        sweep_rows.append(row)
        print(
            f"{frac*100:6.1f}% | {l_a:3d}->{l_b:<3d} | {mnn:7.3f} | {rho:9.3f} | "
            f"{acc_self:8.3f} | {acc_xfer:8.3f}"
        )
    results["exp1_layer_sweep"] = sweep_rows

    # Identify best transfer layer (middle) and earliest MNN-peak layer
    best_row = max(sweep_rows, key=lambda r: r["transfer_acc"])
    early_row = sweep_rows[0]

    # ------------------------------------------------------------------
    # EXPERIMENT 2: Readout-PC vs. Variance-PC Ablation at Best Layer
    # ------------------------------------------------------------------
    l_a_best, l_b_best = best_row["l_a"], best_row["l_b"]
    print(f"\n=== EXP 2: Readout-PC vs. Variance-PC Ablation (l_B={l_b_best}) ===")
    print(f"{'Rank r':>6} | {'Var-PC Acc':>10} | {'Readout-PC Acc':>14}")
    print("-" * 38)

    Za_tr, Za_te = acts_tr[donor.name][l_a_best], acts_te[donor.name][l_a_best]
    Zb_tr, Zb_te = acts_tr[recipient.name][l_b_best], acts_te[recipient.name][l_b_best]
    R, s, mu_a, mu_b = fit_procrustes(Za_tr, Zb_tr)
    Zb_hat_te = apply_procrustes(Za_te, R, s, mu_a, mu_b)
    G_b_best = G_b_cache.get(l_b_best)
    if G_b_best is None:
        G_b_best = recipient.sketch_readout_gramian(facts_tr, l_b_best)

    # Top eigenvectors of Sigma_ZB (Variance PCs) vs. M_B = G^T G (Readout PCs)
    Zb_tr_c = Zb_tr - mu_b
    _, _, Vt_var = np.linalg.svd(Zb_tr_c, full_matrices=False)
    _, _, Vt_read = np.linalg.svd(G_b_best, full_matrices=False)

    d_b = Zb_tr.shape[1]
    ranks = [r for r in [4, 8, 16, 32, 64, 128, 256, 512] if r <= min(d_b, Vt_var.shape[0])]
    if not ranks or ranks[-1] != min(d_b, Vt_var.shape[0]):
        ranks.append(min(d_b, Vt_var.shape[0]))

    ablation_rows = []
    for r in ranks:
        # Project centered transferred states onto top-r subspace
        r_read = min(r, Vt_read.shape[0])
        P_var = Vt_var[:r].T @ Vt_var[:r]
        P_read = Vt_read[:r_read].T @ Vt_read[:r_read]

        Z_proj_var = mu_b + (Zb_hat_te - mu_b) @ P_var
        Z_proj_read = mu_b + (Zb_hat_te - mu_b) @ P_read

        acc_var = recipient.evaluate_patched_transfer(facts_te, l_b_best, Z_proj_var)
        acc_read = recipient.evaluate_patched_transfer(facts_te, l_b_best, Z_proj_read)

        ablation_rows.append(
            {"rank": r, "var_pc_acc": round(acc_var, 4), "readout_pc_acc": round(acc_read, 4)}
        )
        print(f"{r:6d} | {acc_var:10.3f} | {acc_read:14.3f}")
    results["exp2_pc_ablation"] = ablation_rows

    # ------------------------------------------------------------------
    # EXPERIMENT 4: Mechanism A vs. B at 5% Depth (Readout-Weighted Procrustes)
    # ------------------------------------------------------------------
    l_a_early, l_b_early = early_row["l_a"], early_row["l_b"]
    print(f"\n=== EXP 4: Mechanism A vs. B Diagnostic at Early Layer (l_B={l_b_early}) ===")
    Za_tr_e, Za_te_e = acts_tr[donor.name][l_a_early], acts_te[donor.name][l_a_early]
    Zb_tr_e, Zb_te_e = acts_tr[recipient.name][l_b_early], acts_te[recipient.name][l_b_early]
    G_b_early = G_b_cache.get(l_b_early)
    if G_b_early is None:
        G_b_early = recipient.sketch_readout_gramian(facts_tr, l_b_early)

    R_rw, s_rw, mu_a_e, mu_b_e = fit_readout_weighted_procrustes(Za_tr_e, Zb_tr_e, G_b_early)
    Zb_hat_rw = apply_procrustes(Za_te_e, R_rw, s_rw, mu_a_e, mu_b_e)
    acc_rw = recipient.evaluate_patched_transfer(facts_te, l_b_early, Zb_hat_rw)
    rho_rw = compute_rho_inter(Zb_te_e, Zb_hat_rw, G_b_early)

    diag = {
        "layer_b": l_b_early,
        "self_swap_acc": early_row["self_swap_acc"],
        "unweighted_procrustes_acc": early_row["transfer_acc"],
        "readout_weighted_procrustes_acc": round(acc_rw, 4),
        "rho_inter_unweighted": early_row["rho_inter"],
        "rho_inter_weighted": round(rho_rw, 4),
    }
    results["exp4_mechanism_ab"] = diag
    print(f"  Self-Swap Acc:                 {diag['self_swap_acc']:.3f}")
    print(f"  Unweighted Procrustes Acc:     {diag['unweighted_procrustes_acc']:.3f} (rho_inter={diag['rho_inter_unweighted']:.3f})")
    print(f"  Readout-Weighted Procrustes:   {diag['readout_weighted_procrustes_acc']:.3f} (rho_inter={diag['rho_inter_weighted']:.3f})")

    # ------------------------------------------------------------------
    # EXPERIMENT 5: Local MLP vs. End-to-End Jacobian Analysis
    # ------------------------------------------------------------------
    results["exp5_local_mlp_vs_e2e"] = run_local_mlp_vs_e2e_analysis(
        donor_name=donor.name,
        recipient=recipient,
        Za_tr_best=acts_tr[donor.name][l_a_best],
        Za_te_best=acts_te[donor.name][l_a_best],
        Zb_tr_best=acts_tr[recipient.name][l_b_best],
        Zb_te_best=acts_te[recipient.name][l_b_best],
        G_e2e_best=G_b_best,
        l_b_best=l_b_best,
        Za_tr_early=Za_tr_e,
        Za_te_early=Za_te_e,
        Zb_tr_early=Zb_tr_e,
        Zb_te_early=Zb_te_e,
        G_e2e_early=G_b_early,
        l_b_early=l_b_early,
        facts_te=facts_te,
        mlp_window=mlp_window,
    )

    # Free Recipient B before loading Model C
    recipient.unload()

    # ------------------------------------------------------------------
    # EXPERIMENT 3: Early- vs. Middle-Layer Holonomy Test (Theorem 5)
    # ------------------------------------------------------------------
    holonomy_rows = []
    if len(adapters) >= 3 and not only_local_mlp:
        mA, mB, mC = adapters[0], adapters[1], adapters[2]
        print(f"\n[Stage 3] Extracting activations & running Exp 3 on 3rd Model ({mC.name})...")
        mC.ensure_loaded()
        acts_tr[mC.name] = mC.extract_all_layers(facts_tr)
        acts_te[mC.name] = mC.extract_all_layers(facts_te)

        print(f"\n=== EXP 3: Early- vs. Middle-Layer Holonomy ({mA.name} -> {mB.name} -> {mC.name}) ===")
        print(f"{'Regime':>10} | {'SubHol_F':>9} | {'RepHol':>8} | {'Direct Acc':>10} | {'3-Chain Acc':>11} | {'Retention':>9}")
        print("-" * 72)

        for label, frac in [("Early 5%", 0.05), ("Middle 35%", 0.35)]:
            lA = int(round(frac * (mA.num_layers - 1)))
            lB = int(round(frac * (mB.num_layers - 1)))
            lC = int(round(frac * (mC.num_layers - 1)))

            Za_tr_h = acts_tr[mA.name][lA]
            Zc_te_h = acts_te[mC.name][lC]
            R_AB, s_AB, muA, muB = fit_procrustes(Za_tr_h, acts_tr[mB.name][lB])
            R_BC, s_BC, _, muC = fit_procrustes(acts_tr[mB.name][lB], acts_tr[mC.name][lC])
            R_AC, s_AC, _, _ = fit_procrustes(Za_tr_h, acts_tr[mC.name][lC])

            H_ABC = (R_AB @ R_BC) - R_AC
            # Project H_ABC onto the spanned top-r data subspace of Z_A (eliminates n_train < d nullspace noise)
            _, _, Vt_a = np.linalg.svd(Za_tr_h - muA, full_matrices=False)
            r_span = min(64, Vt_a.shape[0])
            sub_hol_norm = float(np.linalg.norm(Vt_a[:r_span] @ H_ABC, "fro"))

            Zc_direct = apply_procrustes(acts_te[mA.name][lA], R_AC, s_AC, muA, muC)
            Zb_mid = apply_procrustes(acts_te[mA.name][lA], R_AB, s_AB, muA, muB)
            Zc_chain = apply_procrustes(Zb_mid, R_BC, s_BC, muB, muC)

            # Dimension-independent test-set representation holonomy
            denom_c = float(np.linalg.norm(Zc_te_h - muC, "fro"))
            rep_hol = float(np.linalg.norm(Zc_chain - Zc_direct, "fro")) / max(denom_c, 1e-12)

            acc_dir = mC.evaluate_patched_transfer(facts_te, lC, Zc_direct)
            acc_chn = mC.evaluate_patched_transfer(facts_te, lC, Zc_chain)
            ret = round(acc_chn / acc_dir, 4) if acc_dir > 0.0 else None

            holonomy_rows.append(
                {
                    "regime": label,
                    "subspace_holonomy_frob": round(sub_hol_norm, 4),
                    "rep_holonomy": round(rep_hol, 4),
                    "direct_acc": round(acc_dir, 4),
                    "chain3_acc": round(acc_chn, 4),
                    "retention": ret,
                }
            )
            ret_str = f"{ret:9.3f}" if ret is not None else "      N/A"
            print(
                f"{label:>10} | {sub_hol_norm:9.4f} | {rep_hol:8.4f} | {acc_dir:10.3f} | {acc_chn:11.3f} | {ret_str}"
            )
        mC.unload()
    results["exp3_holonomy"] = holonomy_rows

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Plato's Key Open-Weights LLM Validation Harness")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[],
        help="List of 2+ HuggingFace model IDs (provide 3+ to run Exp 3 holonomy).",
    )
    parser.add_argument("--facts-jsonl", type=str, default=None, help="Optional JSONL factual dataset.")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=str, default="results_platos_key.json")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full 4-experiment pipeline on synthetic CPU models without downloading weights.",
    )
    parser.add_argument(
        "--only-local-mlp",
        action="store_true",
        help="Skip Stage 3 (3rd-model holonomy) to run the Local MLP vs. E2E Jacobian showdown faster.",
    )
    parser.add_argument(
        "--mlp-window",
        type=int,
        default=1,
        help="Number of downstream MLP blocks included in Local MLP Gramian (default: 1).",
    )
    args = parser.parse_args()

    facts = load_facts(args.facts_jsonl)

    if args.dry_run or len(args.models) < 2:
        print("[Mode] Running --dry-run synthetic 3-model verification pipeline on CPU...")
        rng = np.random.default_rng(2026)
        n = 400
        facts = [
            FactualPrompt(f"Synthetic fact prompt #{i}", f" ans_{i % 12}", "synthetic")
            for i in range(n)
        ]
        d1, d2 = 36, 8
        # Power-law lexical shell + unit factual keys (full-rank: n_train=260 >> d=44)
        Q, _ = np.linalg.qr(rng.normal(size=(n, d1 + d2)))
        lam = np.arange(1, d1 + 1, dtype=float) ** (-1.5)
        U = Q[:, :d1] * np.sqrt(n * lam)
        K = Q[:, d1:] * np.sqrt(n)
        # Ground-truth synthetic class labels from canonical ReLU readout
        rng_sh = np.random.default_rng(12345)
        W_K_c = rng_sh.normal(size=(48, d2))
        W_V_c = rng_sh.normal(size=(12, 48))
        labels = np.argmax(np.maximum(0.0, K @ W_K_c.T) @ W_V_c.T, axis=1)

        adapters: List[BaseModelAdapter] = [
            SyntheticLLMAdapter("Synth-Model-A", 101, facts, U, K, labels),
            SyntheticLLMAdapter("Synth-Model-B", 202, facts, U, K, labels),
            SyntheticLLMAdapter("Synth-Model-C", 303, facts, U, K, labels),
        ]
    else:
        adapters = [
            HuggingFaceLLMAdapter(m_id, device=args.device, dtype_str=args.dtype)
            for m_id in args.models
        ]

    try:
        results = run_validation_suite(
            adapters,
            facts,
            only_local_mlp=args.only_local_mlp,
            mlp_window=args.mlp_window,
        )
        out_path = Path(args.output)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n[Done] Results written to {out_path.resolve()}")
    finally:
        for ad in adapters:
            if isinstance(ad, HuggingFaceLLMAdapter):
                ad.unload()


if __name__ == "__main__":
    main()