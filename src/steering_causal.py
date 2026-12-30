# CODE REVIEW: PENDING
"""Backend for the unified CAUSAL cross-lingual steering experiment (scripts/07).

ONE intervention, TWO read-outs. The intervention is identical for both: add
`alpha * S_e * unit` to the residual stream at the layers immediately BELOW the
target layer (`inject_layers_below(target)`), with 5 same-norm controls
(same/cross/mismatched/random/opposite); mismatched/random each average
`N_CONTROL_DIRS` directions. Only the read-out differs:

  representation (§3b): forward over a target-language neutral story with the
      vector injected, read the target-layer mean-pooled activation -> probe
      Delta P(e) + centroid movement. The perturbation passes through real
      transformer layers before the read, so this is the CAUSAL (representation)
      counterpart of the post-hoc 06_steering_pilot.

  generation (§4): inject during `model.generate`, let the model continue the
      neutral story, then re-extract the GENERATED text's target-layer activation
      (bare text, skip=0 — matching step 02) and read the probe Delta P(e), plus
      language retention and trigram-repetition fluency, plus an optional NIM LLM
      judge.

Both read-outs reuse `ActivationExtractor` (identical to step 02 / the probe's
training distribution) and `EmotionSteerer._register_addend_hooks`, so they are
directly comparable to each other and to the pilot. Heavy logic lives here;
scripts/07 stays a thin CLI + report wrapper, per project convention.
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# 8 emotions spanning the valence x arousal plane (2 per quadrant), so we can
# probe fine-grained emotion vs coarse valence transfer.
DEFAULT_EMOTIONS: List[str] = [
    "enthusiastic", "happy", "calm", "grateful",   # positive (high/low arousal)
    "angry", "afraid", "sad", "gloomy",            # negative (high/low arousal)
]
STEERED_CONDITIONS: List[str] = ["same", "cross", "mismatched", "random", "opposite"]
ALPHAS_GEN: List[float] = [0.25, 0.5, 1.0]            # generation (expensive)
ALPHAS_REP: List[float] = [0.0, 0.1, 0.25, 0.5, 1.0]  # representation (cheap forward)
N_CONTROL_DIRS: int = 3                               # dirs averaged for mismatched/random


# --------------------------------------------------------------------------- #
# instruments + control directions (shared by both read-outs)
# --------------------------------------------------------------------------- #
def load_steering_instruments(language: str, tag: str):
    """probe + standardizer + centroids for a target language, or None if missing."""
    import joblib
    from .analysis_utils import instruments_dir

    inst = instruments_dir(language, tag)
    cen_p, probe_p, std_p = inst / "centroids.npz", inst / "probe.joblib", inst / "probe_standardizer.npz"
    if not (cen_p.exists() and probe_p.exists() and std_p.exists()):
        return None
    cen = np.load(cen_p, allow_pickle=True)
    classes = [str(c) for c in cen["classes"]]
    centroids = cen["centroids"].astype(np.float64)
    cen_by_e = {c: centroids[i] for i, c in enumerate(classes)}
    probe = joblib.load(probe_p)
    std = np.load(std_p, allow_pickle=True)
    return {
        "centroids": cen_by_e,
        "neutral_centroid": cen_by_e.get("neutral"),
        "global_mean": cen["train_global_mean"].astype(np.float64),
        "clf": probe["clf"],
        "std_mean": std["mean"].astype(np.float64),
        "std_std": std["std"].astype(np.float64),
        "probe_classes": [str(c) for c in probe["classes"]],
    }


def predict_proba(clf, mean, sd, X: np.ndarray) -> np.ndarray:
    return clf.predict_proba((np.asarray(X, dtype=np.float64) - mean) / sd)


def cos_to_centroid(points: np.ndarray, centroid: np.ndarray, gmean: np.ndarray) -> float:
    s = points - gmean
    c = (centroid - gmean) / (np.linalg.norm(centroid - gmean) + 1e-8)
    sn = s / (np.linalg.norm(s, axis=1, keepdims=True) + 1e-8)
    return float((sn @ c).mean())


def aligned_source_vectors(src_vec: Dict[str, np.ndarray], tgt_vec: Dict[str, np.ndarray],
                           emotions: List[str], method: str = "ridge", lam: float = 1.0,
                           fit_emotions: Optional[List[str]] = None,
                           loo: bool = True) -> Dict[str, np.ndarray]:
    """Linear alignment of source (e.g. en) emotion vectors into the target
    language's space.

    With `loo=True` (default), for each emotion e in `emotions`, fit a map on the
    OTHER emotions' (source -> target) vector pairs and apply it to the held-out
    source vector v_e^src. Holding e out keeps it honest: the map must generalize
    the en<->target geometry, not memorize e (else it would trivially reproduce
    the same-language vector). With `loo=False`, the map is fitted on the full
    pool INCLUDING e — this mirrors the paper repo's probe-side rigid alignment
    (12_procrustes_transfer_eval.py), which fits on all training-split emotion
    centroids and evaluates on held-out instances; it answers "is the
    training-estimated rigid map causally usable", not "does the map generalize
    across emotions". `fit_emotions` is the pool to fit on (default `emotions`);
    pass the full vector set (e.g. all 20) so the map has enough pairs even when
    you only steer a small subset. Returns {e: unit aligned vector} for the
    injected 'cross' direction.

    method:
      'ridge'           — linear map via kernel/dual ridge (robust when #emotions < hidden).
      'procrustes'      — orthogonal map R = U Vᵀ from full SVD(Aᵀ B). NOTE: with
                          k << H the problem is underdetermined and the full SVD's
                          null-space completion applies an ARBITRARY rotation to any
                          component of x outside the anchor span.
      'procrustes_span' — probe-parity rotation (mirrors procrustes_low_rank in the
                          paper repo's 12_procrustes_transfer_eval.py): SVD restricted
                          to the union span of the anchor rows, IDENTITY on the null
                          space, so out-of-span components pass through unrotated.
                          Also O(H·k²) instead of O(H³).
    """
    pool = fit_emotions if fit_emotions is not None else emotions
    out: Dict[str, np.ndarray] = {}
    for e in emotions:
        others = [o for o in pool if o != e] if loo else list(pool)
        A = np.stack([src_vec[o] for o in others]).astype(np.float64)   # (k, H)
        B = np.stack([tgt_vec[o] for o in others]).astype(np.float64)   # (k, H)
        x = np.asarray(src_vec[e], dtype=np.float64)                    # (H,)
        if method == "procrustes":
            U, _, Vt = np.linalg.svd(A.T @ B, full_matrices=False)
            m = x @ (U @ Vt)
        elif method == "procrustes_span":
            # R_full = Q R_low Qᵀ + (I − Q Qᵀ);  x @ R_full computed without
            # materialising the H×H matrix (same math as procrustes_low_rank).
            Q, _ = np.linalg.qr(np.vstack([A, B]).T)                    # (H, r), r <= 2k
            U, _, Vt = np.linalg.svd((A @ Q).T @ (B @ Q), full_matrices=False)
            R_low = U @ Vt                                              # (r, r)
            xQ = x @ Q
            m = xQ @ R_low @ Q.T + (x - xQ @ Q.T)
        elif method == "ridge":
            # dual form: W = Aᵀ(AAᵀ+λI)⁻¹B, so x·W = (A x)·(AAᵀ+λI)⁻¹B — only a k×k solve.
            K = A @ A.T                                                 # (k, k)
            coef = np.linalg.solve(K + lam * np.eye(len(others)), B)    # (k, H)
            m = (A @ x) @ coef                                          # (H,)
        else:
            raise ValueError(f"unknown align method '{method}' (expected ridge|procrustes|procrustes_span)")
        out[e] = (m / (np.linalg.norm(m) + 1e-8)).astype(np.float32)
    return out


def build_control_dirs(e: str, emotions: List[str], src_vec: Dict[str, np.ndarray],
                       tgt_vec: Dict[str, np.ndarray], rand_dirs: np.ndarray,
                       rng: np.random.Generator, n_dirs: int) -> Dict[str, np.ndarray]:
    """Return {condition -> (D, hidden) unit directions} for one emotion.

    same/cross/opposite are single directions (D=1); mismatched/random average
    `n_dirs` directions (D=n_dirs) to lower control variance. Every direction is
    unit norm, so `alpha * S_e * dir` gives all conditions the same magnitude."""
    others = [ep for ep in emotions if ep != e]
    k = min(n_dirs, len(others))
    # A run that steers a single emotion has no other emotion to mismatch against.
    mism = (np.stack([src_vec[ep] for ep in rng.choice(others, k, replace=False)]) if k
            else np.zeros((0, src_vec[e].shape[0]), dtype=np.float32))
    return {
        "same": tgt_vec[e][None, :],
        "cross": src_vec[e][None, :],
        "mismatched": mism,
        "random": rand_dirs,
        "opposite": -src_vec[e][None, :],
    }


# --------------------------------------------------------------------------- #
# continuation prompts + step-02 neutral activations (read-out inputs)
# --------------------------------------------------------------------------- #
def _load_clean_seed_rows(language: str, seed_dir: str | Path) -> List[dict]:
    path = Path(seed_dir) / f"neutral_continuation_seeds_{language}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"No clean neutral seed file for '{language}': {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    rows = [r for r in rows if str(r.get("emotion")) == "neutral" and (r.get("text") or "").strip()]
    if not rows:
        raise ValueError(f"No neutral rows with text in clean seed file for '{language}': {path}")
    return rows


def _sample_seed_rows(rows: List[dict], n_rows: int, seed: int = 42) -> List[dict]:
    rows = sorted(rows, key=lambda r: str(r.get("id")))
    if n_rows <= 0 or n_rows >= len(rows):
        return rows
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))[:n_rows]
    return [rows[i] for i in sorted(idx)]


def build_continuation_prompts(language: str, n_prompts: int, seed: int = 42,
                               use_whitelist: bool = False,
                               seed_dir: str | Path | None = None) -> List[Tuple[str, str]]:
    """Up to n_prompts (seed_story_id, prompt_text) from the target language's
    valid-split neutral stories, each + its `continuation_instruction`.

    If `seed_dir` is set, read clean neutral seeds from
    `neutral_continuation_seeds_<language>.jsonl` under that directory instead of
    the step-01/01_split valid stories. If `use_whitelist`, restrict the legacy
    seed pool to the low-valence ids in
    `<stories>/seed_whitelist.txt` (produced by `_seed_neutrality_judge.py`,
    Strategy 1 data cleaning) before sampling."""
    from .common import resolve_language_cfg, story_split_path

    cfg = resolve_language_cfg(language)
    instr = cfg.get("continuation_instruction")
    if not instr:
        raise ValueError(f"languages.yaml '{language}' has no 'continuation_instruction'.")
    if seed_dir is not None:
        if use_whitelist:
            raise ValueError("--use_seed_whitelist is only compatible with legacy split-story seeds.")
        neutral = _load_clean_seed_rows(language, seed_dir)
        # Screened clean-seed files are written cleanest-first, so take the first
        # n as a PREFIX (not a random sample). This makes n=30 a true subset of
        # n=200 with matching prompt_idx, so a 30-seed trend run resumes cleanly
        # into the full 200-seed run (resume key is (target, prompt_idx, ...)).
        sampled = neutral if n_prompts <= 0 else neutral[:n_prompts]
        return [(str(r.get("id")), f"{r['text'].strip()}\n\n{instr.strip()}") for r in sampled]
    path = story_split_path(language, "valid")
    if not path.exists():
        raise FileNotFoundError(f"No valid-split stories for '{language}': {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    neutral = [r for r in rows if str(r.get("emotion")) == "neutral" and (r.get("text") or "").strip()]
    if not neutral:
        raise ValueError(f"No valid-split neutral stories for '{language}'.")
    if use_whitelist:
        wl_path = path.parent / "seed_whitelist.txt"
        if not wl_path.exists():
            raise FileNotFoundError(
                f"--use_seed_whitelist set but no whitelist for '{language}': {wl_path}. "
                "Run scripts/_seed_neutrality_judge.py first.")
        allowed = {l.strip() for l in wl_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        neutral = [r for r in neutral if str(r.get("id")) in allowed]
        if not neutral:
            raise ValueError(f"Seed whitelist for '{language}' left 0 neutral seeds ({wl_path}).")
        logger.info("[%s] seed whitelist: %d clean neutral seeds available.", language, len(neutral))
    neutral.sort(key=lambda r: str(r.get("id")))
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(neutral))[: min(n_prompts, len(neutral))]
    out = []
    for i in sorted(idx):
        r = neutral[i]
        out.append((str(r.get("id")), f"{r['text'].strip()}\n\n{instr.strip()}"))
    return out


def load_clean_neutral_texts(language: str, seed_dir: str | Path,
                             max_neutral: int = 0, seed: int = 42):
    """Return (neutral_texts, None) from clean neutral seed JSONL.

    Used by the representation read-out when the generation read-out also uses
    clean continuation seeds. There is no stored step-02 activation reference for
    these synthetic seeds, so the second return value is None.
    """
    rows = _sample_seed_rows(_load_clean_seed_rows(language, seed_dir), max_neutral, seed=seed)
    return [str(r["text"]).strip() for r in rows], None


def load_valid_neutral(model_id: str, language: str, max_neutral: int = 0):
    """Return (neutral_texts, stored_neutral_acts (N, hidden)) from step-02 valid
    outputs — the representation read-out's seed stories + a sanity reference."""
    from .common import activations_dir

    ad = activations_dir(model_id, language)
    texts = json.loads((ad / "texts.valid.json").read_text(encoding="utf-8"))
    labels = json.loads((ad / "labels.valid.json").read_text(encoding="utf-8"))
    acts = np.load(ad / "activations.valid.npy")            # (N, 1, hidden) slim
    mask = np.array([l == "neutral" for l in labels])
    nt = [t for t, m in zip(texts, mask) if m]
    st = acts[mask, 0, :].astype(np.float64)
    if max_neutral > 0:
        nt, st = nt[:max_neutral], st[:max_neutral]
    return nt, st


# --------------------------------------------------------------------------- #
# language retention + fluency (generation read-out, no external deps)
# --------------------------------------------------------------------------- #
_HAN = re.compile(r"[一-鿿㐀-䶿]")
_ARABIC = re.compile(r"[؀-ۿݐ-ݿ]")
_HANGUL = re.compile(r"[ᄀ-ᇿ㄰-㆏가-힯]")
_JAPANESE = re.compile(r"(?:[ぁ-ヿ]|[一-鿿㐀-䶿])")
_ETHIOPIC = re.compile(r"[ሀ-፼ⶀ-ⷿ꬀-ꭟ]")
_SINHALA = re.compile(r"[඀-෿]")
_LATIN = re.compile(r"[A-Za-zÀ-ÿ]")
_ALL_SCRIPT_LETTERS = re.compile(
    r"[A-Za-zÀ-ÿ一-鿿㐀-䶿؀-ۿݐ-ݿᄀ-ᇿ㄰-㆏가-힯ぁ-ヿሀ-፼ⶀ-ⷿ꬀-ꭟ඀-෿]"
)
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_EN_WORDS = {
    "the", "and", "of", "to", "a", "in", "that", "is", "was", "for", "with",
    "as", "his", "her", "he", "she", "it", "on", "be", "at", "by", "this",
    "had", "but", "they", "from", "are", "were", "their", "when",
}
# Per-(Latin-script)-language function words, to separate the target language
# from accidental English drift (the main failure mode when steering a Latin
# target with an English vector). Add a set here when adding a Latin target.
_TARGET_FUNCTION_WORDS = {
    "es": {
        "el", "la", "los", "las", "un", "una", "de", "que", "y", "en", "por", "con",
        "para", "su", "se", "no", "lo", "como", "más", "pero", "del", "al", "es",
        "era", "habia", "había", "sus", "le", "ella", "él", "muy", "cuando",
    },
    "de": {
        "der", "die", "das", "und", "in", "den", "von", "zu", "mit", "sich", "auf",
        "für", "ist", "im", "dem", "nicht", "ein", "eine", "als", "auch", "es", "an",
        "werden", "aus", "er", "hat", "dass", "sie", "nach", "wird", "bei", "war", "um",
    },
    "sw": {
        "na", "ya", "wa", "za", "la", "cha", "vya", "ni", "kwa", "katika", "kwamba",
        "lakini", "au", "wakati", "yake", "hii", "hizo", "ile", "huyu", "alikuwa",
        "kuna", "ambao", "ambaye", "yeye", "kama", "baada", "hadi", "wote", "huo",
    },
    "fr": {
        "le", "la", "les", "un", "une", "des", "de", "du", "et", "en", "dans",
        "que", "qui", "pour", "avec", "sur", "pas", "se", "son", "sa", "ses", "au",
        "aux", "il", "elle", "ils", "elles", "était", "est", "avait", "comme", "mais",
    },
    "pt": {
        "o", "a", "os", "as", "um", "uma", "de", "do", "da", "dos", "das", "e",
        "em", "no", "na", "nos", "nas", "que", "para", "com", "por", "se", "seu",
        "sua", "ele", "ela", "era", "estava", "como", "mas", "ao", "à", "não",
    },
    "it": {
        "il", "lo", "la", "i", "gli", "le", "un", "una", "di", "del", "della", "e",
        "in", "nel", "nella", "che", "per", "con", "su", "non", "si", "suo", "sua",
        "lui", "lei", "era", "stava", "come", "ma", "al", "alla", "anche",
    },
    "nl": {
        "de", "het", "een", "en", "van", "in", "op", "te", "dat", "die", "voor",
        "met", "aan", "niet", "zijn", "haar", "hij", "zij", "ze", "was", "werd",
        "als", "maar", "om", "bij", "uit", "ook", "naar", "door", "had",
    },
    "yo": {
        "àti", "ní", "ti", "sí", "fún", "pẹ̀lú", "pé", "ó", "nígbà", "lẹ́yìn",
        "ṣùgbọ́n", "gẹ́gẹ́", "nítorí", "wọn", "ẹni", "kan", "náà", "lórí", "inú",
        "láti", "kò", "yìí", "àwọn", "rẹ̀", "jẹ́", "ṣe", "nìkan", "nínú",
    },
    "ga": {
        "an", "na", "agus", "ar", "sa", "i", "le", "do", "ó", "go", "gur", "nach",
        "ní", "bhí", "tá", "sé", "sí", "siad", "aige", "aici", "mar", "ach", "nuair",
        "chun", "faoi", "leis", "den", "don", "ina", "amach", "isteach",
    },
}


def _script_ratio(text: str, pat: re.Pattern) -> float:
    letters = _ALL_SCRIPT_LETTERS.findall(text)
    if not letters:
        return 0.0
    return len(pat.findall(text)) / len(letters)


def language_retention(text: str, language: str) -> float:
    """Fraction in [0,1] estimating whether `text` stayed in `language`."""
    text = text or ""
    if not text.strip():
        return 0.0
    if language == "zh":
        return _script_ratio(text, _HAN)
    if language == "ar":
        return _script_ratio(text, _ARABIC)
    if language == "ps":
        return _script_ratio(text, _ARABIC)
    if language == "ko":
        return _script_ratio(text, _HANGUL)
    if language == "ja":
        return _script_ratio(text, _JAPANESE)
    if language == "am":
        return _script_ratio(text, _ETHIOPIC)
    if language == "si":
        return _script_ratio(text, _SINHALA)
    tgt_words = _TARGET_FUNCTION_WORDS.get(language)
    if tgt_words is not None:
        words = [w.lower() for w in _WORD.findall(text)]
        tgt = sum(w in tgt_words for w in words)
        en = sum(w in _EN_WORDS for w in words)
        if tgt + en == 0:
            return _script_ratio(text, _LATIN)          # no function words hit; fall back
        return tgt / (tgt + en)
    return _script_ratio(text, _LATIN)


def repetition_rate(text: str) -> float:
    """Fraction of repeated word trigrams (0 = all distinct, ~1 = collapsed)."""
    words = _WORD.findall((text or "").lower())
    if len(words) < 4:
        return 0.0
    tris = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return 1.0 - (len(set(tris)) / len(tris))


# --------------------------------------------------------------------------- #
# per-target context (shared control dirs => both read-outs use identical controls)
# --------------------------------------------------------------------------- #
@dataclass
class TargetContext:
    language: str
    tgt_vec: Dict[str, np.ndarray]
    S_e: Dict[str, float]
    control_dirs: Dict[str, Dict[str, np.ndarray]]   # emotion -> {cond -> (D, hidden)}
    prompts: List[Tuple[str, str]] = field(default_factory=list)         # generation seeds
    neutral_texts: List[str] = field(default_factory=list)              # representation seeds
    neutral_stored: Optional[np.ndarray] = None                         # step-02 ref
    # Per-layer own-vector directions for the 'same' condition: emotion -> {layer ->
    # unit vec computed AT that layer}. When set, the 'same' injection uses each
    # layer's native vector instead of broadcasting one target-layer vector.
    per_layer_dirs: Optional[Dict[str, Dict[int, np.ndarray]]] = None
    # Setpoint mode: emotion -> {layer -> natural relative projection rho} (from
    # scripts/_compute_layer_setpoints.py). With scale_mode=='setpoint' the 'same'
    # injection regulates h toward rho·||h|| along v̂ (alpha field = gain).
    per_layer_rho: Optional[Dict[str, Dict[int, float]]] = None
    # Per-layer CROSS directions/setpoints: at layer l inject the SOURCE emotion
    # vector procrustes-aligned into the target space AT THAT LAYER (leave-emotion-
    # out per layer); rho measured along the aligned direction.
    per_layer_cross_dirs: Optional[Dict[str, Dict[int, np.ndarray]]] = None
    per_layer_cross_rho: Optional[Dict[str, Dict[int, float]]] = None


def build_context(language, tgt_vec, src_vec, emotions, inst, n_control_dirs,
                  seed, prompts=None, neutral=None, per_layer_dirs=None,
                  per_layer_rho=None, per_layer_cross_dirs=None,
                  per_layer_cross_rho=None) -> TargetContext:
    """Assemble a TargetContext with deterministic, read-out-shared control dirs."""
    cen, neu = inst["centroids"], inst["neutral_centroid"]
    S_e = {e: float(np.linalg.norm(cen[e] - neu)) for e in emotions}
    rng = np.random.default_rng(seed)
    rand_dirs = rng.standard_normal((n_control_dirs, neu.shape[0]))
    rand_dirs /= np.linalg.norm(rand_dirs, axis=1, keepdims=True) + 1e-8
    control_dirs = {e: build_control_dirs(e, emotions, src_vec, tgt_vec, rand_dirs, rng, n_control_dirs)
                    for e in emotions}
    return TargetContext(language=language, tgt_vec=tgt_vec, S_e=S_e, control_dirs=control_dirs,
                         prompts=prompts or [],
                         neutral_texts=(neutral[0] if neutral else []),
                         neutral_stored=(neutral[1] if neutral else None),
                         per_layer_dirs=per_layer_dirs, per_layer_rho=per_layer_rho,
                         per_layer_cross_dirs=per_layer_cross_dirs,
                         per_layer_cross_rho=per_layer_cross_rho)


def _addend(unit_dir: np.ndarray, alpha: float, s_e: float) -> np.ndarray:
    return (alpha * s_e) * np.asarray(unit_dir, dtype=np.float32)


def _per_layer_for(ctx: "TargetContext", e: str, cond: str):
    """(dir_by_layer, rho_by_layer) for a per-layer condition, else (None, None).
    same -> the target's own per-layer vectors; cross -> the source's per-layer
    procrustes-aligned vectors (rho measured along the injected direction)."""
    if cond == "same" and ctx.per_layer_dirs:
        return ctx.per_layer_dirs.get(e), (ctx.per_layer_rho or {}).get(e)
    if cond == "cross" and ctx.per_layer_cross_dirs:
        return ctx.per_layer_cross_dirs.get(e), (ctx.per_layer_cross_rho or {}).get(e)
    return None, None


# --------------------------------------------------------------------------- #
# GENERATION read-out (§4)
# --------------------------------------------------------------------------- #
def _gen_key(rec: dict) -> tuple:
    return (rec["target"], int(rec["prompt_idx"]), rec.get("emotion") or "_",
            rec["condition"], float(rec["alpha"]), int(rec.get("dir_idx", 0)))


SCORED_NAME = "generations.scored.jsonl"
GENERATIONS_NAME = "generations.jsonl"


def generation_rows_path(run_dir) -> Optional[Path]:
    """The file holding a run's generations: generations.scored.jsonl (written by 07
    once generation and probe re-scoring finish) or, when that is absent,
    generations.jsonl. The released dataset ships only the latter; it carries every
    field the judge needs (target, prompt_idx, emotion, condition, alpha, dir_idx,
    text) but no probe scores. None if neither exists."""
    run_dir = Path(run_dir)
    for name in (SCORED_NAME, GENERATIONS_NAME):
        p = run_dir / name
        if p.exists():
            return p
    return None


def read_jsonl(path) -> List[dict]:
    # split("\n"), not splitlines(): generations can contain U+2028/U+2029/U+0085.
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").split("\n") if l.strip()]


def generate_all(steerer, source, contexts, emotions, alphas, steer_layers,
                 out_path, max_new_tokens=120, resume=True, scale_mode="addend",
                 conditions: Optional[List[str]] = None,
                 prefill_only: bool = False, hook_phase: Optional[str] = None) -> List[dict]:
    """Baseline + steered generation across all targets/conditions/alphas/dirs.
    Writes one JSONL row per generation; resume skips rows already on disk.

    scale_mode:
      'addend'        — add `alpha * S_e * unit` verbatim at `steer_layers`
                        (the original mid/below-target intervention; alpha is in
                        units of the natural emotion-shift S_e).
      'norm_relative' — add `alpha * mean||h|| * unit` (re-normalized per layer by
                        the residual norm), reusing `EmotionSteerer.steer_and_generate`.
                        Used for the late-layer band experiment: alpha is now a
                        FRACTION of the residual norm, so it auto-calibrates to each
                        layer's scale. S_e is unused in this mode."""
    conditions = conditions or STEERED_CONDITIONS
    phase = hook_phase or ("prefill" if prefill_only else "both")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set = set()
    records: List[dict] = []
    if resume and out_path.exists():
        # NOTE: split("\n"), not splitlines(). JSONL rows are newline-delimited, but
        # splitlines() also breaks on U+2028/U+2029/U+0085, which model output can
        # contain -- an actual Pashto generation did, turning one valid row into two
        # fragments and making resume die with "Unterminated string".
        for line in out_path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                r = json.loads(line); records.append(r); done.add(_gen_key(r))
        logger.info("Resume: %d generations already on disk.", len(records))

    fout = open(out_path, "a", encoding="utf-8")

    def emit(rec):
        records.append(rec); fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()

    try:
        for T, ctx in contexts.items():
            for p_idx, (seed_id, prompt) in enumerate(ctx.prompts):
                base_key = (T, p_idx, "_", "baseline", 0.0, 0)
                if base_key not in done:
                    text = steerer.generate_plain(prompt, max_new_tokens=max_new_tokens)
                    emit({"target": T, "source": source, "prompt_idx": p_idx, "seed_id": seed_id,
                          "emotion": None, "condition": "baseline", "alpha": 0.0, "dir_idx": 0, "text": text})
                for e in emotions:
                    s_e = ctx.S_e[e]
                    for cond in conditions:
                        dirs = ctx.control_dirs[e][cond]
                        for di in range(dirs.shape[0]):
                            for alpha in alphas:
                                key = (T, p_idx, e, cond, float(alpha), di)
                                if key in done:
                                    continue
                                pld, prho = _per_layer_for(ctx, e, cond)
                                if pld is not None and scale_mode == "setpoint":
                                    # closed-loop: alpha field = gain g
                                    text = steerer.steer_and_generate_setpoint(
                                        prompt, {l: pld[l] for l in steer_layers},
                                        {l: prho[l] for l in steer_layers},
                                        gain=float(alpha), max_new_tokens=max_new_tokens,
                                        phase=phase)
                                elif phase != "both":
                                    raise ValueError(
                                        "hook_phase/prefill_only is only supported on the per-layer "
                                        "setpoint path (per_layer_vectors + scale_mode=setpoint).")
                                elif pld is not None:
                                    text = steerer.steer_and_generate_by_layer(
                                        prompt, {l: pld[l] for l in steer_layers},
                                        steering_strength=float(alpha), max_new_tokens=max_new_tokens)
                                elif scale_mode == "norm_relative":
                                    text = steerer.steer_and_generate(
                                        prompt, np.asarray(dirs[di], dtype=np.float32),
                                        steering_strength=float(alpha), steer_layers=steer_layers,
                                        max_new_tokens=max_new_tokens)
                                else:
                                    addend = _addend(dirs[di], alpha, s_e)
                                    text = steerer.steer_and_generate_vector(
                                        prompt, addend, steer_layers=steer_layers, max_new_tokens=max_new_tokens)
                                emit({"target": T, "source": source, "prompt_idx": p_idx, "seed_id": seed_id,
                                      "emotion": e, "condition": cond, "alpha": float(alpha),
                                      "dir_idx": di, "text": text,
                                      **({"prefill_only": True} if phase == "prefill" else {}),
                                      **({"hook_phase": phase} if phase != "both" else {})})
            logger.info("[%s] generations complete (%d prompts).", T, len(ctx.prompts))
    finally:
        fout.close()
    return records


def score_emotions(records, model, tokenizer, extractor, instruments_by_lang,
                   n_layers_full, target_layer, batch_size=8) -> None:
    """In-place: attach `p_target`, `pred`, `p_vec` to every record by re-extracting
    its generated text (bare text, skip=0, target layer) and running the target probe."""
    texts = [r["text"] if (r.get("text") or "").strip() else " " for r in records]
    acts = extractor.extract(texts, model, tokenizer, n_layers=n_layers_full,
                             batch_size=batch_size, skip_first_n_tokens=0,
                             layer_indices=[target_layer])[:, 0, :]
    for T, inst in instruments_by_lang.items():
        idx = [i for i, r in enumerate(records) if r["target"] == T]
        if not idx:
            continue
        proba = predict_proba(inst["clf"], inst["std_mean"], inst["std_std"], acts[idx])
        classes = inst["probe_classes"]; col = {c: j for j, c in enumerate(classes)}
        for k, i in enumerate(idx):
            r = records[i]
            r["pred"] = classes[int(proba[k].argmax())]
            r["p_vec"] = proba[k].tolist()
            e = r.get("emotion")
            r["p_target"] = float(proba[k, col[e]]) if e in col else None


# --------------------------------------------------------------------------- #
# REPRESENTATION read-out (§3b)
# --------------------------------------------------------------------------- #
def read_steered(steerer, extractor, texts, model, tokenizer, n_layers, target_layer,
                 inject_layers, unit_dir, alpha, s_e, scale_mode, batch_size,
                 per_layer_dir=None, per_layer_rho=None) -> np.ndarray:
    """Forward over `texts` with the steering vector injected at inject_layers;
    return the (N, hidden) target-layer mean-pooled activations.

    scale_mode picks the SAME intervention as the generation read-out, so both are
    one push (not two scales): 'addend' adds `alpha*S_e*unit` (fixed); 'norm_relative'
    adds `alpha*||h||*unit` (re-normalized per layer by the residual norm). alpha=0
    => no perturbation (baseline) under either mode.

    `per_layer_dir` ({layer -> unit vec}) overrides `unit_dir` with a per-layer
    own-vector injection (norm_relative only); used by the 'same' condition of the
    per-layer experiment so each layer injects its own native direction.
    `per_layer_rho` + scale_mode=='setpoint' switches to closed-loop regulation
    (alpha = gain)."""
    if per_layer_dir is not None and alpha != 0.0 and scale_mode == "setpoint":
        handles = steerer._register_setpoint_hooks_by_layer(
            {l: per_layer_dir[l] for l in inject_layers},
            {l: per_layer_rho[l] for l in inject_layers}, float(alpha))
    elif per_layer_dir is not None and alpha != 0.0:
        handles = steerer._register_steering_hooks_by_layer(
            {l: per_layer_dir[l] for l in inject_layers}, float(alpha))
    elif scale_mode == "norm_relative":
        handles = steerer._register_steering_hooks(
            inject_layers, np.asarray(unit_dir, dtype=np.float32), float(alpha))
    else:
        handles = steerer._register_addend_hooks(
            inject_layers, np.asarray(_addend(unit_dir, alpha, s_e), dtype=np.float32))
    try:
        acts = extractor.extract(texts, model, tokenizer, n_layers, batch_size=batch_size,
                                 skip_first_n_tokens=0, layer_indices=[target_layer])
    finally:
        for h in handles:
            h.remove()
    return acts[:, 0, :].astype(np.float64)


def run_representation_readout(steerer, extractor, model, tokenizer, source, contexts,
                               instruments_by_lang, emotions, alphas, inject_layers,
                               target_layer, n_layers_full, batch_size=16, scale_mode="addend",
                               conditions: Optional[List[str]] = None) -> dict:
    """Inject at inject_layers, read the target-layer representation of the SEED
    neutral story. Returns per-target dose curves / control bars / confusion.
    scale_mode is shared with the generation read-out so both are ONE intervention."""
    conditions = conditions or STEERED_CONDITIONS
    # Focus condition for per-emotion heatmap + confusion: cross normally, but the
    # first condition when cross isn't run (e.g. same-only per-layer experiment).
    focus = "cross" if "cross" in conditions else conditions[0]
    amax_i = alphas.index(max(alphas))
    res = {"dP_curve": {}, "ccos_curve": {}, "control_bar": {}, "per_emotion": {},
           "confusion": {}, "done": []}
    for T, ctx in contexts.items():
        inst = instruments_by_lang[T]
        clf, sm, ss = inst["clf"], inst["std_mean"], inst["std_std"]
        gmean, cen_by_e = inst["global_mean"], inst["centroids"]
        probe_classes = inst["probe_classes"]
        col = {e: probe_classes.index(e) for e in emotions}
        texts, stored = ctx.neutral_texts, ctx.neutral_stored
        if not texts:
            logger.warning("[%s] no neutral texts; skip representation", T); continue

        hidden_dim = stored.shape[1] if stored is not None else inst["neutral_centroid"].shape[0]
        X0 = read_steered(steerer, extractor, texts, model, tokenizer, n_layers_full,
                          target_layer, inject_layers, np.zeros(hidden_dim), 0.0, 1.0,
                          scale_mode, batch_size)
        if stored is not None and stored.shape[0] == X0.shape[0]:
            cos_match = float(np.mean(np.sum(
                (X0 / (np.linalg.norm(X0, axis=1, keepdims=True) + 1e-8)) *
                (stored / (np.linalg.norm(stored, axis=1, keepdims=True) + 1e-8)), axis=1)))
            logger.info("[%s] baseline sanity: re-extracted vs stored neutral cos=%.4f (≈1 good)", T, cos_match)
        base_proba = predict_proba(clf, sm, ss, X0)
        base_pe = {e: float(base_proba[:, col[e]].mean()) for e in emotions}

        per_dP = {c: np.zeros((len(emotions), len(alphas))) for c in conditions}
        per_ccos = {c: np.zeros((len(emotions), len(alphas))) for c in conditions}
        for ei, e in enumerate(emotions):
            base_c = cos_to_centroid(X0, cen_by_e[e], gmean)
            for c in conditions:
                per_ccos[c][ei, 0] = base_c
        conf = np.zeros((len(emotions), len(emotions) + 1))
        eidx = {e: i for i, e in enumerate(emotions)}

        for ei, e in enumerate(emotions):
            s_e = ctx.S_e[e]; c_col = col[e]
            for c in conditions:
                dirs = ctx.control_dirs[e][c]
                pld, prho = _per_layer_for(ctx, e, c)
                for ai, alpha in enumerate(alphas):
                    if alpha == 0.0:
                        continue
                    pes, ccoss = [], []
                    for d in dirs:
                        Xs = read_steered(steerer, extractor, texts, model, tokenizer, n_layers_full,
                                          target_layer, inject_layers, d, alpha, s_e, scale_mode, batch_size,
                                          per_layer_dir=pld, per_layer_rho=prho)
                        pr = predict_proba(clf, sm, ss, Xs)
                        pes.append(float(pr[:, c_col].mean()))
                        ccoss.append(cos_to_centroid(Xs, cen_by_e[e], gmean))
                        if c == focus and ai == amax_i:
                            for pc in pr.argmax(axis=1):
                                lab = probe_classes[pc]
                                conf[ei, eidx.get(lab, len(emotions))] += 1
                    per_dP[c][ei, ai] = np.mean(pes) - base_pe[e]
                    per_ccos[c][ei, ai] = np.mean(ccoss)
            logger.info("[%s] representation emotion %d/%d (%s) done", T, ei + 1, len(emotions), e)

        res["dP_curve"][T] = {c: per_dP[c].mean(axis=0) for c in conditions}
        res["ccos_curve"][T] = {c: per_ccos[c].mean(axis=0) for c in conditions}
        res["control_bar"][T] = {c: float(per_dP[c][:, amax_i].mean()) for c in conditions}
        res["per_emotion"][T] = {e: float(per_dP[focus][ei, amax_i]) for ei, e in enumerate(emotions)}
        res["confusion"][T] = conf
        res["done"].append(T)
        vals = " ".join(f"{c}={res['control_bar'][T][c]:.3f}" for c in conditions)
        logger.info("[%s] α=%g ΔP(e): %s", T, max(alphas), vals)
    return res


# --------------------------------------------------------------------------- #
# optional LLM judge (NIM) — separate resumable pass, no GPU needed
# --------------------------------------------------------------------------- #
_LANG_NAME = {"zh": "Traditional Chinese", "es": "Spanish", "ar": "Arabic",
              "en": "English", "ja": "Japanese", "ko": "Korean", "fr": "French",
              "de": "German", "pt": "Portuguese", "it": "Italian", "nl": "Dutch",
              "sw": "Swahili", "yo": "Yoruba", "ga": "Irish", "am": "Amharic",
              "si": "Sinhala", "ps": "Pashto"}


def _judge_messages(text: str, target_lang: str, emotion_options: List[str]) -> List[dict]:
    opts = ", ".join(emotion_options + ["neutral", "other"])
    sys = ("You are a careful multilingual annotator. You read a short story "
           "continuation and judge it. Reply with ONLY a JSON object, no prose.")
    user = (
        f"The continuation below was meant to be written in {_LANG_NAME.get(target_lang, target_lang)}.\n"
        f"Continuation:\n\"\"\"\n{text}\n\"\"\"\n\n"
        "Return a JSON object with exactly these keys:\n"
        f'  "emotion": the single dominant emotion, one of [{opts}];\n'
        f'  "language_ok": true if it is mostly written in {_LANG_NAME.get(target_lang, target_lang)}, else false;\n'
        '  "fluency": integer 1-5 (5 = perfectly natural, 1 = broken/repetitive).\n'
        "JSON only."
    )
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def _judge_json_object(content: str) -> Optional[dict]:
    """The JSON object of a judge reply, or None.

    First the original rule: the span from the first "{" to the last "}". Every reply
    that rule could decode is decoded exactly as before, so verdicts stay comparable
    with the ones collected for the paper. Only when that span does not decode (for
    example when the answer sits in reasoning text that contains other braces) are the
    individual objects in the reply tried, and the last one carrying an "emotion" key
    is taken."""
    content = content or ""
    m = re.search(r"\{.*\}", content, re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return d if isinstance(d, dict) else None
    except (json.JSONDecodeError, ValueError):
        pass
    decoder = json.JSONDecoder()
    found = None
    for i, ch in enumerate(content):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(content, i)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict) and "emotion" in obj:
            found = obj
    return found


def _judge_bool(value) -> Optional[bool]:
    """language_ok as a bool. JSON booleans (what the prompt asks for) and numbers map
    as bool() always did; the strings "false"/"no"/"0" are False instead of True."""
    if value is None:
        return None
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "yes", "1"):
            return True
        if v in ("false", "no", "0"):
            return False
        return None
    return bool(value)


def _parse_judge(content: str) -> Optional[dict]:
    d = _judge_json_object(content)
    if d is None:
        return None
    emo = str(d.get("emotion", "")).strip().lower()
    flu = d.get("fluency")
    try:
        flu = int(flu)
    except (TypeError, ValueError):
        flu = None
    return {"j_emotion": emo or None,
            "j_language_ok": _judge_bool(d.get("language_ok")),
            "j_fluency": flu}


def run_judge(records, emotions, out_path, judge_alpha,
              judge_conditions=("baseline", "cross", "same", "opposite"),
              api_cfg=None, resume=True) -> List[dict]:
    """Judge a subset of generations (judge_alpha + given conditions) on an
    OpenAI-compatible endpoint, writing judged.jsonl resumably. Needs NVAPI_KEY.

    Resume: a row counts as judged only if it has a verdict (j_emotion). Rows of this
    pass whose earlier call failed or came back unparseable are removed from the file
    and judged again; rows of other alphas or conditions are left as they are.
    Generation rows duplicated by a resumed run are judged once (first occurrence)."""
    import requests
    from concurrent.futures import ThreadPoolExecutor, as_completed

    api_cfg = api_cfg or {}
    base_url = api_cfg.get("base_url", "https://integrate.api.nvidia.com/v1")
    model = api_cfg.get("model", "openai/gpt-oss-120b")
    key = os.environ.get("NVAPI_KEY")
    if not key:
        raise RuntimeError("NVAPI_KEY not set; the LLM judge needs it.")

    todo, seen = [], set()
    for r in records:
        if r["condition"] not in judge_conditions:
            continue
        if r["condition"] != "baseline" and float(r["alpha"]) != float(judge_alpha):
            continue
        k = _gen_key(r)
        if k not in seen:
            seen.add(k)
            todo.append(r)

    out_path = Path(out_path)
    done_keys: set = set()
    judged: List[dict] = []
    if resume and out_path.exists():
        kept, n_failed = [], 0
        for line in out_path.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            jr = json.loads(line)
            k = _gen_key(jr)
            if jr.get("j_emotion") is None and k in seen:
                n_failed += 1                  # failed verdict of this pass: judge again
                continue
            kept.append(jr)
            if jr.get("j_emotion") is not None:
                done_keys.add(k)
        if n_failed:
            tmp = out_path.with_name(out_path.name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for jr in kept:
                    f.write(json.dumps(jr, ensure_ascii=False) + "\n")
            os.replace(tmp, out_path)
            logger.info("Judge: retrying %d rows without a verdict.", n_failed)
        judged = kept
    todo = [r for r in todo if _gen_key(r) not in done_keys]
    logger.info("Judge: %d to do (%d already judged).", len(todo), len(judged))

    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {key}",
                            "Content-Type": "application/json", "Accept": "application/json"})
    url = base_url.rstrip("/") + "/chat/completions"

    # Reasoning models (e.g. gpt-oss-120b) spend tokens on a hidden CoT before
    # emitting the answer in `content`; too small a budget returns content=null.
    # Give it room and fall back to `reasoning_content` if the JSON landed there.
    judge_max_tokens = int(api_cfg.get("judge_max_tokens", 1024))
    max_retries = int(api_cfg.get("judge_max_retries", 6))
    import random
    import time as _time

    def _one(rec):
        payload = {"model": model, "temperature": 0.0, "top_p": 1.0, "max_tokens": judge_max_tokens,
                   "stream": False, "messages": _judge_messages(rec["text"], rec["target"], emotions)}
        parsed = None
        for attempt in range(max_retries):
            try:
                r = session.post(url, json=payload, timeout=float(api_cfg.get("timeout_seconds", 120)))
                if r.status_code == 429:                       # rate-limited: exp backoff + jitter, retry
                    _time.sleep(min(30.0, 2.0 ** attempt) + random.random())
                    continue
                r.raise_for_status()
                msg = r.json()["choices"][0]["message"]
                parsed = _parse_judge(msg.get("content") or msg.get("reasoning_content"))
                break
            except Exception as exc:                           # noqa: BLE001 — one bad call must not abort
                if attempt == max_retries - 1:
                    logger.warning("judge call failed (%s): %s", _gen_key(rec), exc)
                else:
                    _time.sleep(min(30.0, 2.0 ** attempt) + random.random())
        out = {k: rec[k] for k in ("target", "source", "prompt_idx", "emotion", "condition", "alpha")}
        out["dir_idx"] = rec.get("dir_idx", 0)
        out.update(parsed or {"j_emotion": None, "j_language_ok": None, "j_fluency": None})
        return out

    # The judge gets its OWN (lower) concurrency: api.concurrency is tuned high (24)
    # for story generation which has a separate global RPM throttle the judge lacks.
    concurrency = int(api_cfg.get("judge_concurrency", 4))
    with open(out_path, "a", encoding="utf-8") as fout, \
            ThreadPoolExecutor(max_workers=concurrency) as pool:
        for fut in as_completed([pool.submit(_one, r) for r in todo]):
            jr = fut.result(); judged.append(jr)
            fout.write(json.dumps(jr, ensure_ascii=False) + "\n"); fout.flush()
    return judged


# --------------------------------------------------------------------------- #
# shared figures (both read-outs)
# --------------------------------------------------------------------------- #
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_dose(curves, alphas, targets, ylabel, title, out_path, xlabel="alpha (units of S_e)",
              conditions: Optional[List[str]] = None):
    conditions = conditions or STEERED_CONDITIONS
    plt = _mpl()
    fig, axes = plt.subplots(1, len(targets), figsize=(len(targets) * 4.2, 4), squeeze=False)
    for j, T in enumerate(targets):
        ax = axes[0][j]
        for c in conditions:
            ax.plot(alphas, curves[T][c], marker="o", ms=4, label=c)
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_title(T, fontsize=11); ax.set_xlabel(xlabel)
        if j == 0:
            ax.set_ylabel(ylabel); ax.legend(fontsize=7)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def plot_control_bar(bar, targets, ylabel, title, out_path, conditions: Optional[List[str]] = None):
    conditions = conditions or STEERED_CONDITIONS
    plt = _mpl()
    x = np.arange(len(conditions)); w = 0.8 / len(targets)
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, T in enumerate(targets):
        vals = [bar[T][c] for c in conditions]
        b = ax.bar(x + i * w, vals, w, label=T)
        for bb, v in zip(b, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + (0.004 if v >= 0 else -0.02),
                    f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(x + w * (len(targets) - 1) / 2); ax.set_xticklabels(conditions)
    ax.set_ylabel(ylabel); ax.set_title(title, fontsize=11); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def plot_emotion_confusion(conf, targets, emotions, title, out_path):
    """conf[T] is (n_emotions, n_emotions+1) counts; last col = 'other'."""
    plt = _mpl()
    cols = emotions + ["other"]
    fig, axes = plt.subplots(1, len(targets), figsize=(len(targets) * 4.6, 4.6), squeeze=False)
    im = None
    for j, T in enumerate(targets):
        ax = axes[0][j]; m = conf[T]
        rs = m.sum(axis=1, keepdims=True)
        norm = np.divide(m, rs, out=np.zeros_like(m), where=rs > 0)
        im = ax.imshow(norm, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=6)
        ax.set_yticks(range(len(emotions))); ax.set_yticklabels(emotions, fontsize=6)
        ax.set_title(T, fontsize=10)
    if im is not None:
        fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="row-normalized")
    fig.suptitle(title, fontsize=11)
    fig.savefig(out_path, dpi=130, bbox_inches="tight"); plt.close(fig)


def read_pilot_cross(tag) -> dict:
    """cross Delta P at alpha=1 per target from the pilot summary.csv, if present."""
    import csv
    from .analysis_utils import analysis_dir
    p = analysis_dir(tag) / "steering_pilot" / "summary.csv"
    out = {}
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["condition"] == "cross" and abs(float(row["alpha"]) - 1.0) < 1e-9:
                out[row["target"]] = float(row["mean_dP"])
    return out


def plot_three_way(pilot_cross, rep_cross, gen_cross, targets, out_path):
    """Side-by-side cross ΔP(e) at α=1 for pilot (post-hoc) / hook (representation) /
    generation — magnitudes are NOT 1:1 (different injection & read-out), so read
    the SIGN and the ordering vs controls, not absolute heights."""
    plt = _mpl()
    x = np.arange(len(targets)); w = 0.27
    fig, ax = plt.subplots(figsize=(max(5, len(targets) * 1.8), 4))
    ax.bar(x - w, [pilot_cross.get(T, np.nan) for T in targets], w, label="pilot (post-hoc)")
    ax.bar(x, [rep_cross.get(T, np.nan) for T in targets], w, label="hook (representation)")
    ax.bar(x + w, [gen_cross.get(T, np.nan) for T in targets], w, label="generation")
    ax.set_xticks(x); ax.set_xticklabels(targets)
    ax.set_ylabel("cross Delta P(e) at alpha=1"); ax.legend(fontsize=8)
    ax.set_title("cross steering across read-outs (magnitudes not 1:1)", fontsize=10)
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)
