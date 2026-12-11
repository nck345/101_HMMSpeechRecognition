"""Left-Right (Bakis) HMM recognizer for 52 isolated Vietnamese command words."""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
from hmmlearn import hmm
from sklearn.cluster import KMeans

from src.bt4.labels import CLASS_CODES, VC_LABELS

logger = logging.getLogger(__name__)


class IsolatedWordHMMRecognizer:
    """Manages 52 independent Left-Right Gaussian/GMM HMMs (one per word class)."""

    def __init__(
        self,
        class_codes: list[str] | None = None,
        n_states: int | str = 5,
        n_mix: int = 1,
        covariance_type: str = "diag",
        n_iter: int = 20,
        min_covar: float = 1e-3,
        allow_skip: bool = False,
        random_state: int = 42,
        feature_params: dict[str, Any] | None = None,
    ) -> None:
        self.class_codes: list[str] = list(class_codes) if class_codes is not None else list(CLASS_CODES)
        self.n_states: int | str = n_states
        self.n_mix = int(n_mix)
        self.covariance_type = covariance_type
        self.n_iter = int(n_iter)
        self.min_covar = float(min_covar)
        self.allow_skip = bool(allow_skip)
        self.random_state = int(random_state)
        self.feature_params: dict[str, Any] = dict(feature_params) if feature_params is not None else {}

        self.models_: dict[str, hmm.GMMHMM] = {}
        self.train_times_: dict[str, float] = {}
        self.histories_: dict[str, list[float]] = {}
        self.effective_n_states_: dict[str, int] = {}
        self.effective_n_mix_: dict[str, int] = {}
        self.train_time_sec: float = 0.0

    def _get_n_states(self, code: str) -> int:
        """Resolve number of HMM states for a class (supports int or 'adaptive')."""
        if isinstance(self.n_states, str):
            if self.n_states.strip().lower() == "adaptive":
                label = VC_LABELS.get(code, "")
                return 7 if len(label.split()) > 1 else 5
            return int(self.n_states)
        return int(self.n_states)

    def _init_left_right_params(self, n_states: int) -> tuple[np.ndarray, np.ndarray]:
        """Create strict Left-Right (Bakis) initial state and transition matrices."""
        n = int(n_states)
        startprob = np.zeros(n, dtype=np.float64)
        startprob[0] = 1.0

        transmat = np.zeros((n, n), dtype=np.float64)
        if n == 1:
            transmat[0, 0] = 1.0
        elif not self.allow_skip:
            for i in range(n - 1):
                transmat[i, i] = 0.6
                transmat[i, i + 1] = 0.4
            transmat[n - 1, n - 1] = 1.0
        else:
            for i in range(n):
                if i < n - 2:
                    transmat[i, i] = 0.5
                    transmat[i, i + 1] = 0.35
                    transmat[i, i + 2] = 0.15
                elif i == n - 2:
                    transmat[i, i] = 0.6
                    transmat[i, i + 1] = 0.4
                else:
                    transmat[i, i] = 1.0

        if not np.all(np.isclose(transmat.sum(axis=1), 1.0)):
            raise ValueError("Invalid Left-Right transition matrix row sums.")
        return startprob, transmat

    def _init_uniform_gmm_params(
        self,
        seqs: list[np.ndarray],
        n_states: int,
        n_mix: int,
        min_covar: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Initialize per-state GMM parameters via uniform left-to-right segmentation."""
        n_dims = seqs[0].shape[1]
        state_frames: list[list[np.ndarray]] = [[] for _ in range(n_states)]
        for s in seqs:
            t_len = len(s)
            edges = np.linspace(0, t_len, n_states + 1, dtype=int)
            for st in range(n_states):
                a = min(int(edges[st]), t_len - 1)
                b = min(max(a + 1, int(edges[st + 1])), t_len)
                state_frames[st].append(s[a:b])

        means = np.zeros((n_states, n_mix, n_dims), dtype=np.float64)
        covars = np.full((n_states, n_mix, n_dims), max(min_covar, 1e-2), dtype=np.float64)
        weights = np.full((n_states, n_mix), 1.0 / n_mix, dtype=np.float64)

        for st in range(n_states):
            pts = np.vstack(state_frames[st]).astype(np.float64)
            global_m = pts.mean(axis=0)
            global_v = np.maximum(pts.var(axis=0), min_covar)
            if n_mix == 1 or len(pts) < n_mix * 2:
                for k in range(n_mix):
                    means[st, k] = global_m
                    covars[st, k] = global_v
            else:
                km = KMeans(n_clusters=n_mix, random_state=self.random_state + st, n_init=3)
                labels = km.fit_predict(pts)
                for k in range(n_mix):
                    sub = pts[labels == k]
                    if len(sub) > 1:
                        weights[st, k] = len(sub) / len(pts)
                        means[st, k] = sub.mean(axis=0)
                        covars[st, k] = np.maximum(sub.var(axis=0), min_covar)
                    else:
                        weights[st, k] = 1.0 / len(pts)
                        means[st, k] = global_m
                        covars[st, k] = global_v
                weights[st] /= weights[st].sum()

        return weights, means, covars

    def _build_hmm(
        self,
        n_states: int,
        n_mix: int,
        min_covar: float | None = None,
        seqs: list[np.ndarray] | None = None,
    ) -> hmm.GMMHMM:
        """Instantiate a Left-Right GMMHMM with uniform time-segmented emission init."""
        cov_reg = self.min_covar if min_covar is None else float(min_covar)
        init_mode = "" if seqs is not None else "mcw"
        model = hmm.GMMHMM(
            n_components=int(n_states),
            n_mix=int(n_mix),
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            min_covar=cov_reg,
            init_params=init_mode,
            params="tmcw",
            random_state=self.random_state,
        )
        startprob, transmat = self._init_left_right_params(int(n_states))
        model.startprob_ = startprob
        model.transmat_ = transmat
        if seqs is not None:
            w, m, c = self._init_uniform_gmm_params(seqs, int(n_states), int(n_mix), cov_reg)
            model.weights_ = w
            model.means_ = m
            model.covars_ = c
        return model

    @staticmethod
    def _ensure_min_length(X: np.ndarray, min_len: int) -> np.ndarray:
        """Interpolate/repeat short sequences along time axis so T >= min_len."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix (T, D), got shape {arr.shape}")
        t_len, n_dims = arr.shape
        if t_len == 0:
            raise ValueError("Feature sequence has 0 frames.")
        if t_len >= min_len:
            return arr
        if t_len == 1:
            return np.repeat(arr, min_len, axis=0)

        src_idx = np.arange(t_len, dtype=np.float64)
        dst_idx = np.linspace(0.0, t_len - 1, min_len, dtype=np.float64)
        out = np.empty((min_len, n_dims), dtype=np.float64)
        for d in range(n_dims):
            out[:, d] = np.interp(dst_idx, src_idx, arr[:, d])
        return out

    @staticmethod
    def _is_valid_hmm(model: hmm.GMMHMM) -> bool:
        """Check finiteness and stochastic row sums of fitted GMMHMM parameters."""
        if not (
            np.all(np.isfinite(model.startprob_))
            and np.all(np.isfinite(model.transmat_))
            and np.all(np.isfinite(model.means_))
            and np.all(np.isfinite(model.covars_))
            and np.all(np.isfinite(model.weights_))
        ):
            return False
        if not np.allclose(model.transmat_.sum(axis=1), 1.0, atol=1e-4):
            return False
        if not np.allclose(model.weights_.sum(axis=1), 1.0, atol=1e-4):
            return False
        return True

    @staticmethod
    def _repair_transmat_if_possible(model: hmm.GMMHMM) -> bool:
        """Repair unvisited-state zero-sum rows in transmat_ when emissions are valid."""
        if not (
            np.all(np.isfinite(model.startprob_))
            and np.all(np.isfinite(model.transmat_))
            and np.all(np.isfinite(model.means_))
            and np.all(np.isfinite(model.covars_))
            and np.all(np.isfinite(model.weights_))
            and np.allclose(model.weights_.sum(axis=1), 1.0, atol=1e-4)
        ):
            return False
        n = model.transmat_.shape[0]
        repaired = model.transmat_.copy()
        row_sums = repaired.sum(axis=1)
        for i in range(n):
            if row_sums[i] <= 0.0:
                if i < n - 1:
                    repaired[i, i] = 0.6
                    repaired[i, i + 1] = 0.4
                else:
                    repaired[i, i] = 1.0
            else:
                repaired[i, :] /= row_sums[i]
        model.transmat_ = repaired
        return np.allclose(model.transmat_.sum(axis=1), 1.0, atol=1e-4)

    def _fit_single_class(
        self, code: str, raw_seqs: list[np.ndarray]
    ) -> tuple[hmm.GMMHMM, int, int, float]:
        """Fit a single word HMM with safe fallback on n_mix/min_covar if frames are scarce."""
        n_states_c = self._get_n_states(code)
        seqs = [self._ensure_min_length(s, n_states_c) for s in raw_seqs]
        X_concat = np.vstack(seqs)
        lengths = [len(s) for s in seqs]
        total_frames = len(X_concat)

        max_feasible_mix = max(1, min(self.n_mix, total_frames // max(1, n_states_c * 3)))
        mix_candidates = list(range(max_feasible_mix, 0, -1)) or [1]

        cov_candidates = [self.min_covar]
        if self.min_covar < 1e-2:
            cov_candidates.append(1e-2)
        if self.min_covar < 5e-2:
            cov_candidates.append(5e-2)

        last_err: Exception | None = None
        for mix_try in mix_candidates:
            for cov_try in cov_candidates:
                t0 = time.perf_counter()
                model = self._build_hmm(n_states_c, mix_try, min_covar=cov_try, seqs=seqs)
                try:
                    model.fit(X_concat, lengths)
                    if not self._is_valid_hmm(model):
                        if not self._repair_transmat_if_possible(model):
                            raise ValueError("Degenerate HMM parameters after EM fit.")
                    _ = float(model.score(seqs[0]))
                    elapsed = time.perf_counter() - t0
                    if mix_try != self.n_mix or cov_try != self.min_covar:
                        logger.warning(
                            "Class %s fell back to n_mix=%d, min_covar=%.4f (frames=%d).",
                            code,
                            mix_try,
                            cov_try,
                            total_frames,
                        )
                    return model, n_states_c, mix_try, elapsed
                except (ValueError, RuntimeError) as exc:
                    last_err = exc
                    continue

        raise RuntimeError(f"Failed to fit HMM for class {code}: {last_err}")

    def fit(self, X_dict: dict[str, list[np.ndarray]]) -> IsolatedWordHMMRecognizer:
        """Train one Left-Right HMM per word class using Baum-Welch (EM)."""
        self.models_.clear()
        self.train_times_.clear()
        self.histories_.clear()
        self.effective_n_states_.clear()
        self.effective_n_mix_.clear()

        total_t0 = time.perf_counter()
        for code in self.class_codes:
            raw_seqs = X_dict.get(code, [])
            if not raw_seqs:
                raise ValueError(f"No training sequences provided for class {code}")

            model, n_st, n_mx, elapsed = self._fit_single_class(code, raw_seqs)
            self.models_[code] = model
            self.effective_n_states_[code] = n_st
            self.effective_n_mix_[code] = n_mx
            self.train_times_[code] = elapsed
            self.histories_[code] = [float(v) for v in model.monitor_.history]

        self.train_time_sec = time.perf_counter() - total_t0
        return self

    def score_all(self, X: np.ndarray) -> dict[str, float]:
        """Compute log-likelihood P(X | lambda_c) across all 52 word HMMs."""
        if not self.models_:
            raise RuntimeError("Recognizer must be fitted before scoring.")
        scores: dict[str, float] = {}
        cache: dict[int, np.ndarray] = {}
        for code in self.class_codes:
            model = self.models_[code]
            min_len = self.effective_n_states_.get(code, self._get_n_states(code))
            if min_len not in cache:
                cache[min_len] = self._ensure_min_length(X, min_len)
            X_safe = cache[min_len]
            try:
                ll = float(model.score(X_safe))
                scores[code] = ll if np.isfinite(ll) else -np.inf
            except Exception as exc:
                logger.warning("Scoring failed for class %s: %s", code, exc)
                scores[code] = -np.inf
        return scores

    def predict(self, X: np.ndarray) -> str:
        """Return Top-1 predicted class code with highest log-likelihood."""
        scores = self.score_all(X)
        return max(scores.items(), key=lambda kv: kv[1])[0]

    def predict_topk(self, X: np.ndarray, k: int = 5) -> list[str]:
        """Return Top-k class codes ordered by descending log-likelihood."""
        scores = self.score_all(X)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [code for code, _ in ranked[:k]]

    def decode_viterbi(self, X: np.ndarray, label: str) -> tuple[float, np.ndarray]:
        """Run Viterbi decoding on the HMM corresponding to `label`."""
        if label not in self.models_:
            raise KeyError(f"Unknown class label: {label}")
        orig_len = len(X)
        min_len = self.effective_n_states_.get(label, self._get_n_states(label))
        X_safe = self._ensure_min_length(X, min_len)
        log_prob, state_seq = self.models_[label].decode(X_safe, algorithm="viterbi")
        if orig_len < len(state_seq):
            pick = np.linspace(0, len(state_seq) - 1, orig_len).round().astype(int)
            state_seq = state_seq[pick]
        return float(log_prob), np.asarray(state_seq, dtype=np.int32)

    def save(self, filepath: str | Path) -> None:
        """Persist trained recognizer and metadata to a pickle file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "class_codes": self.class_codes,
            "n_states": self.n_states,
            "n_mix": self.n_mix,
            "covariance_type": self.covariance_type,
            "n_iter": self.n_iter,
            "min_covar": self.min_covar,
            "allow_skip": self.allow_skip,
            "random_state": self.random_state,
            "feature_params": self.feature_params,
            "models_": self.models_,
            "train_times_": self.train_times_,
            "histories_": self.histories_,
            "effective_n_states_": self.effective_n_states_,
            "effective_n_mix_": self.effective_n_mix_,
            "train_time_sec": self.train_time_sec,
        }
        with path.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, filepath: str | Path) -> IsolatedWordHMMRecognizer:
        """Load a previously saved recognizer from a pickle file."""
        with Path(filepath).open("rb") as f:
            payload = pickle.load(f)
        obj = cls(
            class_codes=payload["class_codes"],
            n_states=payload["n_states"],
            n_mix=payload["n_mix"],
            covariance_type=payload["covariance_type"],
            n_iter=payload["n_iter"],
            min_covar=payload["min_covar"],
            allow_skip=payload["allow_skip"],
            random_state=payload["random_state"],
            feature_params=payload.get("feature_params", {}),
        )
        obj.models_ = payload["models_"]
        obj.train_times_ = payload["train_times_"]
        obj.histories_ = payload.get("histories_", {})
        obj.effective_n_states_ = payload.get("effective_n_states_", {})
        obj.effective_n_mix_ = payload.get("effective_n_mix_", {})
        obj.train_time_sec = payload["train_time_sec"]
        return obj
