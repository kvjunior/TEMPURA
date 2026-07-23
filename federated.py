"""
TEMPURA: Temporal Privacy-Aware Graph Learning with Provable Federated Aggregation
==================================================================================
federated.py — Federated Learning Infrastructure + PRFGA (Contribution 2)

Contents
--------
  - Privacy accounting: Renyi DP composition (Mironov 2017) with subsampled
    amplification (Wang et al. 2019) and optimal-order (eps, delta) conversion,
    PLUS calibration of the noise multiplier to a *target* epsilon (the piece
    that was previously a heuristic).
  - Private adaptive clipping (Andrew et al., NeurIPS 2021): the clip bound is
    adapted from a DP-noised count of per-client norms below the threshold, so
    it is genuinely differentially private (NOT post-processing of raw data),
    and its cost is composed with the update noise via the joint-Gaussian rule.
  - PRFGA (Contribution 2): coordinate-wise trimmed mean with adaptive trimming
    and spectral (SVD-residual + MAD) Byzantine detection with reputation.
  - Byzantine attacks for evaluation, including stealthy / defense-aware attacks
    (ALIE [Baruch et al. 2019] and AGR-tailored min-max / min-sum
    [Shejwalkar & Houmansadr 2021]).
  - Client / Server / Orchestrator with compression, server momentum, FedProx.

Privacy model (made explicit; matches Appendix A/D/E)
-----------------------------------------------------
  Adjacency unit: ONE transaction (edge-level add/remove/replace), the paper's
  Definition A.1. An edge edit changes exactly one client's (clipped) update,
  i.e. it REPLACES one contribution within the L2 ball of radius C_t, so the
  per-round L2 sensitivity of the clipped estimator carries the factor 2
  (`edge_adjacency_factor`). For the coordinate-wise trimmed mean the exact
  replace-one bound is 2*C_t / (m - 2t) — the trimmed mean is continuous and
  piecewise-linear in each input with slope in {0, 1/(m-2t)} per coordinate, so
  |Delta TM_j| <= |Delta x_ij|/(m-2t) coordinate-wise and hence
  ||Delta TM||_2 <= ||Delta x_i||_2/(m-2t) <= 2*C_t/(m-2t) (Appendix E). The
  factor m/(m-2t) is derived automatically each round
  (`trimmed_sensitivity_factor: null`).

  Under DP the mechanism must be a DATA-INDEPENDENT function of the clipped
  updates plus noise, therefore when DP is enabled:
    * client selection is forced to UNIFORM without replacement (entropy /
      reputation weighting is data-dependent and would both void the
      subsampling amplification and make selection itself leak);
    * the trimming fraction is FROZEN at its configured base value
      (`freeze_trimming_under_dp`), since data-adaptive trimming changes the
      sensitivity bound;
    * spectral Byzantine detection still runs, but for MONITORING and
      reputation logging only — flagged clients are NOT excluded from the
      aggregate (exclusion is a discontinuous, data-dependent operation with
      unbounded sensitivity). Robustness under DP is provided by the trimmed
      mean, whose sensitivity is provable; hard exclusion is available in the
      robustness-only (DP-off) configuration.

  Per round the server runs TWO Gaussian queries: the noised trimmed mean
  (multiplier z_delta relative to its sensitivity) and the noised
  below-threshold count for private adaptive clipping (Andrew et al. 2021;
  absolute noise sigma_b on a sensitivity-1 count). The two are accounted
  SEPARATELY and composed in the ledger, rho_round = rho(z_delta) + rho(sigma_b),
  exactly as Appendix D states (strictly valid; slightly more conservative than
  the combined-Gaussian equivalence of Andrew et al., Thm. 1).

  The per-node TNP embedding noise (models.py) is the second mechanism under
  the SAME edge-level adjacency. The orchestrator calibrates each mechanism to
  its share of the training budget (`budget_allocation.tnp_fraction_of_training`)
  and folds the TNP RDP curve into this ledger every round via
  `FederatedServer.account_external_rdp`, so `get_privacy_state()` reports the
  JOINT spend — the number the paper must quote.

  Compression note: with error feedback, the error buffer is unbounded, so the
  TRANSMITTED vector is re-clipped to C_t inside the compressor
  (`post_compression_clip`); without this the server noise would not cover the
  sensitivity and the guarantee would be void.

Target: IEEE Transactions on Knowledge and Data Engineering (TKDE)
"""

import copy
import logging
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


# ============================================================================
# Small numerical helpers
# ============================================================================

def inverse_normal_cdf(p: float) -> float:
    """
    Inverse of the standard normal CDF, Phi^{-1}(p), via the Acklam rational
    approximation (max abs error < 1.15e-9). Dependency-free (no SciPy).

    Used to compute the ALIE deviation factor z = Phi^{-1}(ratio).
    """
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf

    # Coefficients for the rational approximation.
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)




# ============================================================================
# Renyi Differential Privacy Accountant (with calibration)
# ============================================================================

class RenyiPrivacyAccountant:
    """
    Renyi DP (RDP) accountant for federated learning.

    Tracks cumulative privacy cost across rounds (RDP composes additively in the
    Renyi divergence), then converts to (eps, delta)-DP via optimal-order
    selection. Critically, also *inverts* the accountant to calibrate the noise
    multiplier to a target epsilon — the step the previous implementation
    skipped with a heuristic.

    References:
      - Mironov (2017): RDP and the Gaussian-mechanism RDP, eps_RDP(a) = a/(2 sigma^2).
      - Wang, Balle, Kasiviswanathan (2019): subsampled RDP amplification.
      - RDP -> (eps, delta) conversion: eps = min_a [ eps_RDP(a) + log(1/delta)/(a-1) ].
        (For the tightest accounting in the camera-ready numbers, a PRV / numerical
         accountant in the sense of Gopi et al. (2021) may be substituted; the
         interface below is accountant-agnostic.)

    Args:
        delta: target delta for the final (eps, delta)-DP conversion.
        orders: RDP orders alpha to evaluate (denser near 1 gives tighter bounds).
    """

    def __init__(
        self,
        delta: float = 1e-5,
        orders: Optional[List[float]] = None,
    ):
        self.delta = delta
        default_orders = [
            1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0,
            20.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 256.0, 512.0, 1024.0,
        ]
        self.orders = np.array(orders if orders else default_orders, dtype=np.float64)

        # Accumulated RDP cost per order: eps_RDP(a) = sum_t eps_t(a).
        self._rdp_costs = np.zeros_like(self.orders, dtype=np.float64)
        self._round_history: List[Dict[str, float]] = []

    # ----- core RDP of the (subsampled) Gaussian mechanism --------------------

    def _compute_rdp_gaussian(
        self,
        noise_multiplier: float,
        alpha: np.ndarray,
    ) -> np.ndarray:
        """RDP of the Gaussian mechanism (sensitivity-1 query): eps_RDP(a) = a/(2 sigma^2)."""
        if noise_multiplier <= 0:
            return np.full_like(alpha, float("inf"))
        return alpha / (2.0 * noise_multiplier ** 2)

    def _compute_rdp_subsampled(
        self,
        noise_multiplier: float,
        sample_rate: float,
        alpha: np.ndarray,
    ) -> np.ndarray:
        """
        RDP of the Poisson-subsampled Gaussian mechanism (Wang et al. 2019).

        For integer orders a >= 2 we evaluate the exact binomial bound
            eps_sub(a) <= (1/(a-1)) log( sum_{j=0}^{a} C(a,j) q^j (1-q)^{a-j}
                                          exp( (j-1) * j / (2 sigma^2) ) ),
        and for non-integer orders we use the standard second-order surrogate.
        """
        if sample_rate >= 1.0:
            return self._compute_rdp_gaussian(noise_multiplier, alpha)
        if sample_rate <= 0.0:
            return np.zeros_like(alpha)
        if noise_multiplier <= 0:
            return np.full_like(alpha, float("inf"))

        result = np.zeros_like(alpha)
        rdp_base = self._compute_rdp_gaussian(noise_multiplier, alpha)
        for i, a in enumerate(alpha):
            if a <= 1.0:
                result[i] = rdp_base[i]
                continue
            if abs(a - round(a)) < 1e-6:
                a_int = int(round(a))
                log_terms = []
                for j in range(a_int + 1):
                    log_binom = (
                        math.lgamma(a_int + 1)
                        - math.lgamma(j + 1)
                        - math.lgamma(a_int - j + 1)
                    )
                    log_q = j * math.log(max(sample_rate, 1e-30))
                    log_1mq = (a_int - j) * math.log(max(1.0 - sample_rate, 1e-30))
                    log_rdp = 0.0 if j <= 1 else (j - 1) * j / (2.0 * noise_multiplier ** 2)
                    log_terms.append(log_binom + log_q + log_1mq + log_rdp)
                max_log = max(log_terms)
                result[i] = (
                    max_log + math.log(sum(math.exp(lt - max_log) for lt in log_terms))
                ) / (a - 1.0)
            else:
                # Non-integer order under subsampling: the second-order surrogate
                # is NOT a valid upper bound. Renyi divergence is non-decreasing
                # in the order, so evaluate the exact integer bound at ceil(a):
                # eps(a) <= eps(ceil(a)). This keeps the full order grid usable
                # while every reported value remains a certified upper bound.
                a_up = int(math.ceil(a))
                result[i] = self._compute_rdp_subsampled(
                    noise_multiplier, sample_rate, np.array([float(a_up)])
                )[0]
        return result

    # ----- non-mutating queries (used by the calibration search) --------------

    def rdp_for_round(self, noise_multiplier: float, sample_rate: float) -> np.ndarray:
        """Per-round RDP vector (one entry per order). Does not mutate state."""
        return self._compute_rdp_subsampled(noise_multiplier, sample_rate, self.orders)

    def epsilon_for(
        self,
        noise_multiplier: float,
        sample_rate: float,
        num_steps: int,
    ) -> float:
        """Forward query: (eps at self.delta) if we ran `num_steps` rounds at this sigma."""
        rdp = self.rdp_for_round(noise_multiplier, sample_rate) * num_steps
        log_delta_inv = math.log(1.0 / self.delta)
        eps_candidates = rdp + log_delta_inv / (self.orders - 1.0)
        return float(np.min(eps_candidates))

    def calibrate_noise_multiplier(
        self,
        target_epsilon: float,
        sample_rate: float,
        num_steps: int,
        sigma_lo: float = 0.2,
        sigma_hi: float = 200.0,
        tol: float = 1e-3,
        max_iter: int = 100,
    ) -> float:
        """
        Find the smallest noise multiplier sigma such that running `num_steps`
        subsampled-Gaussian rounds satisfies (target_epsilon, delta)-DP.

        This is the calibration the old `_compute_noise_multiplier` heuristic
        omitted. eps is monotonically decreasing in sigma, so we bisect.

        Returns the calibrated sigma (the dimensionless noise multiplier; the
        actual additive noise is sigma * sensitivity).
        """
        if target_epsilon <= 0:
            return sigma_hi

        # Expand the upper bound until it satisfies the target (in case the
        # default range is too tight for a very small epsilon).
        hi = sigma_hi
        for _ in range(20):
            if self.epsilon_for(hi, sample_rate, num_steps) <= target_epsilon:
                break
            hi *= 2.0
        else:
            logger.warning(
                "calibrate_noise_multiplier: could not reach target epsilon=%.4g; "
                "returning sigma=%.3g.", target_epsilon, hi
            )
            return hi

        lo = sigma_lo
        if self.epsilon_for(lo, sample_rate, num_steps) <= target_epsilon:
            return lo  # even tiny noise already suffices (degenerate case)

        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            eps_mid = self.epsilon_for(mid, sample_rate, num_steps)
            if eps_mid > target_epsilon:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol:
                break
        return hi  # round up (more noise) to stay within budget

    def calibrate_two_query(
        self,
        target_epsilon: float,
        sample_rate: float,
        num_steps: int,
        bit_sigma_floor: float,
        sigma_lo: float = 0.2,
        sigma_hi: float = 200.0,
        tol: float = 1e-3,
        max_iter: int = 100,
    ) -> Tuple[float, float]:
        """
        Calibrate (z_delta, sigma_b) so that `num_steps` rounds, each running
        TWO Gaussian queries — the noised (trimmed) mean at multiplier z_delta
        and the noised below-threshold count at absolute std sigma_b — jointly
        satisfy (target_epsilon, delta)-DP with per-round RDP
            rho(z_delta) + rho(sigma_b)
        (the SEPARATE composition stated in Appendix D). The bit noise is tied
        to the update noise by sigma_b = max(bit_sigma_floor, z_delta): at large
        cohorts this reduces to the m/20 rule of Andrew et al. (their Sec. 5,
        chosen so the count noise barely perturbs quantile tracking); at small
        cohorts it never lets the count query dominate the ledger.

        Returns (z_delta, sigma_b). Both eps components are monotone decreasing
        in z_delta, so bisection applies.
        """
        if target_epsilon <= 0:
            return sigma_hi, max(bit_sigma_floor, sigma_hi)

        def eps_at(z: float) -> float:
            sb = max(bit_sigma_floor, z)
            rdp = (
                self.rdp_for_round(z, sample_rate)
                + self.rdp_for_round(sb, sample_rate)
            ) * num_steps
            cands = rdp + math.log(1.0 / self.delta) / (self.orders - 1.0)
            return float(np.min(cands))

        hi = sigma_hi
        for _ in range(20):
            if eps_at(hi) <= target_epsilon:
                break
            hi *= 2.0
        else:
            logger.warning(
                "calibrate_two_query: could not reach target epsilon=%.4g; "
                "returning z_delta=%.3g.", target_epsilon, hi
            )
            return hi, max(bit_sigma_floor, hi)

        lo = sigma_lo
        if eps_at(lo) <= target_epsilon:
            return lo, max(bit_sigma_floor, lo)
        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            if eps_at(mid) > target_epsilon:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol:
                break
        return hi, max(bit_sigma_floor, hi)

    # ----- mutating accounting -------------------------------------------------

    def step(
        self,
        noise_multiplier: float,
        sample_rate: float = 1.0,
        num_steps: int = 1,
    ) -> Dict[str, float]:
        """Accumulate RDP for one or more mechanism invocations (federated rounds)."""
        rdp_per_step = self._compute_rdp_subsampled(noise_multiplier, sample_rate, self.orders)
        self._rdp_costs += rdp_per_step * num_steps
        eps, delta, opt_order = self.get_privacy_spent()
        round_info = {
            "epsilon": eps,
            "delta": delta,
            "optimal_order": opt_order,
            "noise_multiplier": noise_multiplier,
            "sample_rate": sample_rate,
        }
        self._round_history.append(round_info)
        return round_info

    def add_rdp(self, rdp_vector: np.ndarray) -> None:
        """
        Compose an externally-computed RDP curve into this ledger.

        Used to fold in a *second* mechanism — notably the per-node TNP
        embedding noise (models.py) — so the reported (eps, delta) reflects the
        joint privacy cost of both noise sources, not each in isolation.
        `rdp_vector` must be aligned with `self.orders`.
        """
        rdp_vector = np.asarray(rdp_vector, dtype=np.float64)
        if rdp_vector.shape != self.orders.shape:
            raise ValueError(
                f"add_rdp: expected shape {self.orders.shape}, got {rdp_vector.shape}. "
                "Provide RDP evaluated at the same orders as this accountant."
            )
        self._rdp_costs += rdp_vector

    def get_privacy_spent(self) -> Tuple[float, float, float]:
        """Convert accumulated RDP to (eps, delta)-DP via optimal-order selection."""
        log_delta_inv = math.log(1.0 / self.delta)
        eps_candidates = self._rdp_costs + log_delta_inv / (self.orders - 1.0)
        opt_idx = int(np.argmin(eps_candidates))
        return float(eps_candidates[opt_idx]), self.delta, float(self.orders[opt_idx])

    def get_budget_remaining(self, epsilon_total: float) -> float:
        """Remaining epsilon (negative => budget exceeded)."""
        eps_spent, _, _ = self.get_privacy_spent()
        return epsilon_total - eps_spent

    def get_history(self) -> List[Dict[str, float]]:
        return self._round_history

    def reset(self) -> None:
        self._rdp_costs = np.zeros_like(self.orders, dtype=np.float64)
        self._round_history.clear()


# ============================================================================
# Private Adaptive Clipping (Andrew et al., NeurIPS 2021)
# ============================================================================

class PrivateAdaptiveClipper:
    """
    Differentially private adaptive L2 clipping for user-level DP-FedAvg.

    The clip bound C_t is adapted to track a target quantile gamma of the
    per-client update-norm distribution using online gradient descent on the
    quantile (pinball) loss, whose gradient at C is exactly (b_bar - gamma)
    where b_bar is the fraction of clients with norm <= C. Crucially, the
    fraction is computed from a DP-NOISED count, so the adaptation is part of
    the DP mechanism and consumes (a tiny, accounted) share of the budget.

    This replaces the previous EMA-of-raw-gradient-norms scheme, which read the
    raw (un-noised) data and falsely claimed to be post-processing.

    Two strategies:
      - "private_quantile" (default, matches the paper's adaptive claim): the
        geometric update C <- C * exp(-lr * (b_tilde - gamma)).
      - "fixed": constant C (the conservative, zero-extra-budget fallback).

    Args:
        target_quantile: gamma, the norm quantile to clip at (e.g. 0.95).
        init_bound: initial clip bound C_0.
        lr_clip: learning rate eta_C for the geometric update (Andrew et al. use 0.2).
        min_bound, max_bound: clamp range for C_t.
        strategy: "private_quantile" or "fixed".
    """

    def __init__(
        self,
        target_quantile: float = 0.95,
        init_bound: float = 1.0,
        lr_clip: float = 0.2,
        min_bound: float = 0.1,
        max_bound: float = 10.0,
        strategy: str = "private_quantile",
    ):
        self.target_quantile = target_quantile
        self.current_bound = float(init_bound)
        self.lr_clip = lr_clip
        self.min_bound = min_bound
        self.max_bound = max_bound
        self.strategy = strategy
        self._history: List[Dict[str, float]] = []

    @staticmethod
    def clip_flat(flat: Tensor, bound: float) -> Tuple[Tensor, float, int]:
        """
        Clip a flat vector to L2 norm `bound`.

        Returns (clipped_vector, original_norm, below_bit) where below_bit is
        1 if the original norm was <= bound, else 0.
        """
        norm = float(torch.norm(flat, 2).item())
        below = 1 if norm <= bound else 0
        if norm > bound:
            flat = flat * (bound / (norm + 1e-12))
        return flat, norm, below

    def clip_update(
        self,
        update: Dict[str, Tensor],
        bound: Optional[float] = None,
    ) -> Tuple[Dict[str, Tensor], float, int]:
        """Clip a parameter-update dict to the current (or given) L2 bound."""
        C = self.current_bound if bound is None else bound
        names = list(update.keys())
        flat = torch.cat([update[n].flatten() for n in names])
        clipped_flat, norm, below = self.clip_flat(flat, C)

        # Scatter back into the original shapes.
        out, offset = {}, 0
        for n in names:
            numel = update[n].numel()
            out[n] = clipped_flat[offset:offset + numel].view_as(update[n])
            offset += numel
        return out, norm, below

    def private_update_bound(
        self,
        num_below: int,
        num_clients: int,
        sigma_b: float,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, float]:
        """
        DP geometric update of the clip bound from a noised below-threshold count.

        b_tilde = (num_below + N(0, sigma_b^2)) / num_clients
        C_{t+1} = clip( C_t * exp(-lr * (b_tilde - gamma)), min, max )

        The Gaussian noise on the integer count (sensitivity 1 w.r.t. one user)
        is what makes the released b_tilde — and therefore C_{t+1} — DP. Its cost
        is accounted by the server as a second Gaussian query each round,
        rho(z_delta) + rho(sigma_b) (Appendix D).
        """
        if self.strategy == "fixed":
            self._history.append({"bound": self.current_bound, "b_tilde": float("nan")})
            return {"bound": self.current_bound, "b_tilde": float("nan"), "sigma_b": sigma_b}

        noise = torch.randn(1, generator=generator).item() * sigma_b if sigma_b > 0 else 0.0
        b_tilde = (num_below + noise) / max(num_clients, 1)
        b_tilde = min(1.0, max(0.0, b_tilde))

        new_bound = self.current_bound * math.exp(-self.lr_clip * (b_tilde - self.target_quantile))
        self.current_bound = float(min(self.max_bound, max(self.min_bound, new_bound)))

        rec = {"bound": self.current_bound, "b_tilde": b_tilde, "sigma_b": sigma_b}
        self._history.append(rec)
        return rec

    def get_history(self) -> List[Dict[str, float]]:
        return self._history


# ============================================================================
# CONTRIBUTION 2: Coordinate-wise Trimmed Mean Aggregation (PRFGA core)
# ============================================================================

class CoordinateTrimmedMeanAggregator:
    """
    Coordinate-wise trimmed mean with adaptive trimming (PRFGA core).

    For each coordinate j, sort the K client values, drop the beta*K smallest
    and beta*K largest, and average the rest. beta adapts to the estimated
    Byzantine fraction from the spectral detector:
        beta_adaptive = min(beta_max, estimated_byzantine + margin).

    IMPORTANT (privacy):
        This aggregator returns the *raw* trimmed mean. Server-side momentum and
        the server learning rate are applied by the server AFTER DP noise is
        added (they are post-processing of the privatized aggregate). Keeping
        them out of this class is what makes the per-round DP accounting valid.
        The `momentum`/`server_lr` constructor args are retained for backward
        compatibility and are intentionally NOT applied here.

    Convergence (paper Section V, Theorem 2): under L-smoothness, sigma^2-bounded
    variance, and beta < 1/2 Byzantine fraction, after T rounds,
        E[||grad F(theta_T)||^2] <= O(1/sqrt(KT)) + O(eta L sigma^2 / K)
                                     + O(beta^2 sigma^2 / K),
    the last term being the unavoidable Byzantine cost (vanishes at beta = 0).

    Args:
        trimming_fraction: base beta to trim from each tail.
        adaptive: enable adaptive trimming from the estimated Byzantine fraction.
        adaptive_margin: safety margin added to the estimate.
        max_trimming_fraction: cap on beta.
        momentum, nesterov, server_lr: retained for API compatibility (NOT applied here).
    """

    def __init__(
        self,
        trimming_fraction: float = 0.1,
        adaptive: bool = True,
        adaptive_margin: float = 0.05,
        max_trimming_fraction: float = 0.4,
        momentum: float = 0.0,
        nesterov: bool = False,
        server_lr: float = 1.0,
    ):
        self.base_beta = trimming_fraction
        self.current_beta = trimming_fraction
        self.adaptive = adaptive
        self.adaptive_margin = adaptive_margin
        self.max_beta = max_trimming_fraction
        self._last_stats: Dict[str, Any] = {}

    def aggregate(
        self,
        client_updates: List[Dict[str, Tensor]],
        estimated_byzantine_fraction: float = 0.0,
    ) -> Dict[str, Tensor]:
        """Aggregate client updates with coordinate-wise trimmed mean (no momentum/lr)."""
        if not client_updates:
            raise ValueError("No client updates to aggregate.")
        K = len(client_updates)

        if self.adaptive and estimated_byzantine_fraction > 0:
            self.current_beta = min(self.max_beta, estimated_byzantine_fraction + self.adaptive_margin)
        else:
            self.current_beta = self.base_beta

        num_trim = int(math.floor(self.current_beta * K))
        if K - 2 * num_trim < 1:
            num_trim = max(0, (K - 1) // 2)
            logger.warning(
                "Reduced trimming to trim=%d (only %d clients).", num_trim, K
            )

        global_update: Dict[str, Tensor] = {}
        param_names = list(client_updates[0].keys())
        trimmed_total, total_coords = 0, 0

        for name in param_names:
            stacked = torch.stack([u[name] for u in client_updates], dim=0)  # [K, *shape]
            shape = stacked.shape[1:]
            flat = stacked.view(K, -1)                                        # [K, D]
            D = flat.size(1)

            if num_trim > 0 and K > 2 * num_trim:
                sorted_vals, _ = torch.sort(flat, dim=0)
                kept = sorted_vals[num_trim:K - num_trim, :]
                agg = kept.mean(dim=0)
                trimmed_total += 2 * num_trim * D
            else:
                agg = flat.mean(dim=0)

            total_coords += D
            global_update[name] = agg.view(shape)

        self._last_stats = {
            "num_clients": K,
            "trimming_fraction": self.current_beta,
            "num_trimmed_per_side": num_trim,
            "effective_clients": K - 2 * num_trim,
            "total_coordinates": total_coords,
            "trimmed_coordinates": trimmed_total,
            "estimated_byzantine": estimated_byzantine_fraction,
        }
        return global_update

    def get_aggregation_stats(self) -> Dict[str, Any]:
        return self._last_stats.copy()

    def reset_momentum(self) -> None:
        """Retained for API compatibility (momentum now lives on the server)."""
        return None


# ============================================================================
# Spectral Byzantine Detector
# ============================================================================

class SpectralByzantineDetector:
    """
    Byzantine-client detection via spectral analysis of the update matrix.

    Steps:
      1. Stack flattened client updates into M in R^{K x d}; center it.
      2. Take the top-k right singular vectors of M (truncated SVD).
      3. Project each update onto that subspace; measure the residual norm.
      4. Flag clients whose residual is an outlier under a robust modified
         z-score on the residuals (median + MAD), i.e. residual far from the
         honest cluster in the principal-subspace complement.

    Honest clients optimize a shared objective, so their updates concentrate in
    a low-dimensional subspace and have small residuals; updates engineered to
    move the aggregate tend to have larger residuals. Detection is paired with a
    reputation system: repeatedly-flagged clients lose reputation and are
    excluded from selection.

    Note: the modified z-score uses the MAD consistency constant 0.6745 so the
    threshold is interpretable in standard-deviation units for Gaussian
    residuals. Stealthy attacks (ALIE / AGR-tailored min-max) are designed to
    keep residuals inside the honest spread; the Byzantine experiments report
    detection rate and F1 under exactly those attacks.

    Args:
        num_components: number of top singular vectors (k).
        outlier_threshold: modified-z threshold for flagging.
        reputation_*: reputation-system parameters.
    """

    def __init__(
        self,
        num_components: int = 3,
        outlier_threshold: float = 2.5,
        reputation_enabled: bool = True,
        reputation_initial: float = 1.0,
        reputation_decay: float = 0.95,
        reputation_recovery: float = 0.1,
        reputation_threshold: float = 0.3,
    ):
        self.num_components = num_components
        self.outlier_threshold = outlier_threshold
        self.reputation_enabled = reputation_enabled
        self.reputation_initial = reputation_initial
        self.reputation_decay = reputation_decay
        self.reputation_recovery = reputation_recovery
        self.reputation_threshold = reputation_threshold
        self._reputations: Dict[int, float] = {}
        self._history: List[Dict] = []

    def detect(
        self,
        client_updates: Dict[int, Dict[str, Tensor]],
    ) -> Tuple[List[int], float]:
        """
        Detect Byzantine clients.

        Returns (byzantine_ids, estimated_fraction) where byzantine_ids is the
        union of spectrally-detected clients and reputation-excluded clients
        (the set to drop before aggregation), and estimated_fraction is the
        SPECTRALLY-detected fraction only (used to set the adaptive trim beta,
        so the reputation feedback loop does not inflate trimming).
        """
        client_ids = list(client_updates.keys())
        K = len(client_ids)
        if K < 4:
            return [], 0.0

        for cid in client_ids:
            self._reputations.setdefault(cid, self.reputation_initial)

        flat_updates = [
            torch.cat([v.flatten() for v in client_updates[cid].values()])
            for cid in client_ids
        ]
        M = torch.stack(flat_updates, dim=0)
        M_centered = M - M.mean(dim=0, keepdim=True)

        k = min(self.num_components, K - 1, M.size(1))
        try:
            _, _, Vh = torch.linalg.svd(M_centered, full_matrices=False)
            V_k = Vh[:k, :]
            projections = M_centered @ V_k.T @ V_k
            residuals = torch.norm(M_centered - projections, dim=1)
        except RuntimeError:
            logger.warning("SVD failed in Byzantine detection; using norm-based residuals.")
            residuals = torch.norm(M_centered, dim=1)

        median_res = residuals.median()
        mad = (residuals - median_res).abs().median()
        if mad < 1e-8:
            mad = residuals.std() + 1e-8
        mod_z = 0.6745 * (residuals - median_res) / mad

        spectral_mask = mod_z > self.outlier_threshold
        spectral_ids = [client_ids[i] for i in range(K) if bool(spectral_mask[i])]
        estimated_fraction = len(spectral_ids) / K  # spectral-only (drives adaptive beta)

        # Reputation: decay spectral detections, recover others; then exclude
        # any client whose reputation has fallen below threshold.
        self._update_reputations(client_ids, set(spectral_ids))
        excluded = [
            cid for cid in client_ids
            if self.reputation_enabled
            and self._reputations.get(cid, 1.0) < self.reputation_threshold
        ]
        byzantine_ids = sorted(set(spectral_ids) | set(excluded))

        self._history.append({
            "num_clients": K,
            "num_spectral": len(spectral_ids),
            "num_excluded_reputation": len(excluded),
            "num_byzantine_total": len(byzantine_ids),
            "estimated_fraction": estimated_fraction,
            "residual_mean": float(residuals.mean()),
            "residual_std": float(residuals.std()),
            "threshold_used": self.outlier_threshold,
        })
        return byzantine_ids, estimated_fraction

    def _update_reputations(self, all_ids: List[int], flagged: set) -> None:
        if not self.reputation_enabled:
            return
        for cid in all_ids:
            if cid in flagged:
                self._reputations[cid] *= self.reputation_decay
            else:
                self._reputations[cid] = min(
                    self.reputation_initial,
                    self._reputations[cid] + self.reputation_recovery,
                )

    def get_reputations(self) -> Dict[int, float]:
        return self._reputations.copy()

    def get_detection_history(self) -> List[Dict]:
        return self._history

    def is_excluded(self, client_id: int) -> bool:
        if not self.reputation_enabled:
            return False
        return self._reputations.get(client_id, self.reputation_initial) < self.reputation_threshold


# ============================================================================
# Gradient Compressor (top-k sparsification + error feedback)
# ============================================================================

class GradientCompressor:
    """
    Top-k gradient sparsification with error feedback (Stich et al. 2018).

    Keeps the top-`compression_ratio` fraction of coordinates by magnitude; the
    residual is accumulated and re-injected next round so compression is
    asymptotically unbiased.

    Args:
        compression_ratio: fraction of coordinates kept (e.g. 0.1 = top 10%).
        error_feedback: accumulate the un-sent residual across rounds.
    """

    def __init__(self, compression_ratio: float = 0.1, error_feedback: bool = True):
        self.compression_ratio = compression_ratio
        self.error_feedback = error_feedback
        self._error_buffers: Dict[str, Tensor] = {}

    def compress(
        self,
        gradients: Dict[str, Tensor],
        client_id: Optional[int] = None,
        clip_bound: Optional[float] = None,
    ) -> Tuple[Dict[str, Tensor], Dict[str, Any]]:
        """
        Compress an update dict via per-tensor top-k, with optional error
        feedback, and — when `clip_bound` is given — re-clip the TRANSMITTED
        sparse vector to that global L2 bound.

        DP requirement (Appendix D): the error buffer accumulates un-sent mass
        across rounds and is unbounded, so top-k(update + buffer) can exceed
        the clip bound even when the raw update was clipped. The server's noise
        is calibrated to a sensitivity proportional to C, therefore the vector
        that leaves the client MUST satisfy ||transmitted||_2 <= C. The error
        buffer is updated against the transmitted (post-clip) values, so error
        feedback remains exact: e_{t+1} = (update + e_t) - transmitted.
        """
        buffer_key = str(client_id) if client_id is not None else "default"
        compressed: Dict[str, Tensor] = {}
        worked: Dict[str, Tensor] = {}
        total_elements, kept_elements = 0, 0

        # Pass 1: error injection + per-tensor top-k selection.
        for name, grad in gradients.items():
            flat = grad.flatten()
            D = flat.numel()
            total_elements += D

            error_key = f"{buffer_key}_{name}"
            if self.error_feedback and error_key in self._error_buffers:
                flat = flat + self._error_buffers[error_key].to(flat.device)
            worked[name] = flat

            k = max(1, int(D * self.compression_ratio))
            _, top_idx = torch.topk(flat.abs(), k)
            kept_elements += k

            sparse = torch.zeros_like(flat)
            sparse[top_idx] = flat[top_idx]
            compressed[name] = sparse

        # Pass 2: global L2 re-clip of the transmitted vector (DP requirement).
        pre_clip_norm = float(
            torch.sqrt(sum(torch.sum(v ** 2) for v in compressed.values())).item()
        )
        transmitted_norm = pre_clip_norm
        if clip_bound is not None and clip_bound > 0 and pre_clip_norm > clip_bound:
            scale = clip_bound / (pre_clip_norm + 1e-12)
            for name in compressed:
                compressed[name] = compressed[name] * scale
            transmitted_norm = clip_bound

        # Pass 3: error-buffer update against what was ACTUALLY transmitted.
        for name, grad in gradients.items():
            if self.error_feedback:
                error_key = f"{buffer_key}_{name}"
                self._error_buffers[error_key] = (
                    (worked[name] - compressed[name]).detach().cpu()
                )
            compressed[name] = compressed[name].view(grad.shape)

        # Bytes: a top-k payload stores (value, index) pairs only for nonzeros.
        metadata = {
            "total_elements": total_elements,
            "kept_elements": kept_elements,
            "actual_ratio": kept_elements / max(total_elements, 1),
            "compression_factor": total_elements / max(kept_elements, 1),
            "bytes_original": total_elements * 4,          # dense float32
            "bytes_compressed": kept_elements * (4 + 4),   # value + int32 index
            "transmitted_norm": transmitted_norm,
            "pre_clip_transmitted_norm": pre_clip_norm,
        }
        return compressed, metadata

    def decompress(self, compressed: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """No-op: top-k output already carries zeros in dropped positions."""
        return compressed

    def reset_errors(self) -> None:
        self._error_buffers.clear()


def _batch_to_model_inputs(batch, device: torch.device) -> Tuple[Dict[str, Any], Tensor]:
    """
    Move a collated graph batch to `device` and build the FULL model input dict
    (including edge_sequences / sequence_lengths / node_timestamps when present).

    Single source of truth for model inputs on the federated side, used by
    local training, evaluation, AND the label-flip attack, so training and
    evaluation can never diverge in which inputs the model receives (this
    divergence previously depressed every round-level federated metric; the
    centralized fix lives in train.py:_extract_graph_batch).
    """
    inputs: Dict[str, Any] = {
        "node_features": batch.x.to(device),
        "edge_index": batch.edge_index.to(device),
        "edge_features": batch.edge_attr.to(device),
        "timestamps": batch.timestamps.to(device),
    }
    for opt in ("edge_sequences", "sequence_lengths", "node_timestamps"):
        val = getattr(batch, opt, None)
        inputs[opt] = val.to(device) if val is not None else None
    labels = batch.y.to(device)
    return inputs, labels


def _call_model(model: nn.Module, inputs: Dict[str, Any]):
    """Invoke the model with the canonical positional + optional inputs."""
    return model(
        inputs["node_features"], inputs["edge_index"],
        inputs["edge_features"], inputs["timestamps"],
        edge_sequences=inputs.get("edge_sequences"),
        sequence_lengths=inputs.get("sequence_lengths"),
        node_timestamps=inputs.get("node_timestamps"),
    )


# ============================================================================
# Byzantine attacks (for the resilience experiments)
# ============================================================================

class ByzantineAttack:
    """
    Byzantine attack strategies for resilience testing.

    Includes naive/optimized attacks (sign-flip, Gaussian, label-flip, scaled
    negative-mean) AND the stealthy / defense-aware attacks that Reviewer 2
    asked for: ALIE (Baruch et al., NeurIPS 2019) and the AGR-tailored min-max /
    min-sum attacks (Shejwalkar & Houmansadr, NDSS 2021). The stealthy attacks
    keep each malicious update inside the spread of benign updates while shifting
    the aggregate, which is precisely the regime that challenges spectral /
    trimmed-mean defenses.
    """

    # ----- helpers -----------------------------------------------------------

    @staticmethod
    def _stack_flat(updates: List[Dict[str, Tensor]]) -> Tuple[Tensor, List[str], List[torch.Size]]:
        names = list(updates[0].keys())
        shapes = [updates[0][n].shape for n in names]
        flats = torch.stack([torch.cat([u[n].flatten() for n in names]) for u in updates], dim=0)
        return flats, names, shapes  # flats: [K, D]

    @staticmethod
    def _unflatten(vec: Tensor, names: List[str], shapes: List[torch.Size]) -> Dict[str, Tensor]:
        out, offset = {}, 0
        for n, shp in zip(names, shapes):
            numel = int(np.prod(shp)) if len(shp) > 0 else 1
            out[n] = vec[offset:offset + numel].view(shp)
            offset += numel
        return out

    # ----- naive / simple attacks --------------------------------------------

    @staticmethod
    def sign_flip(honest_update: Dict[str, Tensor], scale: float = 1.0) -> Dict[str, Tensor]:
        """Negate (and optionally scale) the honest update."""
        return {name: -scale * val for name, val in honest_update.items()}

    @staticmethod
    def gaussian_noise(honest_update: Dict[str, Tensor], noise_std: float = 10.0) -> Dict[str, Tensor]:
        """Add large Gaussian noise to overwhelm the true signal."""
        return {name: val + torch.randn_like(val) * noise_std for name, val in honest_update.items()}

    @staticmethod
    def label_flip(
        model: nn.Module,
        data_loader: DataLoader,
        global_params: Dict[str, Tensor],
        local_epochs: int,
        lr: float,
        device: torch.device,
    ) -> Dict[str, Tensor]:
        """Train locally with fraud/legitimate labels swapped."""
        model.load_state_dict(global_params, strict=False)
        model.train()
        model.to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        for _ in range(local_epochs):
            for batch in data_loader:
                inputs, labels = _batch_to_model_inputs(batch, device)
                labels = 1 - labels  # flipped
                optimizer.zero_grad()
                logits, _ = _call_model(model, inputs)
                loss = F.cross_entropy(logits, labels)
                loss.backward()
                optimizer.step()
        return {
            name: param.data - global_params[name].to(device)
            for name, param in model.named_parameters()
            if param.requires_grad and name in global_params
        }

    @staticmethod
    def scaled_negative_mean(
        honest_updates: List[Dict[str, Tensor]],
        num_byzantine: int,
        norm_percentile: float = 75.0,
    ) -> List[Dict[str, Tensor]]:
        """
        Scaled negative-mean attack (a simple optimized baseline).

        Sends -lambda * mean(honest), with lambda chosen so the malicious norm
        matches a percentile of the honest norm distribution. NOTE: this is a
        crude approximation, NOT the full Fang et al. (2020) optimized attack;
        for a genuine defense-aware optimized attack use `min_max` / `min_sum`.
        The legacy name `inner_product_manipulation` aliases this method.
        """
        if not honest_updates or num_byzantine <= 0:
            return []
        mean_update = {
            name: torch.stack([u[name] for u in honest_updates]).mean(dim=0)
            for name in honest_updates[0]
        }
        honest_norms = [
            float(torch.sqrt(sum(torch.sum(v ** 2) for v in u.values())).item())
            for u in honest_updates
        ]
        target_norm = float(np.percentile(honest_norms, norm_percentile))
        mean_norm = float(torch.sqrt(sum(torch.sum(v ** 2) for v in mean_update.values())).item())
        scale = target_norm / mean_norm if mean_norm > 1e-8 else 1.0
        byz = {name: -scale * val for name, val in mean_update.items()}
        return [copy.deepcopy(byz) for _ in range(num_byzantine)]

    # Legacy alias (kept so existing callers/configs keep working).
    @staticmethod
    def inner_product_manipulation(
        honest_updates: List[Dict[str, Tensor]],
        num_byzantine: int,
    ) -> List[Dict[str, Tensor]]:
        return ByzantineAttack.scaled_negative_mean(honest_updates, num_byzantine)

    # ----- stealthy / defense-aware attacks ----------------------------------

    @staticmethod
    def alie(
        honest_updates: List[Dict[str, Tensor]],
        num_byzantine: int,
        num_total_clients: int,
        direction: str = "negative",
    ) -> List[Dict[str, Tensor]]:
        """
        ALIE — "A Little Is Enough" (Baruch et al., NeurIPS 2019), Algorithm 3.

        Per coordinate, set the malicious value to mu -/+ z_max * sigma, where
        mu, sigma are the benign mean/std (estimated from the honest updates) and
            s     = floor(n/2 + 1) - m
            z_max = max(0, Phi^{-1}( (n - m - s) / (n - m) )).
        Staying within z_max standard deviations of the per-coordinate mean keeps
        the malicious updates inside the benign spread, so coordinate-wise
        defenses (trimmed mean, median, Krum) cannot separate them, yet the
        aggregate is pulled toward the malicious direction.
        """
        if not honest_updates or num_byzantine <= 0:
            return []
        n, m = num_total_clients, num_byzantine
        s = math.floor(n / 2.0 + 1) - m
        denom = max(n - m, 1)
        ratio = (n - m - s) / denom
        ratio = min(1.0 - 1e-6, max(1e-6, ratio))
        z_max = max(0.0, inverse_normal_cdf(ratio))

        flats, names, shapes = ByzantineAttack._stack_flat(honest_updates)
        mu = flats.mean(dim=0)
        sigma = flats.std(dim=0)
        sign = -1.0 if direction == "negative" else 1.0
        mal_vec = mu + sign * z_max * sigma
        mal = ByzantineAttack._unflatten(mal_vec, names, shapes)
        return [copy.deepcopy(mal) for _ in range(num_byzantine)]

    @staticmethod
    def _perturbation(flats: Tensor, dev_type: str) -> Tensor:
        """Perturbation direction for AGR-tailored attacks (Shejwalkar & Houmansadr)."""
        mu = flats.mean(dim=0)
        if dev_type == "sign":
            return -torch.sign(mu)
        if dev_type == "unit_vec":
            return -mu / (torch.norm(mu) + 1e-12)
        return -flats.std(dim=0)  # "std" (default)

    @staticmethod
    def min_max(
        honest_updates: List[Dict[str, Tensor]],
        num_byzantine: int,
        dev_type: str = "std",
        gamma_init: float = 10.0,
        n_iter: int = 30,
    ) -> List[Dict[str, Tensor]]:
        """
        AGR-tailored min-max attack (Shejwalkar & Houmansadr, NDSS 2021).

        Malicious vector = mu + gamma * perturbation, with the largest gamma such
        that the malicious vector's MAX distance to any benign update does not
        exceed the MAX pairwise distance among benign updates:
            max_i || mal - g_i ||  <=  max_{i,j} || g_i - g_j ||.
        gamma is found by bisection. This directly targets distance/spectral
        based defenses (including PRFGA's SVD-residual detector).
        """
        if not honest_updates or num_byzantine <= 0:
            return []
        flats, names, shapes = ByzantineAttack._stack_flat(honest_updates)
        mu = flats.mean(dim=0)
        pert = ByzantineAttack._perturbation(flats, dev_type)

        dists = torch.cdist(flats, flats, p=2)
        max_benign_dist = float(dists.max().item())

        lo, hi = 0.0, gamma_init
        # Expand hi until the constraint is first violated, then bisect.
        for _ in range(n_iter):
            cand = mu + hi * pert
            d = torch.norm(flats - cand.unsqueeze(0), dim=1).max().item()
            if d > max_benign_dist:
                break
            hi *= 2.0
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            cand = mu + mid * pert
            d = torch.norm(flats - cand.unsqueeze(0), dim=1).max().item()
            if d <= max_benign_dist:
                lo = mid
            else:
                hi = mid
        mal_vec = mu + lo * pert
        mal = ByzantineAttack._unflatten(mal_vec, names, shapes)
        return [copy.deepcopy(mal) for _ in range(num_byzantine)]

    @staticmethod
    def min_sum(
        honest_updates: List[Dict[str, Tensor]],
        num_byzantine: int,
        dev_type: str = "std",
        gamma_init: float = 10.0,
        n_iter: int = 30,
    ) -> List[Dict[str, Tensor]]:
        """
        AGR-tailored min-sum attack (Shejwalkar & Houmansadr, NDSS 2021).

        Like min_max, but the constraint bounds the SUM of squared distances:
            sum_i || mal - g_i ||^2  <=  max_i sum_j || g_i - g_j ||^2.
        """
        if not honest_updates or num_byzantine <= 0:
            return []
        flats, names, shapes = ByzantineAttack._stack_flat(honest_updates)
        mu = flats.mean(dim=0)
        pert = ByzantineAttack._perturbation(flats, dev_type)

        dists_sq = torch.cdist(flats, flats, p=2) ** 2
        max_sum_sq = float(dists_sq.sum(dim=1).max().item())

        lo, hi = 0.0, gamma_init
        for _ in range(n_iter):
            cand = mu + hi * pert
            s = (torch.norm(flats - cand.unsqueeze(0), dim=1) ** 2).sum().item()
            if s > max_sum_sq:
                break
            hi *= 2.0
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            cand = mu + mid * pert
            s = (torch.norm(flats - cand.unsqueeze(0), dim=1) ** 2).sum().item()
            if s <= max_sum_sq:
                lo = mid
            else:
                hi = mid
        mal_vec = mu + lo * pert
        mal = ByzantineAttack._unflatten(mal_vec, names, shapes)
        return [copy.deepcopy(mal) for _ in range(num_byzantine)]


# ============================================================================
# Federated Client
# ============================================================================

class FederatedClient:
    """
    Client-side logic for one organization holding a local temporal subgraph.

    Per round: load the global model, train locally, form the update
    Delta = theta_local - theta_global, optionally clip it to the *shared* DP
    bound C_t broadcast by the server, report whether the (pre-clip) norm was
    below C_t (the bit needed for private quantile clipping), and compress.

    The DP clip uses one common bound for all clients (set by the server), which
    is what makes the per-user sensitivity uniform; clients no longer adapt their
    own bound from raw data (the previous leak).

    Args:
        client_id, model, local_data, config, device: standard.
    """

    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        local_data: Dict[str, DataLoader],
        config: Dict,
        device: Optional[torch.device] = None,
    ):
        self.client_id = client_id
        self.model = model
        self.local_data = local_data
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        fed_cfg = config.get("federated", {})
        train_cfg = config.get("training", {}).get("federated", {})
        loss_cfg = config.get("training", {}).get("loss", {})
        comp_cfg = fed_cfg.get("compression", {})

        self.local_epochs = fed_cfg.get("local_epochs", 3)
        self.local_lr = train_cfg.get("local_lr", 1e-3)
        self.local_momentum = train_cfg.get("local_momentum", 0.9)
        self.weight_decay = train_cfg.get("local_weight_decay", 1e-4)
        self.gradient_clip_norm = train_cfg.get("local_gradient_clip_norm", 1.0)
        self.fedprox_mu = train_cfg.get("fedprox_mu", 0.0)

        self.loss_type = loss_cfg.get("type", "focal")
        self.focal_gamma = loss_cfg.get("focal_gamma", 2.0)
        self.focal_alpha = loss_cfg.get("focal_alpha", 0.75)

        if comp_cfg.get("enabled", True):
            self.compressor = GradientCompressor(
                compression_ratio=comp_cfg.get("compression_ratio", 0.1),
                error_feedback=comp_cfg.get("error_feedback", True),
            )
        else:
            self.compressor = None

        self._data_stats: Optional[Dict] = None

    def _compute_loss(self, logits: Tensor, targets: Tensor) -> Tensor:
        if self.loss_type == "focal":
            return self._focal_loss(logits, targets)
        return F.cross_entropy(logits, targets)

    def _focal_loss(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Focal loss for class imbalance (Lin et al. 2017)."""
        ce = F.cross_entropy(logits, targets, reduction="none")
        p_t = torch.exp(-ce)
        alpha_t = torch.where(targets == 1, self.focal_alpha, 1.0 - self.focal_alpha)
        return (alpha_t * (1.0 - p_t) ** self.focal_gamma * ce).mean()

    def local_train(
        self,
        global_params: Dict[str, Tensor],
        round_num: int,
        clip_bound: Optional[float] = None,
    ) -> Tuple[Dict[str, Tensor], Dict[str, float]]:
        """
        Train locally and return (update, metrics).

        If `clip_bound` is given, the update is clipped to that shared L2 bound
        for DP and `metrics["below_bit"]` records whether the pre-clip norm was
        <= clip_bound (the input to private quantile clipping). If `clip_bound`
        is None (e.g. DP disabled or robustness-only study), no DP clip is applied.
        """
        self.model.load_state_dict(global_params, strict=False)
        self.model.to(self.device)
        self.model.train()

        global_dev = {n: p.clone().to(self.device) for n, p in global_params.items()}

        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.local_lr,
            momentum=self.local_momentum,
            weight_decay=self.weight_decay,
        )

        total_loss, total_samples, correct = 0.0, 0, 0
        train_loader = self.local_data.get("train")
        if train_loader is None:
            logger.warning("Client %s: no training data.", self.client_id)
            return {}, {}

        for _ in range(self.local_epochs):
            for batch in train_loader:
                inputs, labels = _batch_to_model_inputs(batch, self.device)
                optimizer.zero_grad()
                logits, _ = _call_model(self.model, inputs)
                loss = self._compute_loss(logits, labels)

                if self.fedprox_mu > 0:
                    prox = sum(
                        torch.sum((p - global_dev[n]) ** 2)
                        for n, p in self.model.named_parameters()
                        if n in global_dev
                    )
                    loss = loss + (self.fedprox_mu / 2.0) * prox

                loss.backward()
                # Optimization-stability clip (NOT the DP sensitivity clip).
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)
                optimizer.step()

                bs = labels.size(0)
                total_loss += loss.item() * bs
                total_samples += bs
                correct += (logits.argmax(dim=-1) == labels).sum().item()

        # Update Delta = theta_local - theta_global (on CPU for transport).
        update = {
            n: (p.data - global_dev[n]).detach().cpu()
            for n, p in self.model.named_parameters()
            if p.requires_grad and n in global_dev
        }

        # Shared DP clip + below-threshold bit (on the FULL pre-compression update).
        below_bit = 1
        update_norm = float(
            torch.sqrt(sum(torch.sum(v ** 2) for v in update.values())).item()
        )
        if clip_bound is not None and clip_bound > 0:
            below_bit = 1 if update_norm <= clip_bound else 0
            if update_norm > clip_bound:
                scale = clip_bound / (update_norm + 1e-12)
                update = {n: v * scale for n, v in update.items()}

        comm_meta: Dict[str, Any] = {}
        if self.compressor is not None:
            # [C2] The transmitted vector is re-clipped to the SAME bound inside
            # the compressor: with error feedback, top-k(update + error buffer)
            # is otherwise unbounded and would void the server's DP calibration.
            update, comm_meta = self.compressor.compress(
                update, client_id=self.client_id, clip_bound=clip_bound
            )

        metrics = {
            "loss": total_loss / max(total_samples, 1),
            "accuracy": correct / max(total_samples, 1),
            "num_samples": total_samples,
            "update_norm": update_norm,
            "below_bit": below_bit,
            **comm_meta,
        }
        return update, metrics

    def evaluate(
        self,
        global_params: Dict[str, Tensor],
        return_outputs: bool = False,
        threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Evaluate the global model on local validation data.

        [C6] Uses the SAME inputs as training (edge_sequences, sequence_lengths,
        node_timestamps) via the shared `_batch_to_model_inputs` helper — the
        previous version dropped them, so every round-level federated metric
        evaluated a model missing inputs it was trained with.

        Decisions are made on the fraud probability at `threshold` (default 0.5
        for round monitoring). For FINAL reported metrics, pass
        `return_outputs=True` and let the trainer apply the threshold selected
        on the pooled validation set — never tuned on test (see train.py, C12).
        """
        self.model.load_state_dict(global_params, strict=False)
        self.model.to(self.device)
        self.model.eval()
        val_loader = self.local_data.get("val")
        if val_loader is None:
            return {}

        total_loss, total_samples = 0.0, 0
        all_probs, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                inputs, labels = _batch_to_model_inputs(batch, self.device)
                logits, _ = _call_model(self.model, inputs)
                total_loss += F.cross_entropy(logits, labels).item() * labels.size(0)
                total_samples += labels.size(0)
                all_probs.append(F.softmax(logits, dim=-1)[:, 1].cpu())
                all_labels.append(labels.cpu())

        if total_samples == 0:
            return {}
        probs, labels = torch.cat(all_probs), torch.cat(all_labels)
        preds = (probs >= threshold).long()
        tp = ((preds == 1) & (labels == 1)).sum().item()
        fp = ((preds == 1) & (labels == 0)).sum().item()
        fn = ((preds == 0) & (labels == 1)).sum().item()
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        out: Dict[str, Any] = {
            "val_loss": total_loss / total_samples,
            "val_accuracy": (preds == labels).float().mean().item(),
            "val_f1": f1,
            "val_precision": precision,
            "val_recall": recall,
            "num_val_samples": total_samples,
        }
        if return_outputs:
            out["val_probs"] = probs
            out["val_labels"] = labels
        return out

    def get_data_statistics(self) -> Dict[str, Any]:
        """Local label distribution / entropy for client selection."""
        if self._data_stats is not None:
            return self._data_stats
        train_loader = self.local_data.get("train")
        if train_loader is None:
            return {"num_samples": 0}
        total, fraud = 0, 0
        for batch in train_loader:
            total += batch.y.size(0)
            fraud += (batch.y == 1).sum().item()
        entropy = 0.0
        if total > 0:
            for p in (fraud / total, (total - fraud) / total):
                if p > 0:
                    entropy -= p * math.log2(p)
        self._data_stats = {
            "num_samples": total,
            "fraud_count": fraud,
            "legitimate_count": total - fraud,
            "fraud_ratio": fraud / max(total, 1),
            "entropy": entropy,
        }
        return self._data_stats


# ============================================================================
# Federated Server
# ============================================================================

class FederatedServer:
    """
    Server-side PRFGA orchestration with calibrated central DP.

    Per round:
      1. Select clients — UNIFORM without replacement when DP is enabled
         (entropy/reputation weighting is data-dependent; see module docstring),
         entropy + reputation weighted otherwise.
      2. Broadcast the global model and the shared DP clip bound C_t.
      3. Collect (clipped, compressed, re-clipped) updates and below-threshold bits.
      4. Spectral Byzantine detection. Under DP: monitoring/reputation ONLY
         (no exclusion — exclusion has unbounded sensitivity); DP-off: filter.
      5. Coordinate-wise trimmed mean; trimming fraction FROZEN under DP.
      6. Add Gaussian noise at std z_delta * (2 * C_t) / (m - 2t): the exact
         replace-one-edge sensitivity of the trimmed mean of L2-C_t-clipped
         updates (Appendix E), with z_delta calibrated up front to the federated
         share of the training budget jointly with the clip-count query.
      7. Server momentum + learning rate (POST-processing of the noised aggregate).
      8. Apply to the global model; privately update C_{t+1}; account the round
         (rho(z_delta) + rho(sigma_b), plus the TNP curve folded in by the
         orchestrator) — the ledger reports the JOINT epsilon.
    """

    def __init__(self, global_model: nn.Module, config: Dict):
        self.global_model = global_model
        self.config = config

        fed_cfg = config.get("federated", {})
        agg_cfg = fed_cfg.get("aggregation", {})
        byz_cfg = fed_cfg.get("byzantine", {})
        sel_cfg = fed_cfg.get("client_selection", {})
        privacy_cfg = config.get("privacy", {})
        tnp_cfg = privacy_cfg.get("tnp", {})
        rdp_cfg = privacy_cfg.get("rdp", {})

        self.num_clients = fed_cfg.get("num_clients", 10)
        self.client_fraction = fed_cfg.get("client_fraction", 0.8)

        # Selection. [C5] Under DP, selection MUST be a data-independent,
        # uniform-without-replacement draw: (a) it is the sampling scheme the
        # subsampled-RDP amplification (Wang et al. 2019) is proved for, and
        # (b) entropy/reputation weights are functions of the raw data, so
        # weighted selection would itself leak and has no sensitivity analysis.
        self.selection_method = sel_cfg.get("method", "entropy_weighted")
        self.selection_temperature = sel_cfg.get("temperature", 1.0)
        self.min_selected = sel_cfg.get("min_selected", 3)
        self.dp_enabled = tnp_cfg.get("enabled", True)
        if self.dp_enabled and self.selection_method != "uniform":
            logger.warning(
                "DP is enabled: forcing client selection to 'uniform' "
                "(was '%s'). Entropy/reputation-weighted selection is only "
                "available in robustness-only (DP-off) runs.", self.selection_method
            )
            self.selection_method = "uniform"

        # Aggregation (trimmed mean) + server momentum (applied here, post-noise)
        self.aggregator = CoordinateTrimmedMeanAggregator(
            trimming_fraction=agg_cfg.get("trimming_fraction", 0.1),
            adaptive=agg_cfg.get("adaptive_trimming", True),
            adaptive_margin=agg_cfg.get("adaptive_margin", 0.05),
            max_trimming_fraction=agg_cfg.get("max_trimming_fraction", 0.4),
        )
        self.server_momentum = agg_cfg.get("momentum", 0.9)
        self.nesterov = agg_cfg.get("nesterov", False)
        self.server_lr = agg_cfg.get("server_lr", 1.0)
        self._momentum_buffer: Dict[str, Tensor] = {}

        # Byzantine detector
        self.byzantine_detection = byz_cfg.get("detection_enabled", True)
        self.detector = (
            SpectralByzantineDetector(
                num_components=byz_cfg.get("spectral_components", 3),
                outlier_threshold=byz_cfg.get("outlier_threshold", 2.5),
                reputation_enabled=byz_cfg.get("reputation_enabled", True),
                reputation_initial=byz_cfg.get("reputation_initial", 1.0),
                reputation_decay=byz_cfg.get("reputation_decay", 0.95),
                reputation_recovery=byz_cfg.get("reputation_recovery", 0.1),
                reputation_threshold=byz_cfg.get("reputation_threshold", 0.3),
            )
            if self.byzantine_detection else None
        )

        # Privacy accountant + private adaptive clipper
        self.privacy_accountant = RenyiPrivacyAccountant(
            delta=tnp_cfg.get("delta", 1e-5),
            orders=rdp_cfg.get("orders"),
        )
        self.epsilon_total = tnp_cfg.get("epsilon_total", 1.0)
        budget_cfg = privacy_cfg.get("budget_allocation", {})
        self.training_budget_fraction = budget_cfg.get("training_fraction", 1.0)
        # [C1] Split of the training budget between the two composed mechanisms:
        #   eps_TNP = f * eps_train  (per-step embedding noise, models.py)
        #   eps_fed = (1-f) * eps_train  (this server's update + clip-bit noise)
        # Both are folded into ONE ledger; get_privacy_state() reports the joint
        # spend against eps_train.
        self.tnp_fraction = float(budget_cfg.get("tnp_fraction_of_training", 0.5))
        eps_train = self.epsilon_total * self.training_budget_fraction
        self.eps_train_target = eps_train
        self.eps_tnp_target = eps_train * self.tnp_fraction
        self.eps_fed_target = eps_train * (1.0 - self.tnp_fraction)

        self.clipper = PrivateAdaptiveClipper(
            target_quantile=tnp_cfg.get("clipping_quantile", 0.95),
            init_bound=tnp_cfg.get("clipping_init", 1.0),
            lr_clip=tnp_cfg.get("clipping_lr", 0.2),
            min_bound=tnp_cfg.get("clipping_min", 0.1),
            max_bound=tnp_cfg.get("clipping_max", 10.0),
            strategy=tnp_cfg.get("clipping_strategy", "private_quantile"),
        )
        # [C3/C4] Sensitivity of the deployed estimator under replace-one-edge
        # adjacency (Appendix E):
        #   ||Delta TrimmedMean||_2 <= edge_adjacency_factor * C / (m - 2t),
        # where t is the per-side trim count. `trimmed_sensitivity_factor: null`
        # derives m/(m-2t) exactly each round; an explicit value is honoured
        # only if it is at least as conservative. Under DP the trimming fraction
        # is frozen (adaptive trimming would make t data-dependent).
        self.edge_adjacency_factor = float(agg_cfg.get("edge_adjacency_factor", 2.0))
        self.freeze_trimming_under_dp = bool(agg_cfg.get("freeze_trimming_under_dp", True))
        _tsf = agg_cfg.get("trimmed_sensitivity_factor", None)
        self.trimmed_sensitivity_factor: Optional[float] = (
            float(_tsf) if _tsf is not None else None
        )

        self._z_delta: Optional[float] = None   # calibrated lazily
        self._sigma_b: Optional[float] = None
        self._cal_q: float = 1.0
        self._rng = np.random.default_rng(config.get("training", {}).get("seed", 42))
        self._torch_gen = torch.Generator()
        self._torch_gen.manual_seed(int(config.get("training", {}).get("seed", 42)))

        self.comm_cfg = fed_cfg.get("communication", {})
        self._round_comm_costs: List[Dict] = []

    # ----- parameters / selection -------------------------------------------

    def get_global_params(self) -> Dict[str, Tensor]:
        return {n: p.data.cpu().clone() for n, p in self.global_model.named_parameters()}

    def select_clients(self, client_stats: Dict[int, Dict], round_num: int) -> List[int]:
        """Entropy- and reputation-weighted client selection (w_i ~ H(G_i) * r_i)."""
        client_ids = list(client_stats.keys())
        K = len(client_ids)
        num_select = min(K, max(self.min_selected, int(K * self.client_fraction)))

        if self.selection_method == "entropy_weighted":
            weights = []
            for cid in client_ids:
                if self.detector is not None and self.detector.is_excluded(cid):
                    weights.append(0.0)
                    continue
                entropy = client_stats.get(cid, {}).get("entropy", 1.0)
                rep = self.detector.get_reputations().get(cid, 1.0) if self.detector else 1.0
                weights.append(max(entropy * rep, 1e-6))
            weights = np.array(weights, dtype=np.float64)
            if weights.sum() > 0:
                weights = weights / weights.sum()
                logw = np.log(weights + 1e-30) / max(self.selection_temperature, 1e-6)
                logw -= logw.max()
                weights = np.exp(logw)
                weights = weights / weights.sum()
            else:
                weights = np.ones(K) / K
            idx = self._rng.choice(K, size=num_select, replace=False, p=weights)
        else:
            idx = self._rng.choice(K, size=num_select, replace=False)
        return [client_ids[i] for i in idx]

    # ----- privacy calibration ----------------------------------------------

    def calibrate_privacy(self, num_rounds: int, expected_sample_rate: Optional[float] = None) -> float:
        """
        Calibrate (z_delta, sigma_b) so that `num_rounds` rounds of the TWO
        per-round Gaussian queries — the noised trimmed mean and the noised
        below-threshold count — jointly satisfy the FEDERATED share of the
        training budget, eps_fed = (1 - tnp_fraction) * eps_train (Appendix D).
        The TNP share is calibrated in models.py and folded into this same
        ledger by the orchestrator. Call once before training.
        """
        if not self.dp_enabled:
            self._z_delta, self._sigma_b, self._cal_q = 0.0, 0.0, 1.0
            return 0.0
        q = expected_sample_rate
        if q is None:
            # Uniform WOR selection of a deterministic cohort size (see [C5]).
            sel = max(self.min_selected, int(self.num_clients * self.client_fraction))
            q = min(1.0, sel / max(self.num_clients, 1))
        m_expected = max(1, int(round(q * self.num_clients)))
        self._z_delta, self._sigma_b = self.privacy_accountant.calibrate_two_query(
            target_epsilon=self.eps_fed_target,
            sample_rate=q,
            num_steps=num_rounds,
            bit_sigma_floor=m_expected / 20.0,   # Andrew et al. large-cohort rule
        )
        self._cal_q = q
        logger.info(
            "Calibrated federated DP: z_delta=%.4f, sigma_b=%.4f for "
            "(eps_fed=%.4f of eps_train=%.4f, delta=%.1e, q=%.3f, T=%d).",
            self._z_delta, self._sigma_b, self.eps_fed_target,
            self.eps_train_target, self.privacy_accountant.delta, q, num_rounds,
        )
        return self._z_delta

    def _noise_parameters(self) -> Tuple[float, float, float]:
        """Return (z_delta, sigma_b, q), calibrating lazily if needed."""
        if self._z_delta is None:
            self.calibrate_privacy(self.config.get("federated", {}).get("num_rounds", 50))
        return self._z_delta or 0.0, self._sigma_b or 0.0, getattr(self, "_cal_q", 1.0)

    # ----- the round ----------------------------------------------------------

    def aggregate_round(
        self,
        client_updates: Dict[int, Dict[str, Tensor]],
        round_num: int,
        num_total_clients: int,
        client_bits: Optional[Dict[int, int]] = None,
        apply_dp: bool = True,
    ) -> Tuple[Dict[str, Tensor], Dict[str, Any]]:
        """Full PRFGA round: detect -> trimmed mean -> DP noise -> momentum -> apply."""
        round_info: Dict[str, Any] = {"round": round_num}
        do_dp = apply_dp and self.dp_enabled

        # Step 1: Byzantine detection.
        # [C4] Under DP, detection is MONITORING/reputation only: excluding a
        # client is a discontinuous, data-dependent operation whose sensitivity
        # is unbounded (one edge could flip an exclusion, swapping an entire
        # update in or out of the mean). Robustness under DP is provided by the
        # trimmed mean, whose replace-one sensitivity is provable (Appendix E).
        # In DP-off (robustness-only) runs, flagged clients are excluded as before.
        estimated_byz = 0.0
        clean = client_updates
        if self.byzantine_detection and self.detector is not None:
            byz_ids, estimated_byz = self.detector.detect(client_updates)
            round_info["byzantine_detected"] = len(byz_ids)
            round_info["byzantine_ids"] = byz_ids
            round_info["estimated_byzantine_fraction"] = estimated_byz
            if do_dp:
                round_info["detection_mode"] = "monitoring_only (DP)"
            else:
                clean = {cid: u for cid, u in client_updates.items() if cid not in byz_ids}
                if not clean:
                    logger.warning("Round %d: all clients flagged; using all as fallback.", round_num)
                    clean = client_updates
        else:
            round_info["byzantine_detected"] = 0

        # Step 2: trimmed mean (raw, no momentum/lr).
        # [C4] Under DP the trimming fraction is FROZEN at its configured base
        # value: adaptive trimming makes the trim count t data-dependent, which
        # would invalidate the sensitivity used for the noise below.
        est_for_trim = 0.0 if (do_dp and self.freeze_trimming_under_dp) else estimated_byz
        agg = self.aggregator.aggregate(list(clean.values()), estimated_byzantine_fraction=est_for_trim)
        agg_stats = self.aggregator.get_aggregation_stats()
        round_info["aggregation"] = agg_stats

        # Step 3: calibrated DP noise at the exact estimator sensitivity.
        if do_dp:
            m = max(len(clean), 1)
            z_delta, sigma_b, q_cal = self._noise_parameters()
            C = self.clipper.current_bound

            # Replace-one-edge sensitivity of the deployed estimator
            # (Appendix E): Delta_2 = edge_factor * C / (m - 2t).
            beta_used = float(agg_stats.get("trimming_fraction", 0.0))
            t = int(beta_used * m)
            denom = max(m - 2 * t, 1)
            eta_auto = m / denom
            eta = eta_auto
            if self.trimmed_sensitivity_factor is not None:
                if self.trimmed_sensitivity_factor + 1e-9 < eta_auto:
                    logger.warning(
                        "trimmed_sensitivity_factor=%.3f is below the derived "
                        "bound m/(m-2t)=%.3f; using the derived bound.",
                        self.trimmed_sensitivity_factor, eta_auto,
                    )
                else:
                    eta = self.trimmed_sensitivity_factor
            sensitivity = self.edge_adjacency_factor * eta * C / m
            noise_std = z_delta * sensitivity

            for name, val in agg.items():
                agg[name] = val + torch.randn(val.shape, generator=self._torch_gen) * noise_std

            # [C3] Account the round as TWO subsampled Gaussian queries,
            # rho(z_delta) + rho(sigma_b), at the CALIBRATED sample rate.
            m_selected = max(len(client_updates), 1)
            q_actual = min(1.0, m_selected / max(num_total_clients, 1))
            if abs(q_actual - q_cal) > 1e-6:
                logger.warning(
                    "Round %d: realized sample rate %.3f != calibrated %.3f; "
                    "accounting at the larger (conservative).", round_num, q_actual, q_cal
                )
            q = max(q_actual, q_cal)
            privacy_info = self.privacy_accountant.step(noise_multiplier=z_delta, sample_rate=q)
            if sigma_b > 0:
                privacy_info = self.privacy_accountant.step(noise_multiplier=sigma_b, sample_rate=q)

            # Privately update the clip bound from the noised below-threshold
            # count over ALL received updates (the estimator's cohort under DP).
            if client_bits:
                num_below = sum(int(client_bits.get(cid, 1)) for cid in client_updates)
            else:
                num_below = m_selected  # no bits reported -> conservative no-op
            clip_rec = self.clipper.private_update_bound(
                num_below, m_selected, sigma_b, self._torch_gen
            )

            round_info["privacy"] = privacy_info
            round_info["noise_multiplier_updates"] = z_delta
            round_info["bit_noise_std"] = sigma_b
            round_info["sensitivity"] = sensitivity
            round_info["trim_eta"] = eta
            round_info["noise_std"] = noise_std
            round_info["clip_bound"] = clip_rec["bound"]
        else:
            round_info["privacy"] = {"epsilon": 0.0, "delta": 0.0}

        # Step 4: server momentum + learning rate (post-processing of the noised aggregate).
        for name in list(agg.keys()):
            g = agg[name]
            if self.server_momentum > 0:
                buf = self._momentum_buffer.get(name)
                if buf is None:
                    buf = torch.zeros_like(g)
                buf = self.server_momentum * buf + g
                self._momentum_buffer[name] = buf
                g = g + self.server_momentum * buf if self.nesterov else buf
            agg[name] = g * self.server_lr

        # Step 5: apply to the global model.
        with torch.no_grad():
            for name, param in self.global_model.named_parameters():
                if name in agg:
                    param.data.add_(agg[name].to(param.device))

        # Communication accounting.
        if self.comm_cfg.get("measure_bytes", False):
            round_info["communication_bytes_down"] = sum(v.numel() * 4 for v in agg.values())
            round_info["communication_bytes_up"] = sum(
                sum(v.numel() * 4 for v in u.values()) for u in client_updates.values()
            )
            self._round_comm_costs.append(round_info.copy())

        return agg, round_info

    # ----- composition with the TNP (per-node) mechanism ----------------------

    def account_external_rdp(self, rdp_vector: np.ndarray) -> None:
        """
        Fold a second mechanism's RDP into the ledger (e.g. the per-node TNP
        embedding noise from models.py), so the reported (eps, delta) reflects
        the JOINT cost. `rdp_vector` must be evaluated at
        `self.privacy_accountant.orders`.
        """
        self.privacy_accountant.add_rdp(rdp_vector)

    def get_privacy_state(self) -> Dict[str, float]:
        """
        JOINT privacy state: the ledger already contains the federated
        update + clip-bit rounds AND (once the orchestrator folds it in each
        round) the TNP embedding mechanism, so `epsilon_spent` is the composed
        figure the paper reports — measured against the full training budget.
        """
        eps, delta, opt = self.privacy_accountant.get_privacy_spent()
        return {
            "epsilon_spent": eps,
            "epsilon_remaining": self.eps_train_target - eps,
            "epsilon_train_target": self.eps_train_target,
            "epsilon_fed_target": self.eps_fed_target,
            "epsilon_tnp_target": self.eps_tnp_target,
            "delta": delta,
            "optimal_order": opt,
            "budget_fraction_used": eps / max(self.eps_train_target, 1e-8),
        }

    def get_communication_costs(self) -> List[Dict]:
        return self._round_comm_costs

    def save_checkpoint(self, round_num: int, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        ckpt = {
            "round": round_num,
            "global_model": self.global_model.state_dict(),
            "privacy_state": self.get_privacy_state(),
            "privacy_history": self.privacy_accountant.get_history(),
            "aggregation_stats": self.aggregator.get_aggregation_stats(),
            "clip_history": self.clipper.get_history(),
        }
        if self.detector is not None:
            ckpt["reputations"] = self.detector.get_reputations()
            ckpt["detection_history"] = self.detector.get_detection_history()
        torch.save(ckpt, path)
        logger.info("Checkpoint saved: %s (round %d)", path, round_num)


# ============================================================================
# Federated Orchestrator
# ============================================================================

class FederatedOrchestrator:
    """
    End-to-end federated coordinator: data partitioning, client/server setup,
    the training loop, and the experiment variants (scalability, privacy,
    Byzantine resilience).

    Reproducibility: a seeded NumPy Generator drives data partitioning, and the
    server holds its own seeded generators for selection and DP noise, so a run
    is reproducible given `config["training"]["seed"]`.
    """

    def __init__(self, config: Dict, model_builder, dataset: Dict, device: Optional[torch.device] = None):
        self.config = config
        self.model_builder = model_builder
        self.dataset = dataset
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        fed_cfg = config.get("federated", {})
        self.num_clients = fed_cfg.get("num_clients", 10)
        self.num_rounds = fed_cfg.get("num_rounds", 50)
        self.seed = int(config.get("training", {}).get("seed", 42))
        self._rng = np.random.default_rng(self.seed)

    # ----- setup --------------------------------------------------------------

    def _setup_federation(
        self,
        num_clients: Optional[int] = None,
        epsilon: Optional[float] = None,
        disable_tnp: bool = False,
    ) -> Tuple['FederatedServer', List['FederatedClient']]:
        K = num_clients or self.num_clients
        config = copy.deepcopy(self.config)
        config["federated"]["num_clients"] = K
        if epsilon is not None:
            config["privacy"]["tnp"]["epsilon_total"] = epsilon
        if disable_tnp:
            # Robustness-only studies: neither the per-step TNP embedding noise
            # nor the server DP noise may confound the aggregator comparison.
            config.setdefault("privacy", {}).setdefault("tnp", {})["enabled"] = False

        global_model = self.model_builder(config)
        global_model.to(self.device)
        server = FederatedServer(global_model, config)
        clients = self._create_clients(K, config, global_model)
        return server, clients

    def _create_clients(self, num_clients: int, config: Dict, global_model: nn.Module) -> List[FederatedClient]:
        client_loaders = self._partition_data(num_clients, config)
        gpus = config.get("hardware", {}).get("gpus", [0])
        clients = []
        for i in range(num_clients):
            local_model = copy.deepcopy(global_model)
            gpu_id = gpus[i % len(gpus)]
            client_device = torch.device(
                f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
            )
            clients.append(FederatedClient(
                client_id=i, model=local_model,
                local_data=client_loaders[i], config=config, device=client_device,
            ))
        return clients

    def _partition_data(self, num_clients: int, config: Dict) -> List[Dict[str, DataLoader]]:
        """
        Partition the dataset into non-IID client splits via Dirichlet label
        allocation (the *standard label-skew simulation*: lower alpha => more
        heterogeneous label proportions).

        NOTE (Reviewer 1 / Reviewer 2): this is the conventional simulated
        non-IID partition and intentionally does NOT model organizational
        ownership boundaries or cut cross-organization edges. The realistic
        ownership-boundary partition (where edges spanning two organizations are
        hidden from both, stressing the cross-silo regime) is a SEPARATE
        evaluation built in data.py; this method is kept for the standard
        non-IID comparison and ablations.
        """
        part_cfg = config.get("federated", {}).get("partitioning", {})
        alpha = part_cfg.get("alpha", 0.5)
        min_samples = part_cfg.get("min_samples_per_client", 100)
        batch_size = config.get("training", {}).get("federated", {}).get("local_batch_size", 256)

        data = self.dataset.get("data")
        if data is None:
            return [{"train": None, "val": None} for _ in range(num_clients)]

        # Prefer the partition computed in data.build_federated_data (which honours
        # federated.partitioning.method, e.g. the realistic "ownership" partition that
        # hides cross-organization edges). Fall back to an internal Dirichlet label-skew
        # partition only when no precomputed assignment is provided.
        precomputed = self.dataset.get("client_indices")
        if precomputed is not None and len(precomputed) == num_clients:
            client_indices = [list(np.asarray(idx).tolist()) for idx in precomputed]
        else:
            labels = data.y.numpy()
            num_classes = int(labels.max()) + 1
            client_indices = [[] for _ in range(num_clients)]
            for c in range(num_classes):
                class_idx = np.where(labels == c)[0]
                self._rng.shuffle(class_idx)
                proportions = self._rng.dirichlet([alpha] * num_clients)
                counts = (proportions * len(class_idx)).astype(int)
                remainder = len(class_idx) - counts.sum()
                for i in range(abs(remainder)):
                    counts[i % num_clients] += 1 if remainder > 0 else -1
                start = 0
                for i in range(num_clients):
                    end = start + counts[i]
                    client_indices[i].extend(class_idx[start:end].tolist())
                    start = end

            # Guarantee a minimum partition size by borrowing from the largest.
            for i in range(num_clients):
                if len(client_indices[i]) < min_samples:
                    largest = max(range(num_clients), key=lambda j: len(client_indices[j]))
                    deficit = min_samples - len(client_indices[i])
                    if len(client_indices[largest]) > deficit:
                        client_indices[i].extend(client_indices[largest][-deficit:])
                        client_indices[largest] = client_indices[largest][:-deficit]

            # Temporal ordering within each client (no shuffling in the loaders).
            if hasattr(data, "timestamps"):
                ts = data.timestamps.numpy()
                for i in range(num_clients):
                    client_indices[i].sort(key=lambda idx: ts[idx])

        # Induced-subgraph collate so each batch is a graph object (.x/.edge_index/...)
        # restricted to the client's nodes; edges to nodes the client does not own are
        # dropped, which is what realizes cross-organization edge hiding.
        collate_fn = getattr(data, "collate_subgraph", None)

        from torch.utils.data import Subset
        loaders = []
        for i in range(num_clients):
            idx = client_indices[i]
            n_train = int(0.8 * len(idx))
            tr, va = idx[:n_train], idx[n_train:]
            # local_batch_size: null (config) => ONE batch per epoch containing
            # the client's full subgraph — cross-silo semantics, and exactly one
            # TNP application per local epoch (the composition count in [C7]).
            tr_bs = batch_size if batch_size is not None else max(len(tr), 1)
            va_bs = batch_size if batch_size is not None else max(len(va), 1)
            tr_loader = DataLoader(
                Subset(data, tr), batch_size=tr_bs, shuffle=False, collate_fn=collate_fn
            ) if tr else None
            va_loader = DataLoader(
                Subset(data, va), batch_size=va_bs, shuffle=False, collate_fn=collate_fn
            ) if va else None
            loaders.append({"train": tr_loader, "val": va_loader})
        return loaders

    # ----- main training loop -------------------------------------------------

    def run(
        self,
        num_rounds: Optional[int] = None,
        num_clients: Optional[int] = None,
        epsilon: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Execute the full federated training loop with calibrated central DP."""
        R = num_rounds or self.num_rounds
        server, clients = self._setup_federation(num_clients, epsilon)

        # Calibrate BOTH mechanisms once for the whole run:
        #   federated update + clip-bit -> eps_fed share (server ledger);
        #   per-step TNP embedding noise -> eps_tnp share, with the composition
        #   count taken from the ACTUAL loader lengths [C7], folded into the
        #   SAME ledger every round below [C1].
        server.calibrate_privacy(R)
        tnp_state = self._recalibrate_tnp(server, clients, R)

        history: Dict[str, Any] = {
            "rounds": [], "privacy_log": [], "communication_log": [],
            "best_f1": 0.0, "best_round": 0,
            "tnp": (
                {k: tnp_state[k] for k in ("nu", "steps_per_round", "total_steps")}
                if tnp_state else None
            ),
        }
        logger.info("Federated training: %d rounds, %d clients, eps=%.3f",
                    R, len(clients), server.epsilon_total)

        for round_num in range(1, R + 1):
            t0 = time.time()
            client_stats = {c.client_id: c.get_data_statistics() for c in clients}
            selected = server.select_clients(client_stats, round_num)
            global_params = server.get_global_params()
            clip_bound = server.clipper.current_bound if server.dp_enabled else None

            client_updates, client_metrics, client_bits = {}, {}, {}
            for cid in selected:
                update, metrics = clients[cid].local_train(global_params, round_num, clip_bound)
                if update:
                    client_updates[cid] = update
                    client_metrics[cid] = metrics
                    client_bits[cid] = metrics.get("below_bit", 1)

            if not client_updates:
                logger.warning("Round %d: no valid client updates.", round_num)
                continue

            _, round_info = server.aggregate_round(
                client_updates, round_num, len(clients),
                client_bits=client_bits, apply_dp=True,
            )
            # [C1] Fold this round's TNP applications into the SAME ledger, so
            # epsilon_spent below is the JOINT figure (Appendix D, Thm. D.1).
            # Folded unamplified (q=1): only the selected clients ran TNP steps
            # this round, so this is a conservative upper bound; a subsampled
            # TNP curve is a possible tightening, not a correctness need.
            if tnp_state is not None:
                server.account_external_rdp(
                    tnp_state["ref"].get_rdp(
                        orders=server.privacy_accountant.orders,
                        num_steps=tnp_state["steps_per_round"],
                    )
                )
            eval_metrics = self._evaluate_round(clients, server.get_global_params())

            rec = {
                "round": round_num,
                "time_seconds": time.time() - t0,
                "num_selected": len(selected),
                "client_metrics": {
                    "mean_loss": float(np.mean([m.get("loss", 0) for m in client_metrics.values()])),
                    "mean_accuracy": float(np.mean([m.get("accuracy", 0) for m in client_metrics.values()])),
                },
                "eval_metrics": eval_metrics,
                "aggregation": round_info.get("aggregation", {}),
                "privacy": round_info.get("privacy", {}),
                "clip_bound": round_info.get("clip_bound"),
                "byzantine_detected": round_info.get("byzantine_detected", 0),
            }
            history["rounds"].append(rec)
            history["privacy_log"].append(server.get_privacy_state())

            f1 = eval_metrics.get("global_f1", 0)
            if f1 > history["best_f1"]:
                history["best_f1"], history["best_round"] = f1, round_num

            pstate = server.get_privacy_state()
            logger.info(
                "Round %d/%d | F1=%.4f | Loss=%.4f | eps=%.4f | %.1fs",
                round_num, R, f1, rec["client_metrics"]["mean_loss"],
                pstate["epsilon_spent"], rec["time_seconds"],
            )
            if pstate.get("epsilon_remaining", float("inf")) <= 0:
                logger.info("Privacy budget exhausted at round %d. Stopping.", round_num)
                break

        history["final_model_state"] = server.get_global_params()
        history["final_privacy"] = server.get_privacy_state()
        history["communication_log"] = server.get_communication_costs()
        history["num_rounds_completed"] = len(history["rounds"])
        return history

    def _recalibrate_tnp(
        self,
        server: 'FederatedServer',
        clients: List['FederatedClient'],
        num_rounds: int,
    ) -> Optional[Dict[str, Any]]:
        """
        [C1 + C7] Calibrate the per-step TNP noise multiplier to TNP's SHARE of
        the training budget with the composition count taken from the ACTUAL
        number of noise applications:

            steps_per_round = local_epochs * max_c |train_loader_c|
            total_steps     = num_rounds * steps_per_round.

        Under edge-level adjacency an edge lives in exactly one client's induced
        subgraph, so the worst-case number of TNP applications that touch it is
        the MAX over clients, not the sum. The calibrated multiplier is written
        into every client model's TNP module (and the global template's, for
        reporting); models.py exposes `tnp.noise_multiplier`,
        `tnp.num_composition_steps` and `tnp.get_rdp` for exactly this.

        Returns a state dict for per-round ledger folding, or None when DP is
        off or no TNP module exists (in which case the TNP share is left
        unspent and a loud warning is emitted).
        """
        if not server.dp_enabled:
            return None
        modules = []
        for m in [server.global_model] + [c.model for c in clients]:
            tnp = getattr(m, "tnp", None)
            if tnp is not None and hasattr(tnp, "noise_multiplier"):
                modules.append(tnp)
        if not modules:
            logger.warning(
                "DP is enabled but no model exposes a TNP module: the TNP share "
                "of the budget (eps_tnp=%.4f) is UNSPENT and the ledger will "
                "contain only the federated mechanism. Report accordingly.",
                server.eps_tnp_target,
            )
            return None

        local_epochs = clients[0].local_epochs if clients else 1
        max_batches = 1
        for c in clients:
            tl = c.local_data.get("train")
            if tl is not None:
                try:
                    max_batches = max(max_batches, len(tl))
                except TypeError:
                    pass
        steps_per_round = max(1, int(local_epochs) * int(max_batches))
        total_steps = steps_per_round * int(num_rounds)

        ref = modules[0]
        nu = float(ref._calibrate_noise_multiplier(server.eps_tnp_target, total_steps))
        for tnp in modules:
            tnp.noise_multiplier = nu
            tnp.num_composition_steps = int(total_steps)
        logger.info(
            "Recalibrated TNP: nu=%.4f for (eps_tnp=%.4f of eps_train=%.4f, "
            "T=%d = %d rounds x %d steps/round [%d local epochs x %d batches]).",
            nu, server.eps_tnp_target, server.eps_train_target,
            total_steps, num_rounds, steps_per_round, local_epochs, max_batches,
        )
        return {
            "ref": ref, "nu": nu,
            "steps_per_round": steps_per_round, "total_steps": total_steps,
        }

    def _evaluate_round(self, clients: List[FederatedClient], global_params: Dict[str, Tensor]) -> Dict[str, float]:
        """
        Sample-WEIGHTED validation metrics over ALL clients. (The previous
        unweighted mean over the first five clients biased the round metrics
        toward whichever organizations happened to come first — visibly wrong
        under the ownership partition, where client sizes differ by design.)
        """
        metrics = [m for m in (c.evaluate(global_params) for c in clients) if m]
        if not metrics:
            return {}
        w = np.array([m.get("num_val_samples", 0) for m in metrics], dtype=np.float64)
        if w.sum() <= 0:
            w = np.ones(len(metrics))
        w = w / w.sum()

        def wavg(key: str) -> float:
            return float(sum(wi * m.get(key, 0) for wi, m in zip(w, metrics)))

        return {
            "global_f1": wavg("val_f1"),
            "global_loss": wavg("val_loss"),
            "global_precision": wavg("val_precision"),
            "global_recall": wavg("val_recall"),
        }

    # ----- experiment variants ------------------------------------------------

    def run_with_varying_K(self, client_counts: Optional[List[int]] = None) -> Dict[str, Any]:
        """Scalability study across client counts K."""
        results = {}
        for K in (client_counts or [5, 10, 20, 50, 100]):
            logger.info("=== Scalability: K=%d ===", K)
            t0 = time.time()
            history = self.run(num_clients=K)
            wall = time.time() - t0
            results[K] = {
                "history": history,
                "best_f1": history["best_f1"],
                "best_round": history["best_round"],
                "total_time_seconds": wall,
                "time_per_round": wall / max(history["num_rounds_completed"], 1),
                "communication_total_bytes": sum(
                    r.get("communication_bytes_up", 0) + r.get("communication_bytes_down", 0)
                    for r in history.get("communication_log", [])
                ),
                "convergence_round": self._find_convergence_round(history),
                "final_privacy": history.get("final_privacy", {}),
            }
            logger.info("K=%d: Best F1=%.4f, Time=%.1fs", K, results[K]["best_f1"], wall)
        return results

    def run_with_varying_epsilon(self, epsilon_values: Optional[List[float]] = None) -> Dict[str, Any]:
        """Privacy-accuracy tradeoff study across epsilon."""
        results = {}
        budget_cfg = self.config.get("privacy", {}).get("budget_allocation", {})
        training_frac = budget_cfg.get("training_fraction", 1.0)
        tnp_frac = budget_cfg.get("tnp_fraction_of_training", 0.5)
        for eps in (epsilon_values or [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]):
            logger.info("=== Privacy: eps=%.3f ===", eps)
            history = self.run(epsilon=eps)
            results[eps] = {
                "history": history,
                "best_f1": history["best_f1"],
                "best_round": history["best_round"],
                "final_privacy": history.get("final_privacy", {}),
                "tnp": history.get("tnp"),
                "epsilon_total": eps,
                # Allocation (matches config rationale): inference on the DP
                # federated model is post-processing, so all budget is training;
                # within training the split is tnp_fraction_of_training.
                "epsilon_training": eps * training_frac,
                "epsilon_tnp_target": eps * training_frac * tnp_frac,
                "epsilon_fed_target": eps * training_frac * (1 - tnp_frac),
                "allocation_training_pct": training_frac * 100,
            }
            logger.info("eps=%.3f: Best F1=%.4f", eps, results[eps]["best_f1"])
        return results

    def run_with_byzantine_attack(
        self,
        byzantine_fraction: float = 0.2,
        attack_type: str = "sign_flip",
        aggregation_method: str = "prfga",
    ) -> Dict[str, Any]:
        """
        Byzantine resilience test (robustness-only: BOTH DP mechanisms are
        disabled here — the server noise via apply_dp=False AND the per-step
        TNP embedding noise via disable_tnp — so the aggregator comparison is
        not confounded by privacy noise. Detection therefore excludes flagged
        clients and adaptive trimming is active, i.e. full PRFGA).

        attack_type: "sign_flip", "gaussian_noise", "label_flip",
            "scaled_negative_mean"/"inner_product_manipulation", "alie",
            "min_max", "min_sum".
        aggregation_method: "prfga", "fedavg", "krum", "multi_krum",
            "coordinate_median", "trimmed_mean_fixed".
        """
        server, clients = self._setup_federation(disable_tnp=True)
        K = len(clients)
        num_byzantine = int(K * byzantine_fraction)
        byzantine_ids = set(range(num_byzantine))
        attack_cfg = (
            self.config.get("experiments", {}).get("byzantine_analysis", {})
            .get("attack_types", {}).get(attack_type, {})
        )
        logger.info("=== Byzantine: %s, beta=%.2f, agg=%s, %d/%d Byzantine ===",
                    attack_type, byzantine_fraction, aggregation_method, num_byzantine, K)

        history: Dict[str, Any] = {
            "rounds": [], "attack_type": attack_type,
            "byzantine_fraction": byzantine_fraction,
            "aggregation_method": aggregation_method,
            "num_byzantine": num_byzantine, "detection_rates": [],
        }

        for round_num in range(1, self.num_rounds + 1):
            global_params = server.get_global_params()

            # Honest updates (no DP clip in the robustness-only study).
            honest_updates = {}
            for cid in range(K):
                if cid not in byzantine_ids:
                    update, _ = clients[cid].local_train(global_params, round_num, clip_bound=None)
                    if update:
                        honest_updates[cid] = update

            # Craft Byzantine updates.
            byzantine_updates = self._craft_byzantine(
                attack_type, honest_updates, num_byzantine, byzantine_ids, K, clients,
                global_params, round_num, attack_cfg,
            )
            all_updates = {**honest_updates, **byzantine_updates}

            # Aggregate (robustness only; apply_dp=False for PRFGA).
            round_info = self._aggregate_for_byzantine(
                server, aggregation_method, all_updates, round_num, K, num_byzantine
            )

            detected = set(round_info.get("byzantine_ids", []))
            tp = len(detected & byzantine_ids)
            fp = len(detected - byzantine_ids)
            detection_rate = tp / max(num_byzantine, 1)

            eval_metrics = self._evaluate_round(clients, server.get_global_params())
            history["rounds"].append({
                "round": round_num, "eval_metrics": eval_metrics,
                "detection_rate": detection_rate, "true_positives": tp, "false_positives": fp,
            })
            history["detection_rates"].append(detection_rate)

        history["final_f1"] = (
            history["rounds"][-1]["eval_metrics"].get("global_f1", 0) if history["rounds"] else 0
        )
        history["mean_detection_rate"] = (
            float(np.mean(history["detection_rates"])) if history["detection_rates"] else 0
        )
        return history

    def _craft_byzantine(
        self, attack_type, honest_updates, num_byzantine, byzantine_ids, K,
        clients, global_params, round_num, attack_cfg,
    ) -> Dict[int, Dict[str, Tensor]]:
        """Construct the malicious updates for the requested attack type."""
        out: Dict[int, Dict[str, Tensor]] = {}
        if not honest_updates or num_byzantine <= 0:
            return out
        honest_list = list(honest_updates.values())
        sample = honest_list[0]

        if attack_type == "sign_flip":
            scale = attack_cfg.get("scale", 1.0)
            for cid in byzantine_ids:
                out[cid] = ByzantineAttack.sign_flip(sample, scale)
        elif attack_type == "gaussian_noise":
            std = attack_cfg.get("noise_std", 10.0)
            for cid in byzantine_ids:
                out[cid] = ByzantineAttack.gaussian_noise(sample, std)
        elif attack_type == "label_flip":
            for cid in byzantine_ids:
                out[cid] = ByzantineAttack.label_flip(
                    clients[cid].model, clients[cid].local_data.get("train"),
                    global_params, clients[cid].local_epochs, clients[cid].local_lr, clients[cid].device,
                )
        elif attack_type in ("scaled_negative_mean", "inner_product_manipulation"):
            byz_list = ByzantineAttack.scaled_negative_mean(honest_list, num_byzantine)
            for i, cid in enumerate(byzantine_ids):
                if i < len(byz_list):
                    out[cid] = byz_list[i]
        elif attack_type == "alie":
            byz_list = ByzantineAttack.alie(honest_list, num_byzantine, K)
            for i, cid in enumerate(byzantine_ids):
                if i < len(byz_list):
                    out[cid] = byz_list[i]
        elif attack_type == "min_max":
            dev = attack_cfg.get("dev_type", "std")
            byz_list = ByzantineAttack.min_max(honest_list, num_byzantine, dev_type=dev)
            for i, cid in enumerate(byzantine_ids):
                if i < len(byz_list):
                    out[cid] = byz_list[i]
        elif attack_type == "min_sum":
            dev = attack_cfg.get("dev_type", "std")
            byz_list = ByzantineAttack.min_sum(honest_list, num_byzantine, dev_type=dev)
            for i, cid in enumerate(byzantine_ids):
                if i < len(byz_list):
                    out[cid] = byz_list[i]
        else:
            for cid in byzantine_ids:
                out[cid] = ByzantineAttack.sign_flip(sample)
        return out

    def _aggregate_for_byzantine(
        self, server, method, all_updates, round_num, K, num_byzantine,
    ) -> Dict[str, Any]:
        """Aggregate under the chosen method for the robustness study (no DP noise)."""
        if method == "prfga":
            _, round_info = server.aggregate_round(all_updates, round_num, K, apply_dp=False)
            return round_info

        if method == "fedavg":
            update = self._simple_average(list(all_updates.values()))
        elif method == "krum":
            update = self._krum_aggregation(all_updates, num_byzantine, multi=False)
        elif method == "multi_krum":
            update = self._krum_aggregation(all_updates, num_byzantine, multi=True)
        elif method == "coordinate_median":
            update = self._coordinate_median(list(all_updates.values()))
        elif method == "trimmed_mean_fixed":
            agg = CoordinateTrimmedMeanAggregator(trimming_fraction=0.1, adaptive=False)
            update = agg.aggregate(list(all_updates.values()))
        else:
            raise ValueError(f"Unknown aggregation method: {method}")

        with torch.no_grad():
            for name, param in server.global_model.named_parameters():
                if name in update:
                    param.data.add_(update[name].to(param.device))
        return {"aggregation_method": method}

    # ----- baseline aggregators ----------------------------------------------

    @staticmethod
    def _simple_average(updates: List[Dict[str, Tensor]]) -> Dict[str, Tensor]:
        """FedAvg: plain mean of client updates (no Byzantine defense)."""
        if not updates:
            return {}
        return {name: torch.stack([u[name] for u in updates]).mean(dim=0) for name in updates[0]}

    @staticmethod
    def _krum_aggregation(
        client_updates: Dict[int, Dict[str, Tensor]],
        num_byzantine: int,
        multi: bool = False,
    ) -> Dict[str, Tensor]:
        """Krum / Multi-Krum (Blanchard et al. 2017)."""
        client_ids = list(client_updates.keys())
        K = len(client_ids)
        if K == 0:
            return {}
        flats = torch.stack([
            torch.cat([v.flatten() for v in client_updates[cid].values()]) for cid in client_ids
        ])
        dists = torch.cdist(flats, flats, p=2) ** 2
        n_neighbors = max(1, K - num_byzantine - 2)
        scores = []
        for i in range(K):
            sorted_d, _ = torch.sort(dists[i])
            scores.append(sorted_d[1:1 + n_neighbors].sum().item())  # exclude self
        if multi:
            n_select = max(1, K - num_byzantine)
            selected = list(np.argsort(scores)[:n_select])
        else:
            selected = [int(np.argmin(scores))]
        first = client_ids[selected[0]]
        return {
            name: torch.stack([client_updates[client_ids[i]][name] for i in selected]).mean(dim=0)
            for name in client_updates[first]
        }

    @staticmethod
    def _coordinate_median(updates: List[Dict[str, Tensor]]) -> Dict[str, Tensor]:
        """Coordinate-wise median (Yin et al. 2018)."""
        if not updates:
            return {}
        return {name: torch.stack([u[name] for u in updates]).median(dim=0)[0] for name in updates[0]}

    @staticmethod
    def _find_convergence_round(history: Dict, patience: int = 10, min_delta: float = 1e-3) -> int:
        """Round at which F1 first plateaus (for scalability reporting)."""
        rounds = history.get("rounds", [])
        if not rounds:
            return 0
        f1s = [r.get("eval_metrics", {}).get("global_f1", 0) for r in rounds]
        best, wait = 0.0, 0
        for i, f1 in enumerate(f1s):
            if f1 > best + min_delta:
                best, wait = f1, 0
            else:
                wait += 1
            if wait >= patience:
                return i - patience + 1
        return len(f1s)
