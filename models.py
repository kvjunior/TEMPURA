"""
TEMPURA: Temporal Privacy-Aware Graph Learning with Provable Federated Aggregation
==================================================================================
models.py — Core Model Architecture

Contains:
  - Contribution 1: Temporal Neighborhood Privacy (TNP)
      Novel DP mechanism exploiting temporal decay of influence in transaction graphs
      to reduce noise injection while maintaining formal (ε,δ)-DP guarantees.
      Noise is calibrated to a beta-SMOOTH upper bound on the per-node local
      sensitivity (Nissim et al., STOC 2007) rather than the raw local sensitivity
      (which would leak), with a degree cap for the multi-layer sensitivity bound
      and per-step noise calibrated to the budget COMPOSED over all training steps
      (its RDP is exposed for joint accounting with the federated mechanism).

  - Contribution 3: Adaptive Temporal Discrepancy Learning (ATDL)
      Novel GNN architecture with multi-scale temporal attention and discrepancy-aware
      message passing for fraud detection on dynamic transaction networks.

  - Baseline models: TGN, TGAT, Standard GNN wrappers for fair comparison.

Target: IEEE Transactions on Knowledge and Data Engineering (TKDE)
Hardware: 4× RTX 3090 (24GB each) | CentOS 7 | GCC 4.8.5
"""

import math
import logging
from typing import Dict, List, Optional, Tuple, Union
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax as pyg_softmax
from torch_scatter import scatter

logger = logging.getLogger(__name__)


# ============================================================================
# Utility Functions
# ============================================================================

def get_activation(name: str) -> nn.Module:
    """Return activation module by name."""
    activations = {
        "relu": nn.ReLU(inplace=True),
        "gelu": nn.GELU(),
        "elu": nn.ELU(inplace=True),
        "leaky_relu": nn.LeakyReLU(0.2, inplace=True),
        "silu": nn.SiLU(inplace=True),
        "tanh": nn.Tanh(),
    }
    if name not in activations:
        raise ValueError(f"Unknown activation: {name}. Choose from {list(activations)}")
    return activations[name]


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================================
# Temporal Positional Encoding
# ============================================================================

class TemporalPositionalEncoding(nn.Module):
    """
    Learnable sinusoidal encoding for continuous timestamps.

    Extends the discrete positional encoding of Vaswani et al. (2017) to
    continuous time values using learnable frequency bands. Each frequency
    band captures periodic patterns at a different temporal resolution.

    Given timestamp t, the encoding is:
        PE(t) = [sin(ω_1 t), cos(ω_1 t), ..., sin(ω_B t), cos(ω_B t)]
    where ω_i are learnable frequency parameters initialized log-uniformly
    between 2π/max_period and 2π/min_period.

    Args:
        dim: Output encoding dimension (must be even).
        num_frequency_bands: Number of learnable frequency bands (dim = 2 * bands + linear_dim).
        learnable: If True, frequencies are trainable parameters.
        max_period: Maximum temporal period in seconds (lowest frequency).
        min_period: Minimum temporal period in seconds (highest frequency).
    """

    def __init__(
        self,
        dim: int = 64,
        num_frequency_bands: int = 16,
        learnable: bool = True,
        max_period: float = 86400.0,
        min_period: float = 1.0,
    ):
        super().__init__()
        if dim < 2 * num_frequency_bands:
            raise ValueError(
                f"TemporalPositionalEncoding: dim ({dim}) must be >= "
                f"2 * num_frequency_bands ({2 * num_frequency_bands}); each band "
                f"contributes a (sin, cos) pair. Increase dim or reduce "
                f"num_frequency_bands."
            )
        self.dim = dim
        self.num_frequency_bands = num_frequency_bands
        self.sinusoidal_dim = 2 * num_frequency_bands
        self.linear_dim = dim - self.sinusoidal_dim

        # Initialize frequencies log-uniformly between min and max
        freq_min = 2 * math.pi / max_period
        freq_max = 2 * math.pi / min_period
        log_freqs = torch.linspace(
            math.log(freq_min), math.log(freq_max), num_frequency_bands
        )
        freqs = torch.exp(log_freqs)

        if learnable:
            self.frequencies = nn.Parameter(freqs)
        else:
            self.register_buffer("frequencies", freqs)

        # Linear projection for remaining dimensions
        if self.linear_dim > 0:
            self.linear_proj = nn.Linear(self.sinusoidal_dim, self.linear_dim)
        else:
            self.linear_proj = None

        self.output_norm = nn.LayerNorm(dim)

    def forward(self, timestamps: Tensor) -> Tensor:
        """
        Encode continuous timestamps.

        Args:
            timestamps: [B] or [B, 1] tensor of timestamps (seconds).

        Returns:
            encodings: [B, dim] temporal positional encodings.
        """
        if timestamps.dim() == 1:
            timestamps = timestamps.unsqueeze(-1)  # [B, 1]

        # PRECISION: raw epoch-second timestamps (~1.6e9) have a float32
        # resolution of ~128 s, so casting t to float32 BEFORE the phase product
        # destroys every band with period below a few minutes (phases mod 2*pi
        # become effectively random). Compute t * omega in float64, reduce
        # modulo 2*pi (float64 keeps ~1e-6 absolute precision at phase ~1e10),
        # and only then cast to the module dtype for sin/cos, whose outputs live
        # safely in [-1, 1]. Gradients to learnable frequencies flow through the
        # dtype casts and the remainder unchanged (slope 1 a.e.).
        phases64 = timestamps.to(torch.float64) * self.frequencies.to(torch.float64).unsqueeze(0)
        phases = torch.remainder(phases64, 2.0 * math.pi).to(self.frequencies.dtype)

        sin_enc = torch.sin(phases)  # [B, num_bands]
        cos_enc = torch.cos(phases)  # [B, num_bands]
        sinusoidal = torch.cat([sin_enc, cos_enc], dim=-1)  # [B, 2*num_bands]

        if self.linear_proj is not None:
            linear_part = self.linear_proj(sinusoidal)  # [B, linear_dim]
            encoding = torch.cat([sinusoidal, linear_part], dim=-1)  # [B, dim]
        else:
            encoding = sinusoidal

        return self.output_norm(encoding)


# ============================================================================
# Sequence Encoder (GRU for edge attribute sequences)
# ============================================================================

class SequenceEncoder(nn.Module):
    """
    GRU-based encoder for variable-length edge attribute sequences.

    For each node v, encodes its recent transaction history (sequence of edge
    attributes sorted by timestamp) into a fixed-dimensional embedding.

    Uses pack_padded_sequence for efficient handling of variable-length sequences
    and an LRU cache for hidden states in streaming scenarios.

    Args:
        input_dim: Dimension of per-edge features.
        hidden_dim: GRU hidden state dimension.
        num_layers: Number of stacked GRU layers.
        dropout: Dropout between GRU layers (applied if num_layers > 1).
        bidirectional: If True, use bidirectional GRU.
        max_seq_length: Maximum sequence length (longer sequences truncated).
        cache_size: LRU cache capacity for hidden states (0 = disabled).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
        max_seq_length: int = 50,
        cache_size: int = 0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.max_seq_length = max_seq_length
        self.num_directions = 2 if bidirectional else 1
        self.output_dim = hidden_dim * self.num_directions

        # Input projection to standardize dimension
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            get_activation("gelu"),
        )

        # GRU encoder
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(self.output_dim, self.output_dim),
            nn.LayerNorm(self.output_dim),
        )

        # LRU cache for streaming hidden states
        self.cache_size = cache_size
        if cache_size > 0:
            self._cache = OrderedDict()  # node_id -> hidden_state
        else:
            self._cache = None

    def forward(
        self,
        sequences: Tensor,
        sequence_lengths: Tensor,
        node_ids: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Encode edge attribute sequences.

        Args:
            sequences: [B, max_len, input_dim] padded sequences.
            sequence_lengths: [B] actual lengths per sequence.
            node_ids: [B] optional node identifiers for cache lookup.

        Returns:
            embeddings: [B, output_dim] sequence embeddings.
        """
        B = sequences.size(0)

        # Clamp lengths and handle empty sequences
        sequence_lengths = sequence_lengths.clamp(min=1, max=self.max_seq_length)
        sequences = sequences[:, : self.max_seq_length, :]

        # Project input features
        projected = self.input_proj(sequences)  # [B, max_len, hidden_dim]

        # Pack for efficient GRU processing
        packed = nn.utils.rnn.pack_padded_sequence(
            projected,
            sequence_lengths.cpu().clamp(max=projected.size(1)),
            batch_first=True,
            enforce_sorted=False,
        )

        # Retrieve cached hidden states if available.
        # INFERENCE ONLY: carrying hidden state across training steps would (a)
        # make an edge influence later steps through a channel the TNP temporal
        # sensitivity does not count, and (b) entangle epochs. The cache is a
        # streaming-inference feature; TNP is an identity at eval, so this is
        # purely a serving optimization with no privacy accounting impact.
        h_0 = None
        if self._cache is not None and node_ids is not None and not self.training:
            h_0 = self._get_cached_states(node_ids)

        # Run GRU
        _, h_n = self.gru(packed, h_0)  # h_n: [num_layers*dirs, B, hidden_dim]

        # Take final layer hidden state
        if self.num_directions == 2:
            # Concatenate forward and backward final states
            h_final = torch.cat(
                [h_n[-2, :, :], h_n[-1, :, :]], dim=-1
            )  # [B, 2*hidden_dim]
        else:
            h_final = h_n[-1, :, :]  # [B, hidden_dim]

        # Update cache (inference only; see above)
        if self._cache is not None and node_ids is not None and not self.training:
            self._update_cache(node_ids, h_n.detach())

        return self.output_proj(h_final)  # [B, output_dim]

    def _get_cached_states(self, node_ids: Tensor) -> Optional[Tensor]:
        """Retrieve cached hidden states for given node IDs."""
        B = node_ids.size(0)
        h_shape = (self.num_layers * self.num_directions, B, self.hidden_dim)
        h_0 = torch.zeros(h_shape, device=node_ids.device)
        found = False
        for i, nid in enumerate(node_ids.tolist()):
            if nid in self._cache:
                h_0[:, i, :] = self._cache[nid].to(node_ids.device)
                self._cache.move_to_end(nid)  # LRU update
                found = True
        return h_0 if found else None

    def _update_cache(self, node_ids: Tensor, h_n: Tensor) -> None:
        """Update LRU cache with new hidden states."""
        for i, nid in enumerate(node_ids.tolist()):
            self._cache[nid] = h_n[:, i, :].cpu()
            self._cache.move_to_end(nid)
        # Evict oldest entries if cache is full
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def clear_cache(self) -> None:
        """Clear the hidden state cache."""
        if self._cache is not None:
            self._cache.clear()


# ============================================================================
# CONTRIBUTION 1: Temporal Neighborhood Privacy (TNP)
# ============================================================================

class TemporalNeighborhoodPrivacy(nn.Module):
    """
    Temporal Neighborhood Privacy (TNP) — Contribution 1.

    A node-level differential privacy mechanism for temporal graphs. One edge
    (transaction) influences a node's representation by an amount that decays with
    temporal distance, so the *local* sensitivity of a node's embedding is usually
    far below the worst case |N(v)|. TNP exploits this to inject less noise than a
    Gaussian mechanism calibrated to global sensitivity, while preserving a formal
    (eps, delta)-DP guarantee.

    Two corrections versus a naive temporal-sensitivity mechanism are essential and
    implemented here.

    1. SMOOTH SENSITIVITY  (Nissim, Raskhodnikova & Smith, STOC 2007).
       Calibrating noise directly to the LOCAL sensitivity
           s_hat(v,t) = sum_{u in N(v)} exp(-alpha |t - t_uv|)
       is NOT differentially private: the noise scale itself reveals the
       neighborhood (an isolated node gets ~0 noise, a hub gets large noise),
       leaking edges. We instead calibrate to a beta-SMOOTH upper bound
           S*_beta(v,t) = max_{k>=0} e^{-beta k} (s_hat(v,t) + k).
       Since adding one edge increases s_hat by at most 1, this has the closed form
           k* = 1/beta - s_hat
           S*_beta = s_hat                       if s_hat >= 1/beta   (well-connected)
           S*_beta = exp(beta*s_hat - 1) / beta  otherwise (~1/(e*beta) floor; sparse)
       So well-connected nodes keep the temporal sensitivity (noise savings are
       preserved) and only near-isolated nodes pay a floor -- the principled price
       of closing the leak. Noise follows the smooth-sensitivity paradigm of NRS:
       A(x) = f(x) + S*_beta(x) * (noise). The deployed per-step scale is
       B * S*_beta(v,t) * nu with nu calibrated by RDP composition (part 2 below);
       the admissibility constants pairing beta with the GAUSSIAN variant are
       stated in the appendix (Lemma `smoothgauss`, after Bun & Steinke 2019) --
       the classical NRS (alpha, beta) pair applies to the Laplace/Cauchy family
       and is NOT used here.

    2. COMPOSITION OVER TRAINING STEPS.  TNP perturbs embeddings on EVERY forward
       pass during training, so a single-release sigma (the analytic Gaussian
       sqrt(2 ln(1.25/delta))/eps) does NOT bound the end-to-end budget. We calibrate
       the per-step noise multiplier nu so that `num_composition_steps` applications
       compose to the target (eps, delta) via RDP, and expose
       `get_rdp(orders, num_steps)` so this mechanism composes with the federated
       update mechanism in one ledger (FederatedServer.account_external_rdp).

       Accounting surrogate: composition uses the Gaussian-mechanism RDP of the
       per-step noise multiplier (lambda / (2 nu^2)). The exact Renyi-DP bound for a
       smooth-sensitivity Gaussian is tighter/looser by a constant and is derived in
       the appendix; the surrogate is the standard, conservative engineering choice.

    Sensitivity model. The per-edge L2 sensitivity of a node embedding is bounded by
    `embedding_sensitivity` (B), a Lipschitz constant of the L-layer encoder w.r.t.
    one incident edge. For this to hold through several message-passing layers the
    node degree must be capped (`max_degree`, D_max): standard graph convolutions
    have privacy cost that grows with the maximum degree (Chien et al., NeurIPS 2023;
    DPAR / Zhang et al., WWW 2024), so D_max is required, not optional, for the formal
    guarantee. The product of per-layer attention Lipschitz constants and the clamped
    feature norm that bounds B is derived in the appendix.

    Args:
        epsilon, delta: target (eps, delta)-DP budget for TNP across ALL
            `num_composition_steps` applications.
        decay_alpha: temporal decay rate alpha > 0.
        max_degree: D_max, cap on contributing neighbors per node (keeps the D_max
            most-recent). None disables the cap (not recommended for the guarantee,
            and invalid for mechanism="standard_gaussian", which needs the finite
            global bound).
        embedding_sensitivity: B, per-edge L2 sensitivity of a node embedding.
        smooth_beta: beta for smooth sensitivity. Default eps / (2 ln(1/delta)).
        num_composition_steps: number of training-step applications to compose.
        steps_provisional: set True when `num_composition_steps` is a placeholder
            (config `composition_steps: null`). The module then REFUSES to add
            training noise until either `recalibrate(...)` is called with the
            actual step count, or `noise_multiplier` is assigned directly (the
            federated orchestrator's path) — silently training on a wrong
            composition count is exactly the accounting bug this guards against.
        noise_multiplier: if given, use this calibrated nu directly; otherwise
            calibrate from (epsilon, delta, num_composition_steps).
        rdp_orders: RDP orders used for calibration and composition.
        mechanism: "tnp" (per-node smooth temporal sensitivity — the
            contribution) or "standard_gaussian" (the comparison arm: CONSTANT
            per-node scale B * D_max * nu, the true global-sensitivity Gaussian
            baseline). The previous decay_alpha=0 emulation still produced
            degree-dependent noise and understated the baseline's cost.
    """

    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        decay_alpha: float = 0.1,
        max_degree: Optional[int] = 64,
        embedding_sensitivity: float = 1.0,
        smooth_beta: Optional[float] = None,
        num_composition_steps: int = 1,
        steps_provisional: bool = False,
        noise_multiplier: Optional[float] = None,
        rdp_orders: Optional[List[float]] = None,
        mechanism: str = "tnp",
    ):
        super().__init__()
        if mechanism not in ("tnp", "standard_gaussian"):
            raise ValueError(
                f"Unknown TNP mechanism: {mechanism!r}. "
                "Choose 'tnp' or 'standard_gaussian'."
            )
        if mechanism == "standard_gaussian" and max_degree is None:
            raise ValueError(
                "mechanism='standard_gaussian' calibrates to the GLOBAL "
                "sensitivity B * D_max and therefore requires a finite "
                "max_degree."
            )
        self.epsilon = epsilon
        self.delta = delta
        self.decay_alpha = decay_alpha
        self.max_degree = max_degree
        self.embedding_sensitivity = embedding_sensitivity
        self.mechanism = mechanism
        self.num_composition_steps = max(1, int(num_composition_steps))

        # Smooth-sensitivity smoothing parameter. beta = eps / (2 ln(1/delta))
        # follows the NRS admissibility regime; the precise constant pairing
        # beta with the GAUSSIAN smooth-sensitivity mechanism is stated in the
        # appendix (Lemma `smoothgauss`, after Bun & Steinke 2019). Note the
        # per-step noise scale itself is NOT set by these constants but by the
        # RDP-calibrated multiplier nu below (see the "Accounting surrogate"
        # paragraph in the class docstring).
        self.smooth_beta = (
            smooth_beta if smooth_beta is not None
            else epsilon / (2.0 * math.log(1.0 / delta))
        )

        self._rdp_orders = np.array(
            rdp_orders if rdp_orders else
            [1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0,
             20.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 256.0, 512.0, 1024.0],
            dtype=np.float64,
        )

        # Per-step noise multiplier nu (std relative to the per-node sensitivity
        # scale), calibrated so num_composition_steps applications compose to
        # (epsilon, delta). [C7] When the step count is provisional (config
        # composition_steps: null), the module refuses to add training noise
        # until recalibrated with the real count — see `steps_provisional` in
        # the Args docstring. Assigning `noise_multiplier` (the federated
        # orchestrator's path) or calling `recalibrate` clears the flag.
        self._requires_step_calibration = bool(steps_provisional) and noise_multiplier is None
        if noise_multiplier is not None:
            self._noise_multiplier = float(noise_multiplier)
        else:
            self._noise_multiplier = self._calibrate_noise_multiplier(
                epsilon, self.num_composition_steps
            )

    # ----- calibration state ---------------------------------------------------

    @property
    def noise_multiplier(self) -> float:
        return self._noise_multiplier

    @noise_multiplier.setter
    def noise_multiplier(self, value: float) -> None:
        # Direct assignment means an external calibrator (the federated
        # orchestrator) has taken ownership of the composition accounting.
        self._noise_multiplier = float(value)
        self._requires_step_calibration = False

    @property
    def requires_step_calibration(self) -> bool:
        """True while the composition step count is a provisional placeholder."""
        return self._requires_step_calibration

    def recalibrate(
        self,
        target_epsilon: Optional[float] = None,
        num_steps: Optional[int] = None,
    ) -> float:
        """
        [C7] Recalibrate nu once the ACTUAL budget share and/or composition step
        count are known (centralized: epochs x len(train_loader), computed by
        the Trainer; federated: rounds x local_epochs x max batches, computed by
        the orchestrator). Updates `epsilon` / `num_composition_steps`, clears
        the provisional flag, and returns the new nu.
        """
        if target_epsilon is not None:
            self.epsilon = float(target_epsilon)
        if num_steps is not None:
            self.num_composition_steps = max(1, int(num_steps))
        self._noise_multiplier = self._calibrate_noise_multiplier(
            self.epsilon, self.num_composition_steps
        )
        self._requires_step_calibration = False
        logger.info(
            "TNP recalibrated: nu=%.4f for (eps=%.4f, delta=%.1e, steps=%d, "
            "mechanism=%s).",
            self._noise_multiplier, self.epsilon, self.delta,
            self.num_composition_steps, self.mechanism,
        )
        return self._noise_multiplier

    # ----- RDP composition / calibration -------------------------------------

    def _rdp_per_step(self, noise_multiplier: float) -> np.ndarray:
        """RDP of one TNP application (Gaussian mechanism, no subsampling)."""
        if noise_multiplier <= 0:
            return np.full_like(self._rdp_orders, np.inf)
        return self._rdp_orders / (2.0 * noise_multiplier ** 2)

    def _epsilon_for(self, noise_multiplier: float, num_steps: int) -> float:
        """(eps at self.delta) for num_steps composed TNP applications."""
        rdp = self._rdp_per_step(noise_multiplier) * num_steps
        eps = rdp + math.log(1.0 / self.delta) / (self._rdp_orders - 1.0)
        return float(np.min(eps))

    def _calibrate_noise_multiplier(
        self, target_epsilon: float, num_steps: int,
        lo: float = 0.2, hi: float = 500.0, tol: float = 1e-3, max_iter: int = 100,
    ) -> float:
        """Smallest nu such that num_steps composed applications are (eps, delta)-DP."""
        if target_epsilon <= 0:
            return hi
        for _ in range(20):
            if self._epsilon_for(hi, num_steps) <= target_epsilon:
                break
            hi *= 2.0
        if self._epsilon_for(lo, num_steps) <= target_epsilon:
            return lo
        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            if self._epsilon_for(mid, num_steps) > target_epsilon:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol:
                break
        return hi

    def get_rdp(
        self,
        orders: Optional[np.ndarray] = None,
        num_steps: Optional[int] = None,
    ) -> np.ndarray:
        """
        RDP curve of the TNP mechanism over `num_steps` applications, for composition
        with the federated update mechanism. If `orders` is given it must be the
        accountant's orders; otherwise the curve is returned at TNP's own orders.
        """
        steps = self.num_composition_steps if num_steps is None else num_steps
        ords = self._rdp_orders if orders is None else np.asarray(orders, dtype=np.float64)
        if self.noise_multiplier <= 0:
            return np.full_like(ords, np.inf)
        return (ords / (2.0 * self.noise_multiplier ** 2)) * steps

    def get_epsilon(self, num_steps: Optional[int] = None) -> float:
        """Composed (eps at delta) of the TNP mechanism over num_steps applications."""
        steps = self.num_composition_steps if num_steps is None else num_steps
        return self._epsilon_for(self.noise_multiplier, steps)

    # ----- sensitivity --------------------------------------------------------

    @staticmethod
    def _cap_degree(weights: Tensor, dst: Tensor, num_nodes: int, max_degree: int) -> Tensor:
        """Zero out all but the `max_degree` largest weights per destination node."""
        E = weights.numel()
        if E == 0:
            return weights
        # Order edges by (dst asc, weight desc): stable sort of dst over a
        # weight-descending permutation keeps the strongest edges first per node.
        w_order = torch.argsort(weights, descending=True)
        final_order = torch.argsort(dst[w_order], stable=True)
        perm = w_order[final_order]
        dst_sorted = dst[perm]
        _, counts = torch.unique_consecutive(dst_sorted, return_counts=True)
        offsets = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
        rank = torch.arange(E, device=weights.device) - offsets  # within-group rank
        keep_sorted = rank < max_degree
        keep = torch.zeros(E, dtype=torch.bool, device=weights.device)
        keep[perm] = keep_sorted
        return weights * keep.to(weights.dtype)

    def compute_temporal_sensitivity(
        self,
        edge_index: Tensor,
        timestamps: Tensor,
        target_time: Tensor,
        num_nodes: int,
    ) -> Tensor:
        """
        Per-node temporal LOCAL sensitivity
            s_hat(v,t) = sum_{u in N(v)} exp(-alpha |t - t_uv|),
        capped at the D_max most-recent incident edges per node (so one edge
        contributes at most 1 and the degree is bounded for the multi-layer
        sensitivity argument). This is the RAW local sensitivity; it is turned into
        a smooth upper bound by `smooth_sensitivity` before any noise is calibrated.
        No clamp-to-epsilon is applied -- the smooth bound provides the floor.
        """
        dst = edge_index[1]
        if target_time.dim() == 0:
            temporal_dist = (target_time - timestamps).abs()
        else:
            temporal_dist = (target_time[dst] - timestamps).abs()
        weights = torch.exp(-self.decay_alpha * temporal_dist)  # [E], each in (0, 1]

        if self.max_degree is not None:
            weights = self._cap_degree(weights, dst, num_nodes, self.max_degree)

        return scatter(weights, dst, dim=0, dim_size=num_nodes, reduce="sum")  # [N]

    def smooth_sensitivity(self, s_hat: Tensor) -> Tensor:
        """
        beta-smooth upper bound on the local sensitivity (closed form; see class
        docstring). Returns s_hat for well-connected nodes (s_hat >= 1/beta) and
        exp(beta*s_hat - 1)/beta (-> 1/(e*beta) as s_hat -> 0) for sparse nodes.
        Always >= s_hat, and changes by at most a factor e^beta between neighbors.
        """
        beta = self.smooth_beta
        threshold = 1.0 / beta
        sparse = torch.exp(beta * s_hat - 1.0) / beta
        return torch.where(s_hat >= threshold, s_hat, sparse)

    def calibrate_noise(
        self,
        sensitivities: Tensor,
        clipping_bound: Optional[float] = None,
    ) -> Tensor:
        """
        Per-node Gaussian noise std.

        mechanism="tnp" (the contribution):
            sigma_v = B * S*_beta(v,t) * nu,
        where B = embedding_sensitivity and nu = noise_multiplier (calibrated for
        the composed budget). Because the noise scale is proportional to the
        SMOOTH bound (not the raw local sensitivity), it varies by at most a
        factor e^beta between neighbors and therefore does not leak the
        neighborhood.

        mechanism="standard_gaussian" (comparison arm) [C8]:
            sigma_v = B * D_max * nu   (CONSTANT for every node),
        the true global-sensitivity Gaussian baseline: D_max edges each
        contributing weight at most 1. (Emulating this with decay_alpha=0 is
        wrong -- it yields B * min(deg_v, D_max) * nu, which is still
        degree-dependent and understates the baseline's noise on every
        non-saturated node.)

        Args:
            sensitivities: [N] RAW local sensitivities s_hat from
                `compute_temporal_sensitivity`.
            clipping_bound: ignored for the DP scale (kept for signature
                compatibility); the embedding sensitivity B sets the scale.
        Returns:
            noise_scales: [N] per-node noise standard deviations.
        """
        if self.mechanism == "standard_gaussian":
            scale = self.embedding_sensitivity * float(self.max_degree) * self.noise_multiplier
            return torch.full_like(sensitivities, scale)
        S_beta = self.smooth_sensitivity(sensitivities)
        return S_beta * self.embedding_sensitivity * self.noise_multiplier

    def apply_noise(self, node_embeddings: Tensor, noise_scales: Tensor) -> Tensor:
        """Add N(0, sigma_v^2 I) per node during training (identity at eval)."""
        if not self.training:
            return node_embeddings
        if self._requires_step_calibration:
            raise RuntimeError(
                "TNP was constructed with a PROVISIONAL composition step count "
                "(config privacy.tnp.composition_steps: null) and has not been "
                "recalibrated. Training with an uncalibrated count would make "
                "the reported epsilon meaningless. Call "
                "model.tnp.recalibrate(target_epsilon=..., num_steps=<actual "
                "noise applications>) -- the Trainer/orchestrator does this from "
                "the real loader lengths -- or set composition_steps explicitly."
            )
        # noise_scales may be float64 (derived from epoch-second timestamps); match
        # the embedding dtype so the noised embeddings stay in the model's dtype.
        scales = noise_scales.unsqueeze(-1).to(node_embeddings.dtype)
        noise = torch.randn_like(node_embeddings) * scales
        return node_embeddings + noise

    @staticmethod
    def get_noise_reduction_factor(
        temporal_window: int,
        decay_alpha: float,
        avg_degree: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Noise reduction of TNP vs. the standard Gaussian mechanism.

        Let rho be the sensitivity ratio S_temporal / S_max. For W uniformly-spaced
        neighbors over the window, the SUM of decay weights is
            S_temporal = sum_{k=0}^{W-1} e^{-alpha k} = (1 - e^{-alpha W}) / (1 - e^{-alpha}),
        the worst-case standard mechanism scales noise to S_max = W, so
            rho = S_temporal / W          (the sigma ratio; TNP_sigma / standard_sigma)
        and the NOISE REDUCTION is (1 - rho) * 100 percent.

        IMPORTANT (corrects a paper-text arithmetic error): with alpha=0.1, W=50,
            S_temporal = 0.9933 / 0.0952 ~= 10.43      <-- this is the SUM, not the ratio
            rho        = 10.43 / 50      ~= 0.209       (sigma reduced ~4.79x)
            reduction  = (1 - 0.209)*100 ~= 79.1%
        So the defensible headline is "~79% noise reduction (~4.8x lower sigma)", NOT
        "NRF = 10.43" or "90.4%": 10.43 is S_temporal, and 4.79x is 1/rho. The
        `noise_reduction_pct` field below is the value to quote.
        """
        alpha = decay_alpha
        W = temporal_window

        if W * alpha < 1e-10:
            rho_max = 1.0
        else:
            rho_max = (1.0 - math.exp(-alpha * W)) / max(W * (1.0 - math.exp(-alpha)), 1e-10)

        S_temporal = sum(math.exp(-alpha * k) for k in range(W))  # the SUM (e.g. ~10.43)
        rho_expected = S_temporal / W if W > 0 else 1.0            # the RATIO (e.g. ~0.209)

        result = {
            "S_temporal_sum": S_temporal,          # the decay-weight SUM (NOT the reduction)
            "sigma_ratio": rho_expected,           # TNP_sigma / standard_sigma
            "sigma_reduction_factor": (1.0 / rho_expected) if rho_expected > 0 else float("inf"),
            "rho_max_uniform": rho_max,
            "rho_expected_discrete": rho_expected,
            "noise_reduction_pct": (1.0 - rho_expected) * 100,   # <-- quote THIS (~79%)
            "temporal_window": W,
            "decay_alpha": alpha,
        }
        if avg_degree is not None:
            result["sigma_tnp_relative"] = rho_expected
            result["sigma_global_relative"] = 1.0
        return result


# ============================================================================
# CONTRIBUTION 3: Adaptive Temporal Discrepancy Learning (ATDL)
# ============================================================================

# ---------- Multi-Scale Temporal Attention ----------

class MultiScaleTemporalAttention(nn.Module):
    """
    Novel multi-scale temporal attention mechanism (Contribution 3, Part A).

    Key Innovation:
        Unlike standard multi-head attention where all heads operate at the same
        temporal granularity, each head group in MSTA operates on a DIFFERENT
        temporal scale. This captures fraud patterns across multiple timescales:
          - Flash loans / sandwich attacks: seconds (scale = 60s)
          - Pump-and-dump coordination: minutes (scale = 300s)
          - Layering / structuring: hours (scale = 3600s)
          - Long-term money laundering: days (scale = 86400s)

    Architecture:
        For each temporal scale s_k:
          1. Filter edges within temporal window [t - s_k, t]
          2. Compute temporal-biased attention weights:
             attn_{uv} = softmax_v( (Q_v · K_u) / √d + b_temporal(|t_v - t_u|, s_k) )
          3. Aggregate neighbor messages weighted by attention

        Scale Fusion via learned gates:
          g_k = σ(W_gate · [h_scale_k ; h_global])
          h_fused = Σ_k g_k · h_scale_k  (normalized: Σ g_k = 1 via softmax)

    Args:
        hidden_dim: Feature dimension (must be divisible by num_heads).
        num_heads: Total attention heads (divided among scales).
        temporal_scales: List of temporal window sizes in seconds.
        heads_per_scale: Attention heads per temporal scale.
        dropout: General dropout rate.
        attention_dropout: Dropout on attention weights.
        use_relative_encoding: Use relative temporal encoding in attention.
        temperature: Attention score temperature scaling.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        temporal_scales: Optional[List[int]] = None,
        heads_per_scale: int = 2,
        dropout: float = 0.1,
        attention_dropout: float = 0.05,
        use_relative_encoding: bool = True,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.temporal_scales = temporal_scales or [60, 300, 3600, 86400]
        self.num_scales = len(self.temporal_scales)
        self.heads_per_scale = heads_per_scale
        self.num_heads = self.num_scales * heads_per_scale
        self.head_dim = hidden_dim // self.num_heads
        self.temperature = temperature
        self.use_relative_encoding = use_relative_encoding

        assert hidden_dim % self.num_heads == 0, (
            f"hidden_dim ({hidden_dim}) must be divisible by "
            f"num_heads ({self.num_heads} = {self.num_scales} scales × "
            f"{heads_per_scale} heads/scale)"
        )

        # Per-scale query/key/value projections
        self.q_projs = nn.ModuleList([
            nn.Linear(hidden_dim, self.head_dim * heads_per_scale, bias=False)
            for _ in range(self.num_scales)
        ])
        self.k_projs = nn.ModuleList([
            nn.Linear(hidden_dim, self.head_dim * heads_per_scale, bias=False)
            for _ in range(self.num_scales)
        ])
        self.v_projs = nn.ModuleList([
            nn.Linear(hidden_dim, self.head_dim * heads_per_scale, bias=False)
            for _ in range(self.num_scales)
        ])

        # Temporal bias: learnable function of temporal distance per scale
        if use_relative_encoding:
            self.temporal_bias_projs = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(1, self.head_dim),
                    nn.Tanh(),
                    nn.Linear(self.head_dim, heads_per_scale),
                )
                for _ in range(self.num_scales)
            ])
        else:
            self.temporal_bias_projs = None

        # Scale fusion gate: g_k = σ(W · [h_k; h_global])
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, self.num_scales),
        )

        # Output projection (concatenate all scale outputs → hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Normalization and dropout
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.attn_dropout = nn.Dropout(attention_dropout)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_features: Optional[Tensor],
        timestamps: Tensor,
        node_timestamps: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Multi-scale temporal attention forward pass.

        Args:
            x: [N, hidden_dim] node features.
            edge_index: [2, E] directed edges (src → dst).
            edge_features: [E, edge_dim] or None.
            timestamps: [E] edge timestamps in seconds.
            node_timestamps: [N] optional per-node reference timestamps.
                If None, uses max incoming edge timestamp per node.

        Returns:
            out: [N, hidden_dim] updated node representations.
        """
        N = x.size(0)
        src, dst = edge_index  # [E], [E]
        residual = x

        # Infer per-node reference time (latest transaction time)
        if node_timestamps is None:
            if timestamps.numel() == 0:
                # [C9] Empty induced subgraph (possible for small clients under
                # the ownership partition): no edge times to reduce over —
                # timestamps.max() would raise on an empty tensor. Every scale
                # window is empty below, so the reference values are unused.
                node_timestamps = torch.zeros(
                    N, dtype=timestamps.dtype, device=x.device
                )
            else:
                node_timestamps = scatter(
                    timestamps, dst, dim=0, dim_size=N, reduce="max"
                )
                # Fill nodes with no edges using global max
                node_timestamps = torch.where(
                    node_timestamps > 0, node_timestamps, timestamps.max()
                )

        # Compute temporal distances: |t_node - t_edge|
        temporal_dist = (node_timestamps[dst] - timestamps).abs()  # [E]

        # Process each temporal scale
        scale_outputs = []
        for s_idx, scale in enumerate(self.temporal_scales):
            # Filter edges within this temporal window
            scale_mask = temporal_dist <= scale  # [E] boolean
            if scale_mask.sum() == 0:
                # No edges in this window — use zero
                scale_outputs.append(torch.zeros(
                    N, self.head_dim * self.heads_per_scale, device=x.device
                ))
                continue

            s_edge_index = edge_index[:, scale_mask]  # [2, E_s]
            s_src, s_dst = s_edge_index
            s_temporal_dist = temporal_dist[scale_mask]  # [E_s]

            # Query (destination) / Key (source) / Value (source)
            Q = self.q_projs[s_idx](x)  # [N, heads_per_scale * head_dim]
            K = self.k_projs[s_idx](x)  # [N, heads_per_scale * head_dim]
            V = self.v_projs[s_idx](x)  # [N, heads_per_scale * head_dim]

            # Reshape for multi-head: [N, heads_per_scale, head_dim]
            hps = self.heads_per_scale
            Q = Q.view(N, hps, self.head_dim)
            K = K.view(N, hps, self.head_dim)
            V = V.view(N, hps, self.head_dim)

            # Compute attention scores: (Q_dst · K_src) / √d
            q_dst = Q[s_dst]  # [E_s, hps, head_dim]
            k_src = K[s_src]  # [E_s, hps, head_dim]
            v_src = V[s_src]  # [E_s, hps, head_dim]

            # Dot-product attention
            attn_scores = (q_dst * k_src).sum(dim=-1)  # [E_s, hps]
            attn_scores = attn_scores / (math.sqrt(self.head_dim) * self.temperature)

            # Add temporal bias
            if self.temporal_bias_projs is not None:
                # Normalize temporal distance by scale for stable input
                # Distance computed in the timestamps' dtype (float64) for precision,
                # then cast to the layer dtype for the bias MLP.
                norm_dist = (s_temporal_dist / scale).unsqueeze(-1).to(x.dtype)  # [E_s, 1]
                t_bias = self.temporal_bias_projs[s_idx](norm_dist)  # [E_s, hps]
                attn_scores = attn_scores + t_bias

            # Softmax over incoming edges per destination node, per head
            E_s = s_edge_index.size(1)
            flat_dst = s_dst.unsqueeze(1).expand(-1, hps).reshape(-1)  # [E_s*hps]
            flat_scores = attn_scores.reshape(-1)  # [E_s*hps]
            flat_attn = pyg_softmax(flat_scores, flat_dst, num_nodes=N)  # [E_s*hps]
            attn_weights = flat_attn.view(E_s, hps)  # [E_s, hps]

            attn_weights = self.attn_dropout(attn_weights)

            # Weighted aggregation
            weighted_v = v_src * attn_weights.unsqueeze(-1)  # [E_s, hps, head_dim]
            weighted_v_flat = weighted_v.view(E_s, hps * self.head_dim)  # [E_s, hps*hd]

            agg = scatter(
                weighted_v_flat, s_dst, dim=0, dim_size=N, reduce="sum"
            )  # [N, hps * head_dim]

            scale_outputs.append(agg)

        # Stack scale outputs: [N, num_scales, hps * head_dim]
        scale_stack = torch.stack(scale_outputs, dim=1)  # [N, num_scales, hps*hd]

        # Compute global representation (mean across scales)
        # Each scale output is [N, hps * head_dim]
        # Concatenate all scales = [N, num_scales * hps * head_dim] = [N, hidden_dim]
        h_cat_all = scale_stack.view(N, -1)  # [N, hidden_dim]
        h_global_full = h_cat_all

        # Fusion gating
        gate_logits = []
        for s_idx in range(self.num_scales):
            h_s = scale_stack[:, s_idx, :]  # [N, hps * head_dim]
            # Pad to hidden_dim if needed
            if h_s.size(1) < self.hidden_dim:
                h_s_pad = F.pad(h_s, (0, self.hidden_dim - h_s.size(1)))
            else:
                h_s_pad = h_s
            gate_input = torch.cat([h_s_pad, h_global_full], dim=-1)  # [N, 2*hidden_dim]
            gate_logits.append(self.fusion_gate(gate_input)[:, s_idx])  # [N]

        gate_weights = torch.softmax(
            torch.stack(gate_logits, dim=-1), dim=-1
        )  # [N, num_scales]

        # Weighted sum of scale representations
        fused = (scale_stack * gate_weights.unsqueeze(-1)).sum(dim=1)  # [N, hps*hd]

        # If fused dim != hidden_dim, project
        if fused.size(1) != self.hidden_dim:
            fused = F.pad(fused, (0, self.hidden_dim - fused.size(1)))

        # Output projection + residual + norm
        out = self.output_proj(fused)
        out = self.dropout(out)
        out = self.layer_norm(out + residual)

        return out


# ---------- Discrepancy-Aware Message Passing ----------

class DiscrepancyAwareMessagePassing(MessagePassing):
    """
    Novel discrepancy-aware message passing mechanism (Contribution 3, Part B).

    Key Innovation:
        Standard message passing aggregates neighbor features via sum/mean,
        losing directional information about HOW source and destination differ.
        In fraud detection, these discrepancies are highly informative:
        fraudulent nodes exhibit anomalous difference patterns with neighbors
        (e.g., sending much more than receiving, sudden behavior changes).

    Message Construction:
        m_{u→v} = MLP([h_u; h_v; h_u - h_v; h_u ⊙ h_v; |h_u - h_v|; e_{uv}])

        The discrepancy features (h_u - h_v, h_u ⊙ h_v, |h_u - h_v|) explicitly
        encode the relationship asymmetry between connected nodes.

    Bidirectional Mode:
        Computes both forward (src→dst) and backward (dst→src) messages,
        capturing that sender and receiver behaviors differ (e.g., a money
        laundering source sends many small transactions while the sink receives
        large aggregated ones).

    Aggregation:
        Attention-weighted aggregation where attention scores are derived from
        message content, allowing the model to focus on the most anomalous
        neighbor relationships.

    Args:
        hidden_dim: Node feature dimension.
        edge_dim: Edge feature dimension.
        num_heads: Number of attention heads for aggregation.
        discrepancy_features: List of discrepancy operations to use.
        bidirectional: Compute both forward and backward discrepancies.
        residual: Use residual connections.
        layer_norm: Use layer normalization.
        dropout: Feature dropout rate.
        message_dropout: Message-specific dropout rate.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        edge_dim: int = 0,
        num_heads: int = 4,
        discrepancy_features: Optional[List[str]] = None,
        bidirectional: bool = True,
        residual: bool = True,
        layer_norm: bool = True,
        dropout: float = 0.15,
        message_dropout: float = 0.1,
    ):
        super().__init__(aggr=None, flow="source_to_target")  # Custom aggregation
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.bidirectional = bidirectional
        self.residual = residual
        self.use_layer_norm = layer_norm
        self.discrepancy_ops = discrepancy_features or [
            "subtract", "element_multiply", "absolute_diff"
        ]

        assert hidden_dim % num_heads == 0, (
            f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
        )

        # Compute message input dimension
        # Base: h_src + h_dst = 2 * hidden_dim
        msg_input_dim = 2 * hidden_dim
        # Discrepancy features
        for op in self.discrepancy_ops:
            if op in ("subtract", "element_multiply", "absolute_diff"):
                msg_input_dim += hidden_dim
            else:
                raise ValueError(f"Unknown discrepancy operation: {op}")
        # Edge features
        msg_input_dim += edge_dim

        # Message MLP: projects enriched messages to hidden_dim
        self.message_mlp = nn.Sequential(
            nn.Linear(msg_input_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(message_dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # Attention mechanism for weighted aggregation
        self.attn_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_scale = math.sqrt(self.head_dim)

        # Backward message MLP (for bidirectional mode)
        if bidirectional:
            self.message_mlp_backward = nn.Sequential(
                nn.Linear(msg_input_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(message_dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
            )
            # Fusion of forward and backward
            self.direction_fusion = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
            )

        # Output
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

        if layer_norm:
            self.norm = nn.LayerNorm(hidden_dim)
        else:
            self.norm = nn.Identity()

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_features: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Discrepancy-aware message passing forward.

        Args:
            x: [N, hidden_dim] node features.
            edge_index: [2, E] directed edges.
            edge_features: [E, edge_dim] edge attributes (optional).

        Returns:
            out: [N, hidden_dim] updated node features.
        """
        residual = x

        # Forward direction: src → dst
        out_fwd = self._message_and_aggregate(x, edge_index, edge_features, "forward")

        if self.bidirectional:
            # Backward direction: dst → src (reverse edges)
            rev_edge_index = edge_index.flip(0)
            out_bwd = self._message_and_aggregate(
                x, rev_edge_index, edge_features, "backward"
            )
            # Fuse forward and backward
            out = self.direction_fusion(torch.cat([out_fwd, out_bwd], dim=-1))
        else:
            out = out_fwd

        # Output projection + residual + norm
        out = self.output_proj(out)
        out = self.dropout(out)

        if self.residual:
            out = out + residual
        out = self.norm(out)

        return out

    def _message_and_aggregate(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_features: Optional[Tensor],
        direction: str,
    ) -> Tensor:
        """Compute messages, attention weights, and aggregate."""
        N = x.size(0)
        src, dst = edge_index  # [E]

        h_src = x[src]  # [E, hidden_dim]
        h_dst = x[dst]  # [E, hidden_dim]

        # Construct enriched message input
        msg_parts = [h_src, h_dst]
        for op in self.discrepancy_ops:
            if op == "subtract":
                msg_parts.append(h_src - h_dst)
            elif op == "element_multiply":
                msg_parts.append(h_src * h_dst)
            elif op == "absolute_diff":
                msg_parts.append((h_src - h_dst).abs())
        if edge_features is not None:
            msg_parts.append(edge_features)

        msg_input = torch.cat(msg_parts, dim=-1)  # [E, msg_input_dim]

        # Compute messages via MLP
        mlp = self.message_mlp if direction == "forward" else self.message_mlp_backward
        messages = mlp(msg_input)  # [E, hidden_dim]

        # Attention-weighted aggregation
        # Query from destination, Key from message
        Q = self.attn_query(x[dst])  # [E, hidden_dim]
        K = self.attn_key(messages)   # [E, hidden_dim]

        # Reshape for multi-head: [E, num_heads, head_dim]
        E_count = edge_index.size(1)
        Q = Q.view(E_count, self.num_heads, self.head_dim)
        K = K.view(E_count, self.num_heads, self.head_dim)
        messages_mh = messages.view(E_count, self.num_heads, self.head_dim)

        # Attention scores
        attn_scores = (Q * K).sum(dim=-1) / self.attn_scale  # [E, num_heads]

        # Softmax per destination node, per head
        flat_dst = dst.unsqueeze(1).expand(-1, self.num_heads).reshape(-1)
        flat_scores = attn_scores.reshape(-1)
        flat_attn = pyg_softmax(flat_scores, flat_dst, num_nodes=N)
        attn_weights = flat_attn.view(E_count, self.num_heads)  # [E, num_heads]

        # Weighted messages
        weighted_msgs = messages_mh * attn_weights.unsqueeze(-1)  # [E, nh, hd]
        weighted_msgs = weighted_msgs.view(E_count, self.hidden_dim)  # [E, hidden_dim]

        # Scatter-add to destination nodes
        out = scatter(
            weighted_msgs, dst, dim=0, dim_size=N, reduce="sum"
        )  # [N, hidden_dim]

        return out


# ---------- ATDL Layer (combines temporal attention + discrepancy MP) ----------

class ATDLLayer(nn.Module):
    """
    Single ATDL (Adaptive Temporal Discrepancy Learning) layer.

    Combines MultiScaleTemporalAttention and DiscrepancyAwareMessagePassing
    with a feed-forward network and residual connections.

    Architecture per layer:
        h' = MultiScaleTemporalAttention(h, edges, timestamps)
        h'' = DiscrepancyAwareMessagePassing(h', edges, edge_features)
        h_out = FFN(h'') + h''
        (with LayerNorm after each sub-layer)

    Supports gradient checkpointing for memory efficiency on RTX 3090 (24GB).

    Args:
        hidden_dim: Feature dimension.
        edge_dim: Edge feature dimension.
        temporal_attention_cfg: Config dict for MultiScaleTemporalAttention.
        discrepancy_gnn_cfg: Config dict for DiscrepancyAwareMessagePassing.
        ffn_expansion: Feed-forward hidden dim expansion factor.
        dropout: Dropout rate.
        use_checkpoint: Enable gradient checkpointing.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        edge_dim: int = 0,
        temporal_attention_cfg: Optional[Dict] = None,
        discrepancy_gnn_cfg: Optional[Dict] = None,
        ffn_expansion: int = 4,
        dropout: float = 0.1,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint

        ta_cfg = temporal_attention_cfg or {}
        dg_cfg = discrepancy_gnn_cfg or {}

        # Sub-layer 1: Multi-scale temporal attention
        self.temporal_attention = MultiScaleTemporalAttention(
            hidden_dim=hidden_dim,
            num_heads=ta_cfg.get("num_heads", 8),
            temporal_scales=ta_cfg.get("temporal_scales", [60, 300, 3600, 86400]),
            heads_per_scale=ta_cfg.get("heads_per_scale", 2),
            dropout=ta_cfg.get("dropout", 0.1),
            attention_dropout=ta_cfg.get("attention_dropout", 0.05),
            use_relative_encoding=ta_cfg.get("use_relative_encoding", True),
            temperature=ta_cfg.get("temperature", 1.0),
        )

        # Sub-layer 2: Discrepancy-aware message passing
        self.discrepancy_mp = DiscrepancyAwareMessagePassing(
            hidden_dim=hidden_dim,
            edge_dim=edge_dim,
            num_heads=dg_cfg.get("num_heads", 4),
            discrepancy_features=dg_cfg.get(
                "discrepancy_features",
                ["subtract", "element_multiply", "absolute_diff"],
            ),
            bidirectional=dg_cfg.get(
                "discrepancy_type", "bidirectional"
            ) == "bidirectional",
            residual=dg_cfg.get("residual", True),
            layer_norm=dg_cfg.get("layer_norm", True),
            dropout=dg_cfg.get("dropout", 0.15),
            message_dropout=dg_cfg.get("message_dropout", 0.1),
        )

        # Sub-layer 3: Position-wise feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ffn_expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * ffn_expansion, hidden_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_features: Optional[Tensor],
        timestamps: Tensor,
        node_timestamps: Optional[Tensor] = None,
    ) -> Tensor:
        """
        ATDL layer forward pass.

        Args:
            x: [N, hidden_dim] node features.
            edge_index: [2, E] edges.
            edge_features: [E, edge_dim] edge attributes.
            timestamps: [E] edge timestamps.
            node_timestamps: [N] optional per-node reference timestamps.

        Returns:
            out: [N, hidden_dim] updated node features.
        """
        if self.use_checkpoint and self.training:
            # Gradient checkpointing: trade compute for memory
            x = grad_checkpoint(
                self._forward_temporal_attention,
                x, edge_index, edge_features, timestamps, node_timestamps,
                use_reentrant=False,
            )
            x = grad_checkpoint(
                self._forward_discrepancy_mp,
                x, edge_index, edge_features,
                use_reentrant=False,
            )
        else:
            x = self._forward_temporal_attention(
                x, edge_index, edge_features, timestamps, node_timestamps
            )
            x = self._forward_discrepancy_mp(x, edge_index, edge_features)

        # Feed-forward with residual
        residual = x
        x = self.ffn(x)
        x = self.ffn_norm(x + residual)

        return x

    def _forward_temporal_attention(
        self, x, edge_index, edge_features, timestamps, node_timestamps
    ):
        return self.temporal_attention(
            x, edge_index, edge_features, timestamps, node_timestamps
        )

    def _forward_discrepancy_mp(self, x, edge_index, edge_features):
        return self.discrepancy_mp(x, edge_index, edge_features)


# ============================================================================
# TEMPURA: Main Model (integrates all components)
# ============================================================================

class TEMPURA(nn.Module):
    """
    TEMPURA: Temporal Privacy-Aware Graph Learning Model.

    End-to-end architecture for privacy-preserving fraud detection on temporal
    transaction graphs. Integrates all three contributions:

    Pipeline:
        1. Edge sequences → SequenceEncoder (GRU) → per-node transaction embeddings
        2. Timestamps → TemporalPositionalEncoding → temporal features
        3. Concatenate + project to hidden_dim
        4. L × ATDLLayer (multi-scale temporal attention + discrepancy MP)
        5. [Training only] TNP noise injection for differential privacy
        6. Classification head → fraud probabilities

    The model is designed for federated learning:
        - encode() extracts representations without the classifier (for transfer)
        - freeze_encoder() / unfreeze_encoder() for fine-tuning strategies
        - get_model_complexity() reports stats for the paper

    Args:
        config: Configuration dictionary (from config.yaml model + privacy sections).
        node_input_dim: Input node feature dimension (auto-detected if None in config).
        edge_input_dim: Input edge feature dimension (auto-detected if None in config).
    """

    def __init__(
        self,
        config: Dict,
        node_input_dim: Optional[int] = None,
        edge_input_dim: Optional[int] = None,
    ):
        super().__init__()
        model_cfg = config.get("model", config)
        privacy_cfg = config.get("privacy", {})
        hardware_cfg = config.get("hardware", {})

        # Resolve dimensions
        proj_cfg = model_cfg.get("input_projection", {})
        self.hidden_dim = proj_cfg.get("projection_dim", 256)
        self.node_input_dim = node_input_dim or proj_cfg.get("node_input_dim", 16)
        self.edge_input_dim = edge_input_dim or proj_cfg.get("edge_input_dim", 8)

        seq_cfg = model_cfg.get("sequence_encoder", {})
        te_cfg = model_cfg.get("temporal_encoding", {})
        ta_cfg = model_cfg.get("temporal_attention", {})
        dg_cfg = model_cfg.get("discrepancy_gnn", {})
        cls_cfg = model_cfg.get("classifier", {})
        tnp_cfg = privacy_cfg.get("tnp", {})

        use_checkpoint = hardware_cfg.get("gradient_checkpointing", True)

        # ---- Component 1: Sequence Encoder ----
        self.sequence_encoder = SequenceEncoder(
            input_dim=self.edge_input_dim,
            hidden_dim=seq_cfg.get("hidden_dim", 128),
            num_layers=seq_cfg.get("num_layers", 2),
            dropout=seq_cfg.get("dropout", 0.1),
            bidirectional=seq_cfg.get("bidirectional", False),
            max_seq_length=seq_cfg.get("max_seq_length", 50),
            cache_size=seq_cfg.get("cache_size", 0),
        )
        seq_output_dim = self.sequence_encoder.output_dim

        # ---- Component 2: Temporal Positional Encoding ----
        self.temporal_encoding = TemporalPositionalEncoding(
            dim=te_cfg.get("dim", 64),
            num_frequency_bands=te_cfg.get("num_frequency_bands", 16),
            learnable=te_cfg.get("learnable", True),
            max_period=te_cfg.get("max_period", 86400.0),
            min_period=te_cfg.get("min_period", 1.0),
        )
        temporal_dim = te_cfg.get("dim", 64)

        # ---- Input Projection ----
        # Combine: node_features + sequence_embedding + temporal_encoding → hidden_dim
        combined_input_dim = self.node_input_dim + seq_output_dim + temporal_dim
        proj_dropout = proj_cfg.get("dropout", 0.1)
        self.input_projection = nn.Sequential(
            nn.Linear(combined_input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            get_activation(proj_cfg.get("activation", "gelu")),
            nn.Dropout(proj_dropout),
        )

        # Edge feature projection (for message passing)
        self.edge_projection = nn.Sequential(
            nn.Linear(self.edge_input_dim, self.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(self.hidden_dim // 2, self.hidden_dim // 4),
        )
        self.edge_proj_dim = self.hidden_dim // 4

        # ---- Component 3: ATDL Layers ----
        num_layers = dg_cfg.get("num_layers", 3)
        self.atdl_layers = nn.ModuleList([
            ATDLLayer(
                hidden_dim=self.hidden_dim,
                edge_dim=self.edge_proj_dim,
                temporal_attention_cfg=ta_cfg,
                discrepancy_gnn_cfg=dg_cfg,
                dropout=dg_cfg.get("dropout", 0.15),
                use_checkpoint=use_checkpoint,
            )
            for _ in range(num_layers)
        ])

        # Jumping Knowledge connection
        self.jk_mode = dg_cfg.get("jk_connection", "last")
        if self.jk_mode == "cat":
            self.jk_proj = nn.Linear(
                self.hidden_dim * (num_layers + 1), self.hidden_dim
            )
        elif self.jk_mode == "max":
            self.jk_proj = None  # Element-wise max, no extra parameters
        else:
            self.jk_proj = None  # "last" — just use final layer output

        # ---- Component 4: TNP Privacy Mechanism ----
        self.tnp_enabled = tnp_cfg.get("enabled", False)
        if self.tnp_enabled:
            # [C7] composition_steps: null means "computed from the ACTUAL number
            # of noise applications". The model cannot know loader lengths, so a
            # null constructs TNP in PROVISIONAL mode: it refuses to add training
            # noise until the Trainer (centralized: epochs x len(train_loader))
            # or the federated orchestrator (rounds x local_epochs x max
            # batches) recalibrates it. The previous fallback silently guessed
            # rounds x local_epochs from the federated schedule — wrong for
            # centralized runs and for any batched loader, which is precisely
            # the composition undercount this revision eliminates.
            num_steps = tnp_cfg.get("composition_steps")
            steps_provisional = num_steps is None
            self.tnp = TemporalNeighborhoodPrivacy(
                epsilon=tnp_cfg.get("epsilon_total", 1.0),
                delta=tnp_cfg.get("delta", 1e-5),
                decay_alpha=tnp_cfg.get("decay_alpha", 0.1),
                max_degree=tnp_cfg.get("max_degree", 64),
                embedding_sensitivity=tnp_cfg.get("embedding_sensitivity", 1.0),
                smooth_beta=tnp_cfg.get("smooth_beta", None),
                num_composition_steps=1 if steps_provisional else int(num_steps),
                steps_provisional=steps_provisional,
                noise_multiplier=tnp_cfg.get("noise_multiplier", None),
                rdp_orders=privacy_cfg.get("rdp", {}).get("orders", None),
                mechanism=tnp_cfg.get("noise_mechanism", "tnp"),
            )
        else:
            self.tnp = None

        # ---- Component 5: Classification Head ----
        cls_hidden_dims = cls_cfg.get("hidden_dims", [256, 128, 64])
        cls_dropout = cls_cfg.get("dropout", 0.3)
        cls_activation = cls_cfg.get("activation", "gelu")
        output_dim = cls_cfg.get("output_dim", 2)
        use_layer_norm = cls_cfg.get("layer_norm", True)

        classifier_layers = []
        prev_dim = self.hidden_dim
        for hdim in cls_hidden_dims:
            classifier_layers.append(nn.Linear(prev_dim, hdim))
            if use_layer_norm:
                classifier_layers.append(nn.LayerNorm(hdim))
            classifier_layers.append(get_activation(cls_activation))
            classifier_layers.append(nn.Dropout(cls_dropout))
            prev_dim = hdim
        classifier_layers.append(nn.Linear(prev_dim, output_dim))
        self.classifier = nn.Sequential(*classifier_layers)

        # Initialize weights
        self._init_weights()

        logger.info(
            f"TEMPURA initialized: {count_parameters(self):,} parameters, "
            f"{num_layers} ATDL layers, hidden_dim={self.hidden_dim}, "
            f"TNP={'enabled' if self.tnp_enabled else 'disabled'}"
        )

    def _init_weights(self):
        """Xavier/Kaiming initialization for all linear layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.GRU):
                for name, param in module.named_parameters():
                    if "weight" in name:
                        nn.init.orthogonal_(param)
                    elif "bias" in name:
                        nn.init.zeros_(param)

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        timestamps: Tensor,
        edge_sequences: Optional[Tensor] = None,
        sequence_lengths: Optional[Tensor] = None,
        node_timestamps: Optional[Tensor] = None,
        node_ids: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Dict[str, float]]:
        """
        Full forward pass: features → ATDL layers → [TNP noise] → classification.

        Args:
            node_features: [N, node_input_dim] raw node features.
            edge_index: [2, E] directed edges.
            edge_features: [E, edge_input_dim] raw edge attributes.
            timestamps: [E] edge timestamps in seconds.
            edge_sequences: [N, max_seq_len, edge_input_dim] per-node edge seqs.
            sequence_lengths: [N] sequence lengths per node.
            node_timestamps: [N] per-node reference timestamps.
            node_ids: [N] node identifiers for sequence cache.

        Returns:
            logits: [N, output_dim] classification logits.
            info: Dictionary with privacy cost and other metadata.
        """
        N = node_features.size(0)
        info = {"privacy_cost": 0.0, "tnp_applied": False}

        # ---- Encode edge sequences ----
        if edge_sequences is not None and sequence_lengths is not None:
            seq_embed = self.sequence_encoder(
                edge_sequences, sequence_lengths, node_ids
            )  # [N, seq_output_dim]
        else:
            seq_embed = torch.zeros(
                N, self.sequence_encoder.output_dim, device=node_features.device
            )

        # ---- Temporal positional encoding ----
        if node_timestamps is not None:
            temporal_embed = self.temporal_encoding(
                node_timestamps
            )  # [N, temporal_dim]
        else:
            # Use mean of incident edge timestamps per node
            mean_ts = scatter(
                timestamps, edge_index[1], dim=0, dim_size=N, reduce="mean"
            )
            temporal_embed = self.temporal_encoding(mean_ts)

        # ---- Input projection ----
        combined = torch.cat(
            [node_features, seq_embed, temporal_embed], dim=-1
        )
        h = self.input_projection(combined)  # [N, hidden_dim]

        # ---- Project edge features ----
        edge_proj = self.edge_projection(edge_features)  # [E, edge_proj_dim]

        # ---- ATDL layers ----
        layer_outputs = [h]
        for layer in self.atdl_layers:
            h = layer(h, edge_index, edge_proj, timestamps, node_timestamps)
            layer_outputs.append(h)

        # ---- Jumping Knowledge ----
        if self.jk_mode == "cat":
            h = self.jk_proj(torch.cat(layer_outputs, dim=-1))
        elif self.jk_mode == "max":
            h = torch.stack(layer_outputs, dim=0).max(dim=0)[0]
        # else: "last" — h is already the final layer output

        # ---- TNP noise injection (training only) ----
        # A graph mini-batch may have no induced edges; TNP is skipped then.
        # This is exact under edge-level adjacency PRECISELY when the batch is
        # self-contained: full-client-subgraph batching (training.federated.
        # local_batch_size: null) with per-client edge sequences [C10], so that
        # every edge influencing these embeddings appears in edge_index. Then
        # E = 0 implies the release depends on no edge and zero noise is
        # correct. With sequences that reference edges outside the batch, the
        # sensitivity below would undercount — which is why C10 rebuilds
        # sequences per split/client.
        if self.tnp is not None and self.training and timestamps.numel() > 0:
            # [M3] Per-node reference times, matching the attention model: the
            # influence of an edge on node v decays relative to v's OWN latest
            # activity (the reference MSTA attends with), not the global batch
            # maximum. Using the batch max UNDERSTATES s_hat for every node
            # whose last transaction predates it (larger |t - t_uv| => smaller
            # weights) and would therefore under-noise the release.
            if node_timestamps is not None:
                ref_times = node_timestamps
            else:
                ref_times = scatter(
                    timestamps, edge_index[1], dim=0, dim_size=N, reduce="max"
                )
                ref_times = torch.where(
                    ref_times > 0, ref_times, timestamps.max()
                )
            s_hat = self.tnp.compute_temporal_sensitivity(
                edge_index=edge_index,
                timestamps=timestamps,
                target_time=ref_times,
                num_nodes=N,
            )
            noise_scales = self.tnp.calibrate_noise(s_hat)
            h = self.tnp.apply_noise(h, noise_scales)
            # [M4] Report the ACTUAL composed epsilon implied by the current
            # (nu, steps) — after orchestrator/Trainer recalibration this is the
            # mechanism's true budget share, not the constructor-time target.
            info["privacy_cost"] = self.tnp.get_epsilon()
            info["tnp_applied"] = True
            info["tnp_mechanism"] = self.tnp.mechanism
            info["per_step_noise_multiplier"] = self.tnp.noise_multiplier
            info["mean_raw_sensitivity"] = s_hat.mean().item()
            info["mean_smooth_sensitivity"] = self.tnp.smooth_sensitivity(s_hat).mean().item()
            info["mean_noise_scale"] = noise_scales.mean().item()

        # ---- Classification ----
        logits = self.classifier(h)  # [N, output_dim]

        return logits, info

    def encode(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        timestamps: Tensor,
        edge_sequences: Optional[Tensor] = None,
        sequence_lengths: Optional[Tensor] = None,
        node_timestamps: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Feature extraction only (no classifier, no TNP noise).

        CAUTION: outputs of this method carry NO differential-privacy
        protection — TNP is bypassed by design. Use it for local analysis or
        transfer WITHIN a trust boundary only; never release these embeddings
        across organizations. (Currently no pipeline code calls encode(); it is
        provided as a documented extension point.)

        Returns:
            h: [N, hidden_dim] node embeddings.
        """
        N = node_features.size(0)

        if edge_sequences is not None and sequence_lengths is not None:
            seq_embed = self.sequence_encoder(edge_sequences, sequence_lengths)
        else:
            seq_embed = torch.zeros(
                N, self.sequence_encoder.output_dim,
                device=node_features.device,
            )

        if node_timestamps is not None:
            temporal_embed = self.temporal_encoding(node_timestamps)
        else:
            mean_ts = scatter(
                timestamps, edge_index[1], dim=0, dim_size=N, reduce="mean"
            )
            temporal_embed = self.temporal_encoding(mean_ts)

        combined = torch.cat(
            [node_features, seq_embed, temporal_embed], dim=-1
        )
        h = self.input_projection(combined)

        edge_proj = self.edge_projection(edge_features)

        for layer in self.atdl_layers:
            h = layer(h, edge_index, edge_proj, timestamps, node_timestamps)

        return h

    def get_model_complexity(self) -> Dict[str, Union[int, float]]:
        """
        Report model complexity for the paper.

        Returns:
            Dictionary with parameter count, estimated FLOPs, and memory.
        """
        total_params = count_parameters(self)
        # Estimate memory (fp32): params * 4 bytes
        memory_mb = total_params * 4 / (1024 ** 2)
        # Breakdown by component
        breakdown = {
            "sequence_encoder": count_parameters(self.sequence_encoder),
            "temporal_encoding": count_parameters(self.temporal_encoding),
            "input_projection": count_parameters(self.input_projection),
            "edge_projection": count_parameters(self.edge_projection),
            "atdl_layers": count_parameters(self.atdl_layers),
            "classifier": count_parameters(self.classifier),
        }
        return {
            "total_params": total_params,
            "memory_mb_fp32": round(memory_mb, 2),
            "memory_mb_fp16": round(memory_mb / 2, 2),
            "breakdown": breakdown,
        }

    def freeze_encoder(self) -> None:
        """Freeze all layers except classifier (for federated fine-tuning)."""
        for name, param in self.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False
        logger.info("Encoder frozen. Only classifier is trainable.")

    def unfreeze_encoder(self) -> None:
        """Unfreeze all parameters."""
        for param in self.parameters():
            param.requires_grad = True
        logger.info("All parameters unfrozen.")


# ============================================================================
# Baseline Models (for fair comparison experiments)
# ============================================================================

class TGNBaseline(nn.Module):
    """
    Temporal Graph Network baseline (Rossi et al., 2020).

    Simplified TGN implementation for federated fraud detection comparison.
    Implements memory module with GRU updater and graph attention embedding.

    This is NOT claimed as a contribution — it serves as a temporal baseline
    to demonstrate ATDL's advantages (addresses Reviewer 2 D5).

    Args:
        node_dim: Input node feature dimension.
        edge_dim: Input edge feature dimension.
        memory_dim: Memory vector dimension per node.
        time_dim: Temporal encoding dimension.
        hidden_dim: Hidden layer dimension.
        num_heads: Attention heads.
        num_layers: Number of graph attention layers.
        output_dim: Classification output dimension.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        node_dim: int = 16,
        edge_dim: int = 8,
        memory_dim: int = 256,
        time_dim: int = 64,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 3,
        output_dim: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.memory_dim = memory_dim
        self.hidden_dim = hidden_dim

        # Temporal encoding
        self.time_enc = TemporalPositionalEncoding(dim=time_dim)

        # Memory module: GRU updater
        msg_dim = node_dim + edge_dim + time_dim
        self.memory_updater = nn.GRUCell(msg_dim, memory_dim)

        # Message function
        self.message_fn = nn.Sequential(
            nn.Linear(node_dim + edge_dim + time_dim, msg_dim),
            nn.GELU(),
        )

        # Graph attention embedding layers.
        # The forward pass projects to hidden_dim BEFORE each attention layer
        # (h = proj(h) then attn(h)), so every attention layer operates at
        # hidden_dim. (Sizing layer 0 at memory_dim + node_dim, as a previous
        # version did, crashed on the first forward: the layer received the
        # already-projected hidden_dim tensor.)
        self.embedding_layers = nn.ModuleList()
        in_dim = memory_dim + node_dim
        for _ in range(num_layers):
            self.embedding_layers.append(
                nn.MultiheadAttention(
                    embed_dim=hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    batch_first=True,
                )
            )

        # Projection layers to normalize dimensions between attention layers
        self.proj_layers = nn.ModuleList()
        self.proj_layers.append(nn.Linear(in_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.proj_layers.append(nn.Linear(hidden_dim, hidden_dim))

        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

        # Node memories (initialized to zero, updated during forward)
        self._memory = None
        self._last_update = None

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        timestamps: Tensor,
        **kwargs,
    ) -> Tuple[Tensor, Dict]:
        """TGN forward pass."""
        N = node_features.size(0)
        device = node_features.device

        # Initialize memory if needed
        if self._memory is None or self._memory.size(0) != N:
            self._memory = torch.zeros(N, self.memory_dim, device=device)
            self._last_update = torch.zeros(N, device=device)

        # Compute temporal encodings for edges
        src, dst = edge_index
        time_enc = self.time_enc(timestamps)  # [E, time_dim]

        # Compute messages: combine source features, edge features, time enc
        src_feat = node_features[src]  # [E, node_dim]
        msg_input = torch.cat([src_feat, edge_features, time_enc], dim=-1)
        messages = self.message_fn(msg_input)  # [E, msg_dim]

        # Aggregate messages per destination (mean)
        agg_messages = scatter(
            messages, dst, dim=0, dim_size=N, reduce="mean"
        )  # [N, msg_dim]

        # Update memory with GRU. The updated memory participates in THIS
        # step's computation graph, but is stored DETACHED — the standard TGN
        # practice (Rossi et al. 2020): without the detach, the next step's
        # backward traverses the previous step's already-freed graph and
        # crashes ("backward through the graph a second time").
        mem = self.memory_updater(agg_messages, self._memory)
        self._memory = mem.detach()

        # Embedding: concatenate memory with node features
        h = torch.cat(
            [mem, node_features], dim=-1
        )  # [N, memory_dim + node_dim]

        # Apply graph attention layers
        for i, (attn_layer, proj, norm) in enumerate(
            zip(self.embedding_layers, self.proj_layers, self.layer_norms)
        ):
            h = proj(h)  # Project to hidden_dim
            # Self-attention (simplified: treat all nodes as a sequence)
            h_attn = h.unsqueeze(0)  # [1, N, hidden_dim] as batch
            h_out, _ = attn_layer(h_attn, h_attn, h_attn)
            h = norm(h_out.squeeze(0) + h)

        logits = self.classifier(h)
        return logits, {"privacy_cost": 0.0}

    def reset_memory(self):
        """Reset node memories (call between epochs/evaluations)."""
        self._memory = None
        self._last_update = None


class TGATBaseline(nn.Module):
    """
    Temporal Graph Attention Network baseline (Xu et al., 2020).

    Implements temporal attention with time encoding as attention bias.
    Simplified for federated fraud detection comparison.

    Args:
        node_dim: Input node feature dimension.
        edge_dim: Input edge feature dimension.
        time_dim: Temporal encoding dimension.
        hidden_dim: Hidden dimension.
        num_heads: Attention heads.
        num_layers: Number of layers.
        output_dim: Output dimension.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        node_dim: int = 16,
        edge_dim: int = 8,
        time_dim: int = 64,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 3,
        output_dim: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Temporal encoding
        self.time_enc = TemporalPositionalEncoding(dim=time_dim)

        # Input projection
        self.input_proj = nn.Linear(node_dim + time_dim, hidden_dim)

        # Edge feature projection
        self.edge_proj = nn.Linear(edge_dim + time_dim, hidden_dim)

        # Temporal attention layers
        self.attn_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.ffns = nn.ModuleList()
        for _ in range(num_layers):
            self.attn_layers.append(
                nn.MultiheadAttention(
                    hidden_dim, num_heads, dropout=dropout, batch_first=True
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))
            self.ffns.append(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Dropout(dropout),
            ))

        self.final_norm = nn.LayerNorm(hidden_dim)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        timestamps: Tensor,
        node_timestamps: Optional[Tensor] = None,
        **kwargs,
    ) -> Tuple[Tensor, Dict]:
        """TGAT forward pass."""
        N = node_features.size(0)

        # Temporal encoding for nodes
        if node_timestamps is not None:
            node_time_enc = self.time_enc(node_timestamps)
        else:
            mean_ts = scatter(
                timestamps, edge_index[1], dim=0, dim_size=N, reduce="mean"
            )
            node_time_enc = self.time_enc(mean_ts)

        # Input projection
        h = self.input_proj(
            torch.cat([node_features, node_time_enc], dim=-1)
        )

        # Apply temporal attention layers (simplified as self-attention)
        for attn, norm, ffn in zip(
            self.attn_layers, self.norms, self.ffns
        ):
            h_attn = h.unsqueeze(0)
            h_out, _ = attn(h_attn, h_attn, h_attn)
            h = norm(h_out.squeeze(0) + h)
            h = norm(ffn(h) + h)

        h = self.final_norm(h)
        logits = self.classifier(h)
        return logits, {"privacy_cost": 0.0}


class StandardGNNBaseline(nn.Module):
    """
    Standard GNN baseline without temporal or discrepancy components.

    Implements GCN, GAT, or GraphSAGE variants for ablation comparison.
    Demonstrates the value of ATDL's temporal and discrepancy innovations.

    Args:
        node_dim: Input node feature dimension.
        edge_dim: Input edge feature dimension.
        hidden_dim: Hidden dimension.
        num_layers: Number of GNN layers.
        gnn_type: "gcn", "gat", or "graphsage".
        num_heads: Attention heads (GAT only).
        output_dim: Classification output dimension.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        node_dim: int = 16,
        edge_dim: int = 8,
        hidden_dim: int = 256,
        num_layers: int = 3,
        gnn_type: str = "gcn",
        num_heads: int = 4,
        output_dim: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.gnn_type = gnn_type
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Input projection
        self.input_proj = nn.Linear(node_dim, hidden_dim)

        # GNN layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(num_layers):
            if gnn_type == "gcn":
                self.convs.append(GCNConvSimple(hidden_dim, hidden_dim))
            elif gnn_type == "gat":
                self.convs.append(
                    GATConvSimple(
                        hidden_dim, hidden_dim, heads=num_heads, dropout=dropout
                    )
                )
            elif gnn_type == "graphsage":
                self.convs.append(SAGEConvSimple(hidden_dim, hidden_dim))
            else:
                raise ValueError(f"Unknown GNN type: {gnn_type}")
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor = None,
        timestamps: Tensor = None,
        **kwargs,
    ) -> Tuple[Tensor, Dict]:
        """Standard GNN forward."""
        h = self.input_proj(node_features)

        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, edge_index)
            h = norm(F.gelu(h_new) + h)
            h = self.dropout(h)

        logits = self.classifier(h)
        return logits, {"privacy_cost": 0.0}


# ---------- Simple GNN Convolution Layers (for baselines) ----------

class GCNConvSimple(MessagePassing):
    """Simplified GCN convolution for baseline."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__(aggr="add")
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        x = self.linear(x)
        # Simple degree normalization
        row, col = edge_index
        deg = scatter(
            torch.ones(row.size(0), device=x.device),
            col, dim=0, dim_size=x.size(0), reduce="sum",
        ).clamp(min=1)
        deg_inv_sqrt = deg.pow(-0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        out = self.propagate(edge_index, x=x, norm=norm)
        return out + self.bias

    def message(self, x_j: Tensor, norm: Tensor) -> Tensor:
        return norm.unsqueeze(-1) * x_j


class GATConvSimple(MessagePassing):
    """Simplified GAT convolution for baseline."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__(aggr="add")
        self.heads = heads
        self.head_dim = out_dim // heads
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_src = nn.Parameter(torch.randn(1, heads, self.head_dim))
        self.attn_dst = nn.Parameter(torch.randn(1, heads, self.head_dim))
        self.dropout = nn.Dropout(dropout)
        self.proj = (
            nn.Linear(out_dim, out_dim)
            if out_dim != in_dim
            else nn.Identity()
        )
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        N = x.size(0)
        x = self.linear(x).view(N, self.heads, self.head_dim)
        src, dst = edge_index

        # Attention scores
        alpha_src = (x[src] * self.attn_src).sum(dim=-1)  # [E, heads]
        alpha_dst = (x[dst] * self.attn_dst).sum(dim=-1)  # [E, heads]
        alpha = F.leaky_relu(alpha_src + alpha_dst, 0.2)

        # Softmax per destination
        flat_dst = dst.unsqueeze(1).expand(-1, self.heads).reshape(-1)
        flat_alpha = alpha.reshape(-1)
        attn = pyg_softmax(flat_alpha, flat_dst, num_nodes=N).view(
            -1, self.heads
        )
        attn = self.dropout(attn)

        # Aggregate
        out = x[src] * attn.unsqueeze(-1)  # [E, heads, head_dim]
        out = scatter(
            out.view(-1, self.heads * self.head_dim),
            dst, dim=0, dim_size=N, reduce="sum",
        )
        return self.proj(out)


class SAGEConvSimple(MessagePassing):
    """Simplified GraphSAGE convolution for baseline."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__(aggr="mean")
        self.linear_self = nn.Linear(in_dim, out_dim, bias=False)
        self.linear_neigh = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        neigh = self.propagate(edge_index, x=x)
        out = self.linear_self(x) + self.linear_neigh(neigh) + self.bias
        return out

    def message(self, x_j: Tensor) -> Tensor:
        return x_j


# ============================================================================
# Model Factory
# ============================================================================

def build_model(
    config: Dict,
    node_input_dim: int,
    edge_input_dim: int,
    model_name: Optional[str] = None,
) -> nn.Module:
    """
    Build a model by name from config.

    Args:
        config: Full configuration dictionary.
        node_input_dim: Node feature dimension.
        edge_input_dim: Edge feature dimension.
        model_name: Model to build. If None, builds TEMPURA.
            Options: "tempura", "tgn", "tgat", "gcn", "gat", "graphsage"

    Returns:
        Instantiated model.
    """
    name = (
        model_name or config.get("model", {}).get("name", "TEMPURA")
    ).lower()
    hidden_dim = config.get("baselines", {}).get("shared", {}).get(
        "hidden_dim", 256
    )
    num_layers = config.get("baselines", {}).get("shared", {}).get(
        "num_layers", 3
    )
    dropout = config.get("baselines", {}).get("shared", {}).get(
        "dropout", 0.15
    )
    output_dim = config.get("model", {}).get("classifier", {}).get(
        "output_dim", 2
    )

    if name == "tempura":
        return TEMPURA(
            config,
            node_input_dim=node_input_dim,
            edge_input_dim=edge_input_dim,
        )

    elif name == "tgn":
        tgn_cfg = config.get("baselines", {}).get("tgn", {})
        return TGNBaseline(
            node_dim=node_input_dim,
            edge_dim=edge_input_dim,
            memory_dim=tgn_cfg.get("memory_dim", hidden_dim),
            time_dim=tgn_cfg.get("time_dim", 64),
            hidden_dim=hidden_dim,
            num_heads=tgn_cfg.get("num_heads", 4),
            num_layers=num_layers,
            output_dim=output_dim,
            dropout=dropout,
        )

    elif name == "tgat":
        tgat_cfg = config.get("baselines", {}).get("tgat", {})
        return TGATBaseline(
            node_dim=node_input_dim,
            edge_dim=edge_input_dim,
            time_dim=tgat_cfg.get("time_encoding_dim", 64),
            hidden_dim=hidden_dim,
            num_heads=tgat_cfg.get("num_heads", 4),
            num_layers=num_layers,
            output_dim=output_dim,
            dropout=dropout,
        )

    elif name in ("gcn", "gat", "graphsage"):
        return StandardGNNBaseline(
            node_dim=node_input_dim,
            edge_dim=edge_input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            gnn_type=name,
            num_heads=4,
            output_dim=output_dim,
            dropout=dropout,
        )

    else:
        raise ValueError(
            f"Unknown model: {name}. Choose from: "
            f"tempura, tgn, tgat, gcn, gat, graphsage"
        )
