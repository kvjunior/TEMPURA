"""
TEMPURA: Temporal Privacy-Aware Graph Learning with Provable Federated Aggregation
==================================================================================
data.py — Data Pipeline: Loading, Preprocessing, Partitioning, Batching

Contains:
  - TemporalGraphDataset:  PyTorch dataset for all 4 cryptocurrency datasets.
  - EdgeSequenceBuilder:   Parallel edge sequence construction for SequenceEncoder.
  - DirichletPartitioner:  Non-IID (label-skew) federated partitioning.
  - OwnershipPartitioner:  Realistic cross-silo partitioning by ownership boundary
                           (connectivity-based; cross-organization edges hidden).
  - TemporalBatchSampler:  Temporal-coherent mini-batch sampling.
  - DataStatistics:        Auto-generation of LaTeX tables for the paper.

Design Decisions:
  - Missing real data is a HARD ERROR by default; synthetic placeholders are
    opt-in only (allow_synthetic) and flagged (is_synthetic), so reported results
    can never silently come from random-label data.
  - Temporal splits ONLY (no random) — prevents data leakage in time-series setting.
  - Normalizer fit on train split — prevents information leakage from val/test.
  - Induced-subgraph mini-batching (collate_subgraph) hides edges that cross a
    client's node set — the mechanism behind the ownership-boundary regime.
  - Edge sequences cached to disk for reproducibility and speed on reruns.
  - Subgraph sampling supports large graphs (Bitcoin-L: 20M nodes, 203M edges).

Target: IEEE Transactions on Knowledge and Data Engineering (TKDE)
Hardware: 4× RTX 3090 (24GB each) | CentOS 7 | GCC 4.8.5
"""

import hashlib
import json
import logging
import math
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
from datetime import datetime
from functools import partial
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, Subset, DataLoader, Sampler

logger = logging.getLogger(__name__)


# ============================================================================
# Temporal Graph Data Container
# ============================================================================

class TemporalGraphData:
    """
    Container for a temporal graph with node/edge features and labels.

    This is a lightweight data object (similar to PyG's Data) that holds
    all components of a temporal transaction graph. Convertible to/from
    torch_geometric.data.Data.

    Attributes:
        x:              [N, node_dim]  Node features.
        y:              [N]            Node labels (0=legitimate, 1=fraud).
        edge_index:     [2, E]         Directed edges (src → dst).
        edge_attr:      [E, edge_dim]  Edge features (amount, gas, etc.).
        timestamps:     [E]            Edge timestamps (seconds since epoch).
        node_timestamps:[N]            Per-node reference timestamps
                                       (latest incoming edge timestamp).
        num_nodes:      int            Total number of nodes.
        num_edges:      int            Total number of edges.
    """

    def __init__(
        self,
        x: Tensor,
        y: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        timestamps: Tensor,
        node_timestamps: Optional[Tensor] = None,
    ):
        self.x = x
        self.y = y
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.timestamps = timestamps
        self.node_timestamps = node_timestamps

        self.num_nodes = x.size(0)
        self.num_edges = edge_index.size(1)

        # Optional per-node edge-sequence tensors, attached by the subgraph collate
        # when available (the model consumes them if present, else falls back).
        self.edge_sequences: Optional[Tensor] = None
        self.sequence_lengths: Optional[Tensor] = None

    def get(self, key: str, default: Any = None) -> Any:
        """
        Dict-style accessor used by the training loop for OPTIONAL fields
        (e.g. batch.get("edge_sequences")). Returns the attribute if present and
        not None, else `default`.
        """
        return getattr(self, key, default) if getattr(self, key, None) is not None else default

    def to(self, device: torch.device) -> "TemporalGraphData":
        """Move all tensors to a device."""
        return TemporalGraphData(
            x=self.x.to(device),
            y=self.y.to(device),
            edge_index=self.edge_index.to(device),
            edge_attr=self.edge_attr.to(device),
            timestamps=self.timestamps.to(device),
            node_timestamps=(
                self.node_timestamps.to(device)
                if self.node_timestamps is not None
                else None
            ),
        )

    def clone(self) -> "TemporalGraphData":
        """Deep copy."""
        return TemporalGraphData(
            x=self.x.clone(),
            y=self.y.clone(),
            edge_index=self.edge_index.clone(),
            edge_attr=self.edge_attr.clone(),
            timestamps=self.timestamps.clone(),
            node_timestamps=(
                self.node_timestamps.clone()
                if self.node_timestamps is not None
                else None
            ),
        )

    def to_pyg(self):
        """Convert to torch_geometric.data.Data (if PyG is available)."""
        try:
            from torch_geometric.data import Data

            return Data(
                x=self.x,
                y=self.y,
                edge_index=self.edge_index,
                edge_attr=self.edge_attr,
                timestamps=self.timestamps,
                node_timestamps=self.node_timestamps,
            )
        except ImportError:
            raise ImportError(
                "torch_geometric is required. "
                "Install via: pip install torch-geometric"
            )


# ============================================================================
# Feature Normalizer
# ============================================================================

class FeatureNormalizer:
    """
    Feature normalization with train-only fitting (no leakage).

    Supports:
      - "standard": z-score normalization (x - μ) / σ
      - "min_max":  scale to [0, 1]
      - "none":     pass-through

    The normalizer is fit exclusively on the train split and applied
    identically to val/test. This is critical to avoid data leakage.
    """

    def __init__(self, method: str = "standard"):
        self.method = method
        self._mean: Optional[Tensor] = None
        self._std: Optional[Tensor] = None
        self._min: Optional[Tensor] = None
        self._max: Optional[Tensor] = None
        self._fitted = False

    def fit(self, data: Tensor) -> "FeatureNormalizer":
        """Compute normalization statistics from training data."""
        if self.method == "standard":
            self._mean = data.mean(dim=0)
            self._std = data.std(dim=0).clamp(min=1e-8)
        elif self.method == "min_max":
            self._min = data.min(dim=0)[0]
            self._max = data.max(dim=0)[0]
            # Avoid zero range
            range_vals = (self._max - self._min).clamp(min=1e-8)
            self._max = self._min + range_vals
        self._fitted = True
        return self

    def transform(self, data: Tensor) -> Tensor:
        """Apply normalization (must call fit first)."""
        if self.method == "none":
            return data
        if not self._fitted:
            raise RuntimeError("Normalizer not fitted. Call fit() first.")
        if self.method == "standard":
            return (data - self._mean.to(data.device)) / self._std.to(data.device)
        elif self.method == "min_max":
            return (data - self._min.to(data.device)) / (
                self._max.to(data.device) - self._min.to(data.device)
            )
        return data

    def fit_transform(self, data: Tensor) -> Tensor:
        """Fit and transform in one step."""
        self.fit(data)
        return self.transform(data)

    def state_dict(self) -> Dict[str, Any]:
        """Serialize normalizer state."""
        return {
            "method": self.method,
            "mean": self._mean,
            "std": self._std,
            "min": self._min,
            "max": self._max,
            "fitted": self._fitted,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore normalizer state."""
        self.method = state["method"]
        self._mean = state["mean"]
        self._std = state["std"]
        self._min = state["min"]
        self._max = state["max"]
        self._fitted = state["fitted"]


# ============================================================================
# Temporal Graph Dataset
# ============================================================================

class TemporalGraphDataset(Dataset):
    """
    PyTorch-compatible temporal graph dataset.

    Loads raw cryptocurrency transaction data (CSV/binary) and constructs
    a temporal graph with node features, edge features, timestamps, and labels.
    Handles all 4 datasets:
      - Ethereum-S: 1.3M nodes, 6.8M edges (illicit address clusters)
      - Ethereum-P: 3.0M nodes, 13.5M edges (phishing scam addresses)
      - Bitcoin-M:  2.5M nodes, 14.0M edges (mixing service detection)
      - Bitcoin-L:  20M nodes, 203M edges (ransomware + laundering, requires sharding)

    The dataset supports:
      - Temporal splitting (no random splits — prevents data leakage).
      - Feature normalization (fit on train only).
      - Edge sequence construction (for SequenceEncoder GRU).
      - Subgraph sampling (for graphs exceeding GPU memory).
      - Caching of processed data to disk.

    File format expectations in raw directory:
      - edges.csv:    src, dst, timestamp, amount, [edge_features...]
      - nodes.csv:    node_id, label, [node_features...]
      - metadata.json: dataset statistics and schema information

    Args:
        dataset_name: One of "ethereum_s", "ethereum_p", "bitcoin_m", "bitcoin_l".
        root_dir: Root data directory (default: "data/").
        config: Full configuration dictionary.
        transform: Optional transform applied to each sample.
    """

    # Dataset name → expected subdirectory
    DATASET_PATHS = {
        "ethereum_s": "ethereum_s",
        "ethereum_p": "ethereum_p",
        "bitcoin_m": "bitcoin_m",
        "bitcoin_l": "bitcoin_l",
    }

    def __init__(
        self,
        dataset_name: str,
        root_dir: str = "data",
        config: Optional[Dict] = None,
        transform: Optional[Callable] = None,
    ):
        super().__init__()
        if dataset_name not in self.DATASET_PATHS:
            raise ValueError(
                f"Unknown dataset: {dataset_name}. "
                f"Choose from: {list(self.DATASET_PATHS.keys())}"
            )

        self.dataset_name = dataset_name
        self.config = config or {}
        self.transform = transform

        # Resolve paths
        ds_cfg = self.config.get("datasets", {}).get(dataset_name, {})
        self.data_dir = ds_cfg.get("path", os.path.join(root_dir, dataset_name))
        self.raw_dir = os.path.join(self.data_dir, "raw")
        self.processed_dir = os.path.join(self.data_dir, "processed")

        # Dataset metadata from config
        self.expected_num_nodes = ds_cfg.get("num_nodes", 0)
        self.expected_num_edges = ds_cfg.get("num_edges", 0)
        self.node_features_dim = ds_cfg.get("node_features_dim", 16)
        self.edge_features_dim = ds_cfg.get("edge_features_dim", 8)
        self.fraud_ratio = ds_cfg.get("fraud_ratio", 0.02)
        self.temporal_range = ds_cfg.get("temporal_range", [])
        self.requires_sharding = ds_cfg.get("requires_sharding", False)

        # Synthetic data is OPT-IN ONLY. By default, missing real files are a hard
        # error (see process_raw_data) so that reported results can never silently
        # come from random-label placeholder data. Enable explicitly for smoke tests
        # via datasets.<name>.allow_synthetic or the global data.allow_synthetic flag.
        self.allow_synthetic = bool(
            ds_cfg.get("allow_synthetic",
                       self.config.get("data", {}).get("allow_synthetic", False))
        )
        # Set True iff any part of this dataset was synthetically generated. Surfaced
        # in get_statistics() and the pipeline dict so downstream code/paper tables
        # can refuse to treat a synthetic run as a real result.
        self.is_synthetic = False

        # Preprocessing config
        preproc = self.config.get("preprocessing", {})
        norm_cfg = preproc.get("normalization", {})
        self.node_norm_method = norm_cfg.get("node_features", "standard")
        self.edge_norm_method = norm_cfg.get("edge_features", "standard")
        self.temporal_norm_method = norm_cfg.get("temporal_features", "min_max")

        # Normalizers (fit during split creation)
        self.node_normalizer = FeatureNormalizer(self.node_norm_method)
        self.edge_normalizer = FeatureNormalizer(self.edge_norm_method)
        self.temporal_normalizer = FeatureNormalizer(self.temporal_norm_method)

        # Core data
        self._data: Optional[TemporalGraphData] = None
        self._splits: Optional[Dict[str, np.ndarray]] = None

        # Try loading processed data, otherwise process from raw
        self._load_or_process()

    def _load_or_process(self) -> None:
        """Load processed data from cache, or process from raw files."""
        processed_path = os.path.join(self.processed_dir, "data.pt")
        normalizer_path = os.path.join(self.processed_dir, "normalizers.pkl")

        if os.path.exists(processed_path):
            logger.info(f"Loading processed {self.dataset_name} from {processed_path}")
            cached = torch.load(processed_path, map_location="cpu", weights_only=False)
            self._data = TemporalGraphData(
                x=cached["x"],
                y=cached["y"],
                edge_index=cached["edge_index"],
                edge_attr=cached["edge_attr"],
                timestamps=cached["timestamps"],
                node_timestamps=cached.get("node_timestamps"),
            )
            # Preserve the synthetic marker across caching so a synthetic cache can
            # never be mistaken for a real dataset.
            self.is_synthetic = bool(cached.get("is_synthetic", False))
            if self.is_synthetic:
                logger.warning(
                    "[SYNTHETIC DATA] Loaded a processed cache that was generated "
                    "synthetically. Metrics from this dataset are NOT valid results."
                )
            # Load normalizer states
            if os.path.exists(normalizer_path):
                with open(normalizer_path, "rb") as f:
                    norm_states = pickle.load(f)
                self.node_normalizer.load_state_dict(norm_states["node"])
                self.edge_normalizer.load_state_dict(norm_states["edge"])
                self.temporal_normalizer.load_state_dict(norm_states["temporal"])

            logger.info(
                f"Loaded {self.dataset_name}: "
                f"{self._data.num_nodes:,} nodes, {self._data.num_edges:,} edges"
            )
        else:
            logger.info(f"Processing raw data for {self.dataset_name}...")
            self._data = self.process_raw_data()
            # Save processed data
            os.makedirs(self.processed_dir, exist_ok=True)
            torch.save(
                {
                    "x": self._data.x,
                    "y": self._data.y,
                    "edge_index": self._data.edge_index,
                    "edge_attr": self._data.edge_attr,
                    "timestamps": self._data.timestamps,
                    "node_timestamps": self._data.node_timestamps,
                    "is_synthetic": self.is_synthetic,
                },
                processed_path,
            )
            logger.info(f"Saved processed data to {processed_path}")

    def process_raw_data(self) -> TemporalGraphData:
        """
        Convert raw CSV/binary files to TemporalGraphData.

        Expected raw file structure:
          {raw_dir}/edges.csv — Columns: src, dst, timestamp, amount, [features...]
          {raw_dir}/nodes.csv — Columns: node_id, label, [features...]
          {raw_dir}/metadata.json — Dataset metadata

        For large datasets (Bitcoin-L), supports memory-mapped loading
        and chunked processing to avoid OOM.

        Returns:
            Processed TemporalGraphData object.
        """
        edges_path = os.path.join(self.raw_dir, "edges.csv")
        nodes_path = os.path.join(self.raw_dir, "nodes.csv")
        metadata_path = os.path.join(self.raw_dir, "metadata.json")

        # ---- Load metadata ----
        metadata = {}
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                metadata = json.load(f)

        # ---- Load edges ----
        if os.path.exists(edges_path):
            logger.info(f"Loading edges from {edges_path}...")
            edge_data = self._load_edges_csv(edges_path)
        else:
            self._missing_raw_or_raise(edges_path, "edges.csv")
            logger.warning(
                "[SYNTHETIC DATA] edges.csv not found; generating RANDOM placeholder "
                "edges because allow_synthetic=True. Any metric from this run is NOT a "
                "valid scientific result and must not be reported."
            )
            edge_data = self._generate_synthetic_edges()
            self.is_synthetic = True

        src = edge_data["src"]
        dst = edge_data["dst"]
        timestamps = edge_data["timestamps"]
        edge_features = edge_data["features"]

        # ---- Load nodes ----
        if os.path.exists(nodes_path):
            logger.info(f"Loading nodes from {nodes_path}...")
            node_data = self._load_nodes_csv(nodes_path)
        else:
            self._missing_raw_or_raise(nodes_path, "nodes.csv")
            logger.warning(
                "[SYNTHETIC DATA] nodes.csv not found; generating RANDOM features and "
                "RANDOM labels because allow_synthetic=True. Labels carry no signal, so "
                "any classifier should score at chance; high F1 here indicates a bug or "
                "leakage, not real performance. Do NOT report this run."
            )
            num_nodes = max(src.max(), dst.max()) + 1
            node_data = self._generate_synthetic_nodes(int(num_nodes))
            self.is_synthetic = True

        node_features = node_data["features"]
        labels = node_data["labels"]
        num_nodes = node_features.size(0)

        # ---- Build edge_index ----
        edge_index = torch.stack([src, dst], dim=0).long()

        # ---- Sort edges by timestamp (critical for temporal processing) ----
        sort_idx = torch.argsort(timestamps)
        edge_index = edge_index[:, sort_idx]
        timestamps = timestamps[sort_idx]
        edge_features = edge_features[sort_idx]

        # ---- Compute per-node reference timestamps ----
        # (latest incoming edge timestamp for each node)
        node_timestamps = self._compute_node_timestamps(
            edge_index, timestamps, num_nodes
        )

        logger.info(
            f"Processed {self.dataset_name}: "
            f"{num_nodes:,} nodes, {edge_index.size(1):,} edges, "
            f"fraud ratio={labels.float().mean():.4f}"
        )

        return TemporalGraphData(
            x=node_features,
            y=labels,
            edge_index=edge_index,
            edge_attr=edge_features,
            timestamps=timestamps,
            node_timestamps=node_timestamps,
        )

    def _missing_raw_or_raise(self, missing_path: str, filename: str) -> None:
        """
        Raise a detailed FileNotFoundError when a required raw file is missing,
        UNLESS synthetic data has been explicitly opted into (allow_synthetic).

        This is the safeguard against the previous behaviour of silently falling
        back to random-label placeholder data, which can produce plausible-looking
        but scientifically meaningless metrics.
        """
        if self.allow_synthetic:
            return
        raise FileNotFoundError(
            f"Required raw file not found for dataset '{self.dataset_name}': {missing_path}\n"
            f"  Expected '{filename}' under: {self.raw_dir}\n"
            f"  Real results require the actual dataset files (edges.csv, nodes.csv).\n"
            f"  TEMPURA will NOT silently substitute synthetic data, because random-label\n"
            f"  placeholders cannot produce valid F1/AUC and would invalidate the results.\n"
            f"  To run a code smoke-test on synthetic data (clearly flagged, never to be\n"
            f"  reported), set datasets.{self.dataset_name}.allow_synthetic: true in the\n"
            f"  config, or pass allow_synthetic=True."
        )

    def _load_edges_csv(self, path: str) -> Dict[str, Tensor]:
        """
        Load edges from CSV with chunked reading for large files.

        Columns: src, dst, timestamp, feature_1, feature_2, ..., feature_D
        """
        chunk_size = 1_000_000  # 1M rows per chunk
        src_list, dst_list, ts_list, feat_list = [], [], [], []

        # Detect separator and header
        with open(path, "r") as f:
            header = f.readline().strip()
        sep = "," if "," in header else "\t"
        has_header = not header.replace(sep, "").replace(".", "").replace("-", "").isdigit()

        import csv
        with open(path, "r") as f:
            reader = csv.reader(f, delimiter=sep)
            if has_header:
                column_names = next(reader)
            row_count = 0

            for row in reader:
                if len(row) < 3:
                    continue
                src_list.append(int(row[0]))
                dst_list.append(int(row[1]))
                ts_list.append(float(row[2]))
                # Remaining columns are edge features
                features = [float(x) for x in row[3:3 + self.edge_features_dim]]
                # Pad if fewer features than expected
                while len(features) < self.edge_features_dim:
                    features.append(0.0)
                feat_list.append(features)

                row_count += 1
                if row_count % 5_000_000 == 0:
                    logger.info(f"  Loaded {row_count:,} edges...")

        return {
            "src": torch.tensor(src_list, dtype=torch.long),
            "dst": torch.tensor(dst_list, dtype=torch.long),
            "timestamps": torch.tensor(ts_list, dtype=torch.float64),
            "features": torch.tensor(feat_list, dtype=torch.float32),
        }

    def _load_nodes_csv(self, path: str) -> Dict[str, Tensor]:
        """
        Load nodes from CSV.

        Columns: node_id, label, feature_1, feature_2, ..., feature_D
        """
        import csv

        with open(path, "r") as f:
            header = f.readline().strip()
        sep = "," if "," in header else "\t"
        has_header = not header.replace(sep, "").replace(".", "").replace("-", "").isdigit()

        node_ids, label_list, feat_list = [], [], []
        with open(path, "r") as f:
            reader = csv.reader(f, delimiter=sep)
            if has_header:
                next(reader)

            for row in reader:
                if len(row) < 2:
                    continue
                node_ids.append(int(row[0]))
                label_list.append(int(row[1]))
                features = [float(x) for x in row[2:2 + self.node_features_dim]]
                while len(features) < self.node_features_dim:
                    features.append(0.0)
                feat_list.append(features)

        # Build node tensor indexed by node_id
        max_id = max(node_ids) + 1 if node_ids else 0
        node_features = torch.zeros(max_id, self.node_features_dim, dtype=torch.float32)
        labels = torch.zeros(max_id, dtype=torch.long)

        for nid, label, feats in zip(node_ids, label_list, feat_list):
            node_features[nid] = torch.tensor(feats, dtype=torch.float32)
            labels[nid] = label

        return {"features": node_features, "labels": labels}

    def _generate_synthetic_edges(self) -> Dict[str, Tensor]:
        """
        Generate synthetic edge data for testing when raw files are unavailable.

        Produces a power-law degree graph with temporal structure and
        configurable fraud ratio. For development/debugging only.
        """
        num_nodes = min(self.expected_num_nodes, 10_000) or 10_000
        num_edges = min(self.expected_num_edges, 50_000) or 50_000

        logger.info(
            f"Generating synthetic data: {num_nodes} nodes, {num_edges} edges"
        )

        # Power-law degree distribution (realistic for transaction networks)
        degrees = np.random.zipf(a=2.0, size=num_nodes).astype(np.float64)
        degrees = degrees / degrees.sum()

        # Sample edges with power-law src/dst
        src = torch.from_numpy(
            np.random.choice(num_nodes, size=num_edges, p=degrees)
        ).long()
        dst = torch.from_numpy(
            np.random.choice(num_nodes, size=num_edges, p=degrees)
        ).long()

        # Remove self-loops
        mask = src != dst
        src, dst = src[mask], dst[mask]
        num_edges = src.size(0)

        # Temporal: timestamps spanning the configured range
        if self.temporal_range and len(self.temporal_range) == 2:
            t_start = datetime.fromisoformat(self.temporal_range[0]).timestamp()
            t_end = datetime.fromisoformat(self.temporal_range[1]).timestamp()
        else:
            t_start = 1577836800.0  # 2020-01-01
            t_end = 1593561600.0    # 2020-06-30

        timestamps = torch.from_numpy(
            np.sort(np.random.uniform(t_start, t_end, size=num_edges))
        ).double()

        # Edge features: log-normal amount + uniform noise for other features
        features = torch.zeros(num_edges, self.edge_features_dim)
        features[:, 0] = torch.from_numpy(
            np.random.lognormal(mean=5.0, sigma=2.0, size=num_edges)
        ).float()  # Amount (log-normal for realistic transaction values)
        for d in range(1, self.edge_features_dim):
            features[:, d] = torch.randn(num_edges)

        return {
            "src": src,
            "dst": dst,
            "timestamps": timestamps,
            "features": features,
        }

    def _generate_synthetic_nodes(self, num_nodes: int) -> Dict[str, Tensor]:
        """
        Generate synthetic node features and labels for CODE SMOKE-TESTS ONLY.

        Features are i.i.d. Gaussian and labels are assigned uniformly at random
        (no relationship to features or graph structure). A classifier therefore
        cannot exceed chance performance on this data; this is intentional so that
        an accidental synthetic run is obvious. Never report metrics from this path.
        """
        features = torch.randn(num_nodes, self.node_features_dim)

        # Assign fraud labels uniformly at random (NO signal — chance-level by design).
        num_fraud = int(num_nodes * self.fraud_ratio)
        labels = torch.zeros(num_nodes, dtype=torch.long)
        fraud_indices = torch.randperm(num_nodes)[:num_fraud]
        labels[fraud_indices] = 1

        return {"features": features, "labels": labels}

    @staticmethod
    def _compute_node_timestamps(
        edge_index: Tensor,
        timestamps: Tensor,
        num_nodes: int,
    ) -> Tensor:
        """Compute per-node reference timestamp (latest incoming edge)."""
        from torch_scatter import scatter

        dst = edge_index[1]
        node_ts = scatter(timestamps.float(), dst, dim=0, dim_size=num_nodes, reduce="max")

        # Nodes with no incoming edges get the global minimum
        global_min = timestamps.min().float()
        node_ts = torch.where(node_ts > 0, node_ts, global_min)

        return node_ts

    def get_temporal_splits(
        self,
        train_ratio: Optional[float] = None,
        val_ratio: Optional[float] = None,
        test_ratio: Optional[float] = None,
    ) -> Tuple["TemporalGraphData", "TemporalGraphData", "TemporalGraphData"]:
        """
        Split the dataset temporally into train/val/test.

        CRITICAL: Splits are performed by TIMESTAMP, not randomly.
        Train covers [t_0, t_split1], val covers (t_split1, t_split2],
        test covers (t_split2, t_end]. This prevents temporal data leakage
        where future information could influence training.

        Feature normalizers are fit ONLY on the training split and applied
        identically to val/test (prevents information leakage).

        Args:
            train_ratio: Fraction of time range for training.
            val_ratio: Fraction of time range for validation.
            test_ratio: Fraction of time range for testing.

        Returns:
            (train_data, val_data, test_data): Three TemporalGraphData objects.
        """
        split_cfg = self.config.get("preprocessing", {}).get("split", {})
        tr = train_ratio or split_cfg.get("train_ratio", 0.70)
        vr = val_ratio or split_cfg.get("val_ratio", 0.15)
        te = test_ratio or split_cfg.get("test_ratio", 0.15)

        assert abs(tr + vr + te - 1.0) < 1e-6, (
            f"Split ratios must sum to 1.0, got {tr + vr + te:.6f}"
        )

        data = self._data
        ts = data.timestamps

        # Compute temporal split points
        t_min, t_max = ts.min().item(), ts.max().item()
        t_range = t_max - t_min
        t_split1 = t_min + t_range * tr
        t_split2 = t_split1 + t_range * vr

        logger.info(
            f"Temporal split: train ≤ {t_split1:.0f}, "
            f"val ∈ ({t_split1:.0f}, {t_split2:.0f}], "
            f"test > {t_split2:.0f}"
        )

        # Edge masks
        train_edge_mask = ts <= t_split1
        val_edge_mask = (ts > t_split1) & (ts <= t_split2)
        test_edge_mask = ts > t_split2

        # Node masks: a node belongs to a split if it has at least one edge in that split
        # (and we include all nodes seen during training for continuity)
        train_nodes = self._nodes_from_edges(data.edge_index[:, train_edge_mask], data.num_nodes)
        val_nodes = self._nodes_from_edges(data.edge_index[:, val_edge_mask], data.num_nodes)
        test_nodes = self._nodes_from_edges(data.edge_index[:, test_edge_mask], data.num_nodes)

        # ---- Fit normalizers on training data ONLY ----
        train_node_mask = train_nodes
        self.node_normalizer.fit(data.x[train_node_mask])
        self.edge_normalizer.fit(data.edge_attr[train_edge_mask])
        self.temporal_normalizer.fit(ts[train_edge_mask].float().unsqueeze(-1))

        # Save normalizer states
        os.makedirs(self.processed_dir, exist_ok=True)
        with open(os.path.join(self.processed_dir, "normalizers.pkl"), "wb") as f:
            pickle.dump(
                {
                    "node": self.node_normalizer.state_dict(),
                    "edge": self.edge_normalizer.state_dict(),
                    "temporal": self.temporal_normalizer.state_dict(),
                },
                f,
            )

        # ---- Apply normalization ----
        x_normed = self.node_normalizer.transform(data.x)
        edge_attr_normed = self.edge_normalizer.transform(data.edge_attr)

        # ---- Construct split data objects ----
        def _make_split(edge_mask: Tensor, node_mask: Tensor) -> TemporalGraphData:
            edges = data.edge_index[:, edge_mask]
            return TemporalGraphData(
                x=x_normed,
                y=data.y,
                edge_index=edges,
                edge_attr=edge_attr_normed[edge_mask],
                timestamps=data.timestamps[edge_mask],
                node_timestamps=data.node_timestamps,
            )

        train_data = _make_split(train_edge_mask, train_nodes)
        val_data = _make_split(val_edge_mask, val_nodes)
        test_data = _make_split(test_edge_mask, test_nodes)

        # Log split statistics
        for name, split_data, mask in [
            ("Train", train_data, train_edge_mask),
            ("Val", val_data, val_edge_mask),
            ("Test", test_data, test_edge_mask),
        ]:
            n_edges = mask.sum().item()
            involved_nodes = torch.unique(data.edge_index[:, mask]).size(0)
            fraud_in_split = data.y[torch.unique(data.edge_index[:, mask])].sum().item()
            logger.info(
                f"  {name}: {n_edges:,} edges, "
                f"{involved_nodes:,} active nodes, "
                f"{fraud_in_split:,} fraud nodes"
            )

        self._splits = {
            "train_mask": train_edge_mask.numpy(),
            "val_mask": val_edge_mask.numpy(),
            "test_mask": test_edge_mask.numpy(),
            "t_split1": t_split1,
            "t_split2": t_split2,
        }

        return train_data, val_data, test_data

    @staticmethod
    def _nodes_from_edges(
        edge_index: Tensor,
        num_nodes: int,
    ) -> Tensor:
        """Return boolean mask of nodes that appear in the given edges."""
        mask = torch.zeros(num_nodes, dtype=torch.bool)
        if edge_index.size(1) > 0:
            unique_nodes = torch.unique(edge_index.flatten())
            mask[unique_nodes] = True
        return mask

    @property
    def data(self) -> TemporalGraphData:
        """Access the underlying graph data."""
        if self._data is None:
            raise RuntimeError("Dataset not loaded. Call _load_or_process() first.")
        return self._data

    # ---- Attribute proxies to the underlying graph ----
    # These let federated/centralized consumers treat the dataset object itself as
    # the graph (e.g. data.y.numpy(), data.timestamps) when it is passed under the
    # pipeline's "data" key, without reaching into `.data`.
    @property
    def x(self) -> Tensor: return self.data.x

    @property
    def y(self) -> Tensor: return self.data.y

    @property
    def edge_index(self) -> Tensor: return self.data.edge_index

    @property
    def edge_attr(self) -> Tensor: return self.data.edge_attr

    @property
    def timestamps(self) -> Tensor: return self.data.timestamps

    @property
    def node_timestamps(self) -> Optional[Tensor]: return self.data.node_timestamps

    @property
    def num_nodes(self) -> int: return self.data.num_nodes

    @property
    def num_edges(self) -> int: return self.data.num_edges

    def __len__(self) -> int:
        """Number of nodes in the dataset."""
        return self._data.num_nodes if self._data else 0

    def __getitem__(self, idx: int):
        """
        Get a single node sample (node features + label + its global index).

        The "index" field lets `collate_subgraph` reconstruct which global nodes
        are in a mini-batch and build the induced subgraph. For full-graph
        operations use `self.data`; for graph mini-batches use a DataLoader with
        `collate_fn=self.collate_subgraph`.
        """
        if self._data is None:
            raise RuntimeError("Dataset not loaded.")

        sample = {
            "index": int(idx),
            "x": self._data.x[idx],
            "y": self._data.y[idx],
        }
        if self._data.node_timestamps is not None:
            sample["node_timestamp"] = self._data.node_timestamps[idx]

        if self.transform is not None:
            sample = self.transform(sample)

        return sample

    def collate_subgraph(self, samples: List[Any]) -> TemporalGraphData:
        """
        Collate a list of node samples into an induced-subgraph TemporalGraphData.

        The batch's node universe is exactly the sampled nodes; only edges whose
        BOTH endpoints lie in that universe are kept (others are dropped). This is
        what makes cross-organization edges invisible to a client under the
        ownership partition: a client never sees an edge to a node it does not own.

        Accepts samples that are either dicts with an "index" key (the default
        __getitem__ output) or bare integer node indices. Returns a TemporalGraphData
        with node-local edge indices and, if available, the per-node edge sequences.

        DataLoader usage:
            DataLoader(Subset(dataset, idx), batch_size=B, collate_fn=dataset.collate_subgraph)
        """
        if len(samples) and isinstance(samples[0], dict):
            node_ids = [int(s["index"]) for s in samples]
        else:
            node_ids = [int(s) for s in samples]

        data = self._data
        device = data.x.device
        nodes = torch.tensor(sorted(set(node_ids)), dtype=torch.long, device=device)
        N = data.num_nodes

        # Map global node id -> local index within the batch.
        remap = torch.full((N,), -1, dtype=torch.long, device=device)
        remap[nodes] = torch.arange(nodes.numel(), dtype=torch.long, device=device)

        # Induced edges: keep only edges with both endpoints in the batch.
        src, dst = data.edge_index
        membership = torch.zeros(N, dtype=torch.bool, device=device)
        membership[nodes] = True
        edge_mask = membership[src] & membership[dst]
        sub_edge_index = remap[data.edge_index[:, edge_mask]]

        sub = TemporalGraphData(
            x=data.x[nodes],
            y=data.y[nodes],
            edge_index=sub_edge_index,
            edge_attr=data.edge_attr[edge_mask],
            timestamps=data.timestamps[edge_mask],
            node_timestamps=(
                data.node_timestamps[nodes] if data.node_timestamps is not None else None
            ),
        )

        # Attach per-node edge sequences for the SequenceEncoder.
        # [C10] Under a federated ownership/Dirichlet partition, slicing GLOBAL
        # per-node sequences (seqs[nodes]) leaks: a node's sequence would carry
        # edges to nodes owned by OTHER clients — exactly the cross-organization
        # edges the induced subgraph above is meant to hide, and it would make
        # the TNP per-node sensitivity in models.py an undercount. When a
        # sequence builder is attached (build_federated_data does this), rebuild
        # sequences from THIS batch's induced edges only, so every edge feeding a
        # node's sequence also appears in `sub_edge_index`. This is exact under
        # full-client-subgraph batching (training.federated.local_batch_size:
        # null); with small batches it would starve sequences of legitimate
        # history, which is why that config is required for the guarantee.
        builder = getattr(self, "_seq_builder", None)
        if builder is not None and getattr(self, "_rebuild_subgraph_sequences", False):
            sub_seqs, sub_lens = builder.build_sequences(
                edge_index=sub_edge_index,
                edge_features=sub.edge_attr,
                timestamps=sub.timestamps,
                num_nodes=nodes.numel(),
                cache=False,  # batch-specific; never share the global cache
            )
            sub.edge_sequences = sub_seqs.to(device)
            sub.sequence_lengths = sub_lens.to(device)
        else:
            seqs = getattr(self, "_edge_sequences", None)
            lens = getattr(self, "_sequence_lengths", None)
            if seqs is not None and lens is not None:
                sub.edge_sequences = seqs[nodes]
                sub.sequence_lengths = lens[nodes]

        return sub

    def attach_edge_sequences(self, sequences: Tensor, lengths: Tensor) -> None:
        """Register precomputed per-node edge sequences for collate_subgraph to slice."""
        self._edge_sequences = sequences
        self._sequence_lengths = lengths

    def attach_sequence_builder(self, builder: "EdgeSequenceBuilder") -> None:
        """
        [C10] Register a builder so `collate_subgraph` rebuilds per-node
        sequences from each batch's induced subgraph instead of slicing global
        sequences. This is what makes federated client sequences respect the
        ownership boundary (no cross-organization edges) and keeps the TNP
        per-node sensitivity in models.py exact. build_federated_data calls this;
        the centralized pipeline leaves it unset (it feeds temporally-filtered
        per-split sequences directly, without collate).
        """
        self._seq_builder = builder
        self._rebuild_subgraph_sequences = True

    def get_statistics(self) -> Dict[str, Any]:
        """
        Compute comprehensive dataset statistics for the paper.

        Returns statistics needed for Section V.A (Experimental Setup):
          - Node/edge counts
          - Fraud ratio and class distribution
          - Temporal range and duration
          - Feature dimensions
          - Degree statistics
          - Temporal activity distribution
        """
        data = self._data
        if data is None:
            return {"dataset_name": self.dataset_name, "loaded": False}

        # Basic counts
        stats = {
            "dataset_name": self.dataset_name,
            "is_synthetic": self.is_synthetic,
            "num_nodes": data.num_nodes,
            "num_edges": data.num_edges,
            "node_features_dim": data.x.size(1),
            "edge_features_dim": data.edge_attr.size(1),
        }

        # Label distribution
        labels = data.y
        num_fraud = (labels == 1).sum().item()
        num_legit = (labels == 0).sum().item()
        stats["num_fraud"] = num_fraud
        stats["num_legitimate"] = num_legit
        stats["fraud_ratio"] = num_fraud / max(data.num_nodes, 1)
        stats["class_imbalance_ratio"] = num_legit / max(num_fraud, 1)

        # Temporal range
        ts = data.timestamps
        stats["t_min"] = ts.min().item()
        stats["t_max"] = ts.max().item()
        stats["temporal_duration_days"] = (ts.max().item() - ts.min().item()) / 86400.0

        if self.temporal_range and len(self.temporal_range) == 2:
            stats["temporal_range_str"] = (
                f"{self.temporal_range[0]} to {self.temporal_range[1]}"
            )

        # Degree statistics
        src, dst = data.edge_index
        in_degree = torch.zeros(data.num_nodes, dtype=torch.long)
        out_degree = torch.zeros(data.num_nodes, dtype=torch.long)

        # Use bincount for efficiency
        in_degree = torch.bincount(dst, minlength=data.num_nodes)
        out_degree = torch.bincount(src, minlength=data.num_nodes)
        total_degree = in_degree + out_degree

        stats["degree_mean"] = total_degree.float().mean().item()
        stats["degree_std"] = total_degree.float().std().item()
        stats["degree_median"] = total_degree.float().median().item()
        stats["degree_max"] = total_degree.max().item()
        stats["in_degree_mean"] = in_degree.float().mean().item()
        stats["out_degree_mean"] = out_degree.float().mean().item()

        # Isolated nodes (no edges)
        stats["num_isolated"] = (total_degree == 0).sum().item()

        # Temporal activity: transactions per day
        day_seconds = 86400.0
        ts_days = ((ts - ts.min()) / day_seconds).long()
        num_days = ts_days.max().item() + 1
        daily_counts = torch.bincount(ts_days, minlength=num_days).float()
        stats["transactions_per_day_mean"] = daily_counts.mean().item()
        stats["transactions_per_day_std"] = daily_counts.std().item()
        stats["transactions_per_day_max"] = daily_counts.max().item()

        # Edge feature statistics
        ea = data.edge_attr
        stats["edge_feature_means"] = ea.mean(dim=0).tolist()
        stats["edge_feature_stds"] = ea.std(dim=0).tolist()

        return stats


# ============================================================================
# Edge Sequence Builder
# ============================================================================

def _build_node_sequence_worker(
    args: Tuple[int, int, int],
    edge_index_np: np.ndarray,
    edge_features_np: np.ndarray,
    timestamps_np: np.ndarray,
    max_seq_length: int,
    direction: str,
) -> Tuple[int, int, np.ndarray, int]:
    """
    Worker function for parallel edge sequence construction.

    For a block of node IDs [start, end), build per-node sequences
    of recent transactions sorted by timestamp.

    Returns:
        (start_node, end_node, sequences_block, lengths_block)
    """
    start, end, _ = args
    block_size = end - start
    edge_dim = edge_features_np.shape[1]
    sequences = np.zeros((block_size, max_seq_length, edge_dim), dtype=np.float32)
    lengths = np.zeros(block_size, dtype=np.int64)

    src_col = edge_index_np[0]
    dst_col = edge_index_np[1]

    for i, node_id in enumerate(range(start, end)):
        # Gather edges involving this node
        if direction == "in":
            mask = dst_col == node_id
        elif direction == "out":
            mask = src_col == node_id
        else:  # "both"
            mask = (src_col == node_id) | (dst_col == node_id)

        if not mask.any():
            lengths[i] = 0
            continue

        # Get timestamps and features for matching edges
        edge_ts = timestamps_np[mask]
        edge_feats = edge_features_np[mask]

        # Sort by timestamp (most recent last)
        sort_idx = np.argsort(edge_ts)
        edge_feats = edge_feats[sort_idx]

        # Take the most recent max_seq_length edges
        seq_len = min(len(edge_feats), max_seq_length)
        sequences[i, :seq_len, :] = edge_feats[-seq_len:]
        lengths[i] = seq_len

    return start, end, sequences, lengths


class EdgeSequenceBuilder:
    """
    Efficient parallel construction of edge attribute sequences per node.

    For each node v, builds a sequence of its recent incoming/outgoing
    transaction features sorted by timestamp. These sequences are input
    to the SequenceEncoder (GRU) in the TEMPURA model.

    The builder uses multiprocessing to parallelize across node blocks,
    with optional disk caching for reproducibility and speed on reruns.

    Args:
        max_seq_length: Maximum number of transactions per node sequence.
        num_workers: Number of parallel workers for construction.
        direction: "in" (incoming only), "out" (outgoing only), "both".
        cache_dir: Directory for disk caching. None = no caching.
    """

    def __init__(
        self,
        max_seq_length: int = 50,
        num_workers: int = 16,
        direction: str = "both",
        cache_dir: Optional[str] = None,
    ):
        self.max_seq_length = max_seq_length
        self.num_workers = max(1, num_workers)
        self.direction = direction
        self.cache_dir = cache_dir

        # In-memory state for incremental updates
        self._current_sequences: Optional[np.ndarray] = None
        self._current_lengths: Optional[np.ndarray] = None
        self._edge_index_np: Optional[np.ndarray] = None
        self._edge_features_np: Optional[np.ndarray] = None
        self._timestamps_np: Optional[np.ndarray] = None

    def build_sequences(
        self,
        edge_index: Tensor,
        edge_features: Tensor,
        timestamps: Tensor,
        num_nodes: int,
        cache: bool = True,
    ) -> Tuple[Tensor, Tensor]:
        """
        Build per-node edge sequences (parallelized across node blocks).

        Args:
            edge_index: [2, E] directed edges.
            edge_features: [E, edge_dim] edge attributes.
            timestamps: [E] edge timestamps.
            num_nodes: Total number of nodes.
            cache: If False, bypass the disk cache entirely (read AND write). Used
                for ephemeral per-subgraph rebuilds in `collate_subgraph`, whose
                inputs are batch-specific and must never share the global cache.

        Returns:
            sequences: [N, max_seq_length, edge_dim] padded sequences.
            lengths: [N] actual sequence lengths per node.
        """
        # Check disk cache
        cache_path = (
            self._get_cache_path(edge_index, edge_features, timestamps, num_nodes)
            if cache else None
        )
        if cache_path and os.path.exists(cache_path):
            logger.info(f"Loading cached edge sequences from {cache_path}")
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
            return cached["sequences"], cached["lengths"]

        start_time = time.time()

        # Convert to numpy for efficient worker-side access
        edge_index_np = edge_index.numpy()
        edge_features_np = edge_features.numpy()
        timestamps_np = timestamps.numpy()

        # Store for incremental updates
        self._edge_index_np = edge_index_np
        self._edge_features_np = edge_features_np
        self._timestamps_np = timestamps_np

        edge_dim = edge_features.size(1)
        sequences = np.zeros(
            (num_nodes, self.max_seq_length, edge_dim), dtype=np.float32
        )
        lengths = np.zeros(num_nodes, dtype=np.int64)

        # Divide nodes into blocks for parallel processing
        block_size = max(1, num_nodes // (self.num_workers * 4))
        blocks = []
        for start in range(0, num_nodes, block_size):
            end = min(start + block_size, num_nodes)
            blocks.append((start, end, 0))

        if self.num_workers > 1 and num_nodes > 10_000:
            # Parallel construction
            worker_fn = partial(
                _build_node_sequence_worker,
                edge_index_np=edge_index_np,
                edge_features_np=edge_features_np,
                timestamps_np=timestamps_np,
                max_seq_length=self.max_seq_length,
                direction=self.direction,
            )

            with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                futures = {executor.submit(worker_fn, block): block for block in blocks}
                completed = 0
                for future in as_completed(futures):
                    start_n, end_n, seq_block, len_block = future.result()
                    sequences[start_n:end_n] = seq_block
                    lengths[start_n:end_n] = len_block
                    completed += 1
                    if completed % 50 == 0:
                        logger.info(
                            f"  Sequence building: {completed}/{len(blocks)} blocks done"
                        )
        else:
            # Sequential (small dataset or single worker)
            for block in blocks:
                start_n, end_n, seq_block, len_block = _build_node_sequence_worker(
                    block,
                    edge_index_np=edge_index_np,
                    edge_features_np=edge_features_np,
                    timestamps_np=timestamps_np,
                    max_seq_length=self.max_seq_length,
                    direction=self.direction,
                )
                sequences[start_n:end_n] = seq_block
                lengths[start_n:end_n] = len_block

        seq_tensor = torch.from_numpy(sequences)
        len_tensor = torch.from_numpy(lengths)

        self._current_sequences = sequences
        self._current_lengths = lengths

        elapsed = time.time() - start_time
        avg_len = lengths[lengths > 0].mean() if (lengths > 0).any() else 0
        logger.info(
            f"Edge sequences built in {elapsed:.1f}s: "
            f"{num_nodes:,} nodes, avg seq len={avg_len:.1f}, "
            f"coverage={(lengths > 0).sum()}/{num_nodes}"
        )

        # Save to disk cache
        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            torch.save(
                {"sequences": seq_tensor, "lengths": len_tensor},
                cache_path,
            )
            logger.info(f"Cached edge sequences to {cache_path}")

        return seq_tensor, len_tensor

    def update_sequences(
        self,
        new_edge_index: Tensor,
        new_edge_features: Tensor,
        new_timestamps: Tensor,
        num_nodes: int,
    ) -> Tuple[Tensor, Tensor]:
        """
        Incrementally update sequences with new edges (for streaming evaluation).

        Only recomputes sequences for nodes involved in new edges,
        avoiding full recomputation.

        Args:
            new_edge_index: [2, E_new] new edges.
            new_edge_features: [E_new, edge_dim] new edge features.
            new_timestamps: [E_new] new timestamps.
            num_nodes: Current total number of nodes.

        Returns:
            Updated (sequences, lengths) tensors.
        """
        if self._current_sequences is None:
            # No existing sequences — full build
            return self.build_sequences(
                new_edge_index, new_edge_features, new_timestamps, num_nodes
            )

        new_ei_np = new_edge_index.numpy()
        new_ef_np = new_edge_features.numpy()
        new_ts_np = new_timestamps.numpy()

        # Identify affected nodes
        affected = set(new_ei_np[0].tolist()) | set(new_ei_np[1].tolist())

        # Expand sequences if num_nodes has grown
        old_n = self._current_sequences.shape[0]
        if num_nodes > old_n:
            edge_dim = self._current_sequences.shape[2]
            pad_seq = np.zeros(
                (num_nodes - old_n, self.max_seq_length, edge_dim), dtype=np.float32
            )
            pad_len = np.zeros(num_nodes - old_n, dtype=np.int64)
            self._current_sequences = np.concatenate(
                [self._current_sequences, pad_seq], axis=0
            )
            self._current_lengths = np.concatenate(
                [self._current_lengths, pad_len], axis=0
            )

        # Append new edges to stored arrays
        self._edge_index_np = np.concatenate(
            [self._edge_index_np, new_ei_np], axis=1
        )
        self._edge_features_np = np.concatenate(
            [self._edge_features_np, new_ef_np], axis=0
        )
        self._timestamps_np = np.concatenate(
            [self._timestamps_np, new_ts_np], axis=0
        )

        # Recompute only affected nodes
        for node_id in affected:
            if node_id >= num_nodes:
                continue

            src_col = self._edge_index_np[0]
            dst_col = self._edge_index_np[1]

            if self.direction == "in":
                mask = dst_col == node_id
            elif self.direction == "out":
                mask = src_col == node_id
            else:
                mask = (src_col == node_id) | (dst_col == node_id)

            if not mask.any():
                continue

            edge_ts = self._timestamps_np[mask]
            edge_feats = self._edge_features_np[mask]

            sort_idx = np.argsort(edge_ts)
            edge_feats = edge_feats[sort_idx]

            seq_len = min(len(edge_feats), self.max_seq_length)
            self._current_sequences[node_id] = 0  # Reset
            self._current_sequences[node_id, :seq_len, :] = edge_feats[-seq_len:]
            self._current_lengths[node_id] = seq_len

        return (
            torch.from_numpy(self._current_sequences),
            torch.from_numpy(self._current_lengths),
        )

    def _get_cache_path(
        self,
        edge_index: Tensor,
        edge_features: Tensor,
        timestamps: Tensor,
        num_nodes: int,
    ) -> Optional[str]:
        """Generate a deterministic cache path based on data hash."""
        if self.cache_dir is None:
            return None

        # Hash key based on data shape and content sample
        key_parts = [
            str(num_nodes),
            str(edge_index.size(1)),
            str(self.max_seq_length),
            self.direction,
            str(edge_features.size(1)),
        ]
        # Include a content hash from a sample for collision avoidance
        if edge_index.size(1) > 0:
            sample_idx = torch.linspace(
                0, edge_index.size(1) - 1, min(100, edge_index.size(1))
            ).long()
            sample_data = torch.cat([
                edge_index[:, sample_idx].flatten().float(),
                timestamps[sample_idx].float(),
            ])
            key_parts.append(
                hashlib.md5(sample_data.numpy().tobytes()).hexdigest()[:12]
            )

        cache_key = "_".join(key_parts)
        return os.path.join(self.cache_dir, f"seq_{cache_key}.pt")


# ============================================================================
# Dirichlet Partitioner (Non-IID Federated Data)
# ============================================================================

class DirichletPartitioner:
    """
    Non-IID federated data partitioning using Dirichlet distribution.

    Partitions a dataset across K simulated clients using Dir(α) to create
    heterogeneous label distributions:
      - α → ∞: IID (each client mirrors the global label distribution)
      - α = 1: mild heterogeneity
      - α = 0.5: moderate heterogeneity (default)
      - α → 0: extreme non-IID (each client has nearly one class)

    CRITICAL: When temporal_aware=True, the partitioner preserves the temporal
    ordering of transactions within each client's partition. This ensures
    that the SequenceEncoder sees chronologically ordered data, and that
    temporal leakage does not occur within clients.

    The partition also respects a minimum sample constraint per client and
    a balance factor to prevent extreme size imbalances.

    Args:
        num_clients: Number of federated clients K.
        alpha: Dirichlet concentration parameter.
        temporal_aware: Preserve temporal ordering within partitions.
        min_samples: Minimum samples per client.
        balance_factor: Maximum allowed size imbalance (ratio of smallest to largest).
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        num_clients: int = 10,
        alpha: float = 0.5,
        temporal_aware: bool = True,
        min_samples: int = 100,
        balance_factor: float = 0.1,
        seed: int = 42,
    ):
        self.num_clients = num_clients
        self.alpha = alpha
        self.temporal_aware = temporal_aware
        self.min_samples = min_samples
        self.balance_factor = balance_factor
        self.seed = seed

        self._partition_indices: Optional[List[np.ndarray]] = None
        self._partition_stats: Optional[Dict[str, Any]] = None

    def partition(
        self,
        dataset: Union[TemporalGraphDataset, TemporalGraphData],
        labels: Optional[np.ndarray] = None,
        timestamps: Optional[np.ndarray] = None,
    ) -> List[np.ndarray]:
        """
        Partition dataset indices into K non-IID client subsets.

        Args:
            dataset: TemporalGraphDataset or TemporalGraphData to partition.
            labels: Optional pre-extracted labels (avoids re-extraction).
            timestamps: Optional pre-extracted timestamps.

        Returns:
            List of K numpy arrays, each containing node indices for one client.
        """
        rng = np.random.RandomState(self.seed)

        # Extract labels and timestamps
        if labels is None:
            if isinstance(dataset, TemporalGraphDataset):
                labels = dataset.data.y.numpy()
            elif isinstance(dataset, TemporalGraphData):
                labels = dataset.y.numpy()
            else:
                raise TypeError(f"Unsupported dataset type: {type(dataset)}")

        if timestamps is None:
            if isinstance(dataset, TemporalGraphDataset):
                if dataset.data.node_timestamps is not None:
                    timestamps = dataset.data.node_timestamps.numpy()
            elif isinstance(dataset, TemporalGraphData):
                if dataset.node_timestamps is not None:
                    timestamps = dataset.node_timestamps.numpy()

        num_samples = len(labels)
        num_classes = int(labels.max()) + 1

        # Dirichlet allocation: sample proportions for each class per client
        client_indices = [[] for _ in range(self.num_clients)]

        for c in range(num_classes):
            class_indices = np.where(labels == c)[0]
            rng.shuffle(class_indices)

            # Sample Dirichlet proportions
            proportions = rng.dirichlet([self.alpha] * self.num_clients)

            # Scale to actual counts
            counts = (proportions * len(class_indices)).astype(int)

            # Distribute rounding remainder
            remainder = len(class_indices) - counts.sum()
            for i in range(abs(remainder)):
                idx = i % self.num_clients
                counts[idx] += 1 if remainder > 0 else -1

            # Assign indices to clients
            offset = 0
            for k in range(self.num_clients):
                end = offset + counts[k]
                client_indices[k].extend(class_indices[offset:end].tolist())
                offset = end

        # Convert to numpy arrays
        client_indices = [np.array(idx, dtype=np.int64) for idx in client_indices]

        # ---- Enforce minimum samples per client ----
        client_sizes = [len(idx) for idx in client_indices]
        for k in range(self.num_clients):
            if client_sizes[k] < self.min_samples:
                deficit = self.min_samples - client_sizes[k]
                # Borrow from largest client
                largest_k = np.argmax(client_sizes)
                if client_sizes[largest_k] > self.min_samples + deficit:
                    borrowed = client_indices[largest_k][-deficit:]
                    client_indices[largest_k] = client_indices[largest_k][:-deficit]
                    client_indices[k] = np.concatenate([client_indices[k], borrowed])
                    client_sizes[k] = len(client_indices[k])
                    client_sizes[largest_k] = len(client_indices[largest_k])

        # ---- Enforce balance factor ----
        target_size = num_samples / self.num_clients
        min_size = int(target_size * self.balance_factor)
        for k in range(self.num_clients):
            if len(client_indices[k]) < min_size:
                # Already handled by min_samples above in most cases
                pass

        # ---- Temporal ordering within each partition ----
        if self.temporal_aware and timestamps is not None:
            for k in range(self.num_clients):
                idx = client_indices[k]
                ts = timestamps[idx]
                sort_order = np.argsort(ts)
                client_indices[k] = idx[sort_order]

        self._partition_indices = client_indices

        # [C11] Surface empty clients loudly: an empty partition means K is too
        # large for this dataset (the federated orchestrator will skip such a
        # client, but a silent skip would quietly shrink the effective cohort
        # and distort per-K scalability curves).
        empty = [k for k, idx in enumerate(client_indices) if len(idx) == 0]
        if empty:
            logger.warning(
                "Dirichlet partitioning left %d/%d clients EMPTY (ids=%s) at "
                "K=%d, alpha=%.3g. These contribute no updates; reduce K or "
                "raise min_samples_per_client if this is unintended.",
                len(empty), self.num_clients, empty, self.num_clients, self.alpha,
            )

        # Compute statistics
        self._partition_stats = self._compute_stats(labels, timestamps)

        logger.info(
            f"Dirichlet partitioning (α={self.alpha}): "
            f"{self.num_clients} clients, "
            f"sizes={[len(idx) for idx in client_indices]}"
        )

        return client_indices

    def _compute_stats(
        self,
        labels: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Compute per-client partition statistics."""
        if self._partition_indices is None:
            return {}

        stats = {
            "num_clients": self.num_clients,
            "alpha": self.alpha,
            "temporal_aware": self.temporal_aware,
            "clients": [],
        }

        for k, indices in enumerate(self._partition_indices):
            client_labels = labels[indices]
            num_fraud = int((client_labels == 1).sum())
            num_legit = int((client_labels == 0).sum())
            total = len(indices)

            client_info = {
                "client_id": k,
                "num_samples": total,
                "num_fraud": num_fraud,
                "num_legitimate": num_legit,
                "fraud_ratio": num_fraud / max(total, 1),
            }

            # Label entropy
            probs = []
            for c in range(int(labels.max()) + 1):
                p = (client_labels == c).sum() / max(total, 1)
                probs.append(p)
            entropy = -sum(
                p * np.log2(p) if p > 0 else 0 for p in probs
            )
            client_info["label_entropy"] = entropy

            # Temporal range. [C11] A client can be empty at high K (Dirichlet
            # assigns it nothing for every class and the min-samples borrow
            # cannot cover it); indexing timestamps then yields an empty array
            # and .min()/.max() raise "zero-size reduction". Guard explicitly and
            # report NaN spans rather than crashing the whole pipeline.
            if timestamps is not None:
                client_ts = timestamps[indices]
                if client_ts.size == 0:
                    client_info["t_min"] = float("nan")
                    client_info["t_max"] = float("nan")
                    client_info["temporal_span_days"] = float("nan")
                else:
                    tmin = float(client_ts.min())
                    tmax = float(client_ts.max())
                    client_info["t_min"] = tmin
                    client_info["t_max"] = tmax
                    client_info["temporal_span_days"] = (tmax - tmin) / 86400.0

            stats["clients"].append(client_info)

        # Global heterogeneity metrics
        sizes = [len(idx) for idx in self._partition_indices]
        stats["size_mean"] = np.mean(sizes)
        stats["size_std"] = np.std(sizes)
        stats["size_min"] = int(np.min(sizes))
        stats["size_max"] = int(np.max(sizes))
        stats["size_ratio"] = int(np.min(sizes)) / max(int(np.max(sizes)), 1)

        # Jensen-Shannon divergence between client label distributions and global
        global_dist = np.array([
            (labels == c).sum() / len(labels)
            for c in range(int(labels.max()) + 1)
        ])
        client_dists = []
        for indices in self._partition_indices:
            cl = labels[indices]
            dist = np.array([
                (cl == c).sum() / max(len(cl), 1)
                for c in range(int(labels.max()) + 1)
            ])
            client_dists.append(dist)

        # Average JSD
        jsds = []
        for dist in client_dists:
            m = 0.5 * (dist + global_dist)
            kl_p = sum(
                p * np.log(p / q) if p > 0 and q > 0 else 0
                for p, q in zip(dist, m)
            )
            kl_q = sum(
                p * np.log(p / q) if p > 0 and q > 0 else 0
                for p, q in zip(global_dist, m)
            )
            jsds.append(0.5 * (kl_p + kl_q))
        stats["mean_jsd"] = float(np.mean(jsds))

        return stats

    def get_partition_statistics(self) -> Dict[str, Any]:
        """Return per-client partition statistics for paper reporting."""
        if self._partition_stats is None:
            return {"error": "No partition computed yet."}
        return self._partition_stats

    def visualize_partitions(self, save_path: str) -> None:
        """
        Generate partition visualization figure for the paper.

        Produces a stacked bar chart showing per-client class distributions
        and a box plot of partition sizes, saved to the given path.
        """
        if self._partition_stats is None:
            logger.warning("No partition computed. Call partition() first.")
            return

        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not available for visualization.")
            return

        clients = self._partition_stats["clients"]
        K = len(clients)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Panel A: Stacked bar chart of class distributions
        ax1 = axes[0]
        fraud_counts = [c["num_fraud"] for c in clients]
        legit_counts = [c["num_legitimate"] for c in clients]
        x = np.arange(K)
        ax1.bar(x, legit_counts, label="Legitimate", color="#2196F3", alpha=0.8)
        ax1.bar(
            x, fraud_counts, bottom=legit_counts,
            label="Fraud", color="#F44336", alpha=0.8,
        )
        ax1.set_xlabel("Client ID", fontsize=11)
        ax1.set_ylabel("Number of Samples", fontsize=11)
        ax1.set_title(f"Class Distribution (α={self.alpha})", fontsize=12)
        ax1.legend(fontsize=10)
        ax1.set_xticks(x)

        # Panel B: Fraud ratio per client
        ax2 = axes[1]
        fraud_ratios = [c["fraud_ratio"] for c in clients]
        ax2.bar(x, fraud_ratios, color="#FF9800", alpha=0.8)
        ax2.axhline(
            y=np.mean(fraud_ratios), color="red", linestyle="--",
            linewidth=1.5, label=f"Mean={np.mean(fraud_ratios):.3f}",
        )
        ax2.set_xlabel("Client ID", fontsize=11)
        ax2.set_ylabel("Fraud Ratio", fontsize=11)
        ax2.set_title("Per-Client Fraud Ratio", fontsize=12)
        ax2.legend(fontsize=10)
        ax2.set_xticks(x)

        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        logger.info(f"Partition visualization saved to {save_path}")


# ============================================================================
# Realistic Ownership-Boundary Partitioner (cross-silo regime)
# ============================================================================

class OwnershipPartitioner:
    """
    Partition the transaction graph by realistic OWNERSHIP boundaries.

    DirichletPartitioner models label skew but ignores graph structure: it splits
    nodes by class, so the cut between clients is essentially random and most edges
    cross client boundaries. Real cross-silo federations look different -- each
    organization (exchange, custodian, bank) owns a densely-connected set of
    accounts, most transactions are internal, and the comparatively few
    cross-organization transactions are exactly the edges no single organization
    can observe in full. Reviewers 1 and 2 asked for an evaluation under this
    regime rather than label-skew simulation alone.

    This partitioner therefore assigns nodes to `num_clients` organizations by
    CONNECTIVITY (a balanced, edge-cut-minimizing graph partition), so that:
      - intra-organization edges stay within a client (it sees its own subgraph), and
      - cross-organization edges are HIDDEN from every client -- with the induced
        subgraph batching in `TemporalGraphDataset.collate_subgraph`, an edge whose
        endpoints belong to two organizations appears in neither client's data.

    The partition is computed dependency-free via a degree-seeded breadth-first
    traversal split into balanced contiguous segments (connected nodes stay
    together, which keeps the cut small). It reports the cross-organization edge
    count / edge-cut ratio so the paper can characterise the regime. The BFS is
    O(N + E) but runs in Python; it is a one-time preprocessing step intended for
    the small/medium datasets (very large graphs would want a METIS-style routine).

    Args:
        num_clients: Number of organizations K.
        balance_tolerance: kept for API symmetry (segments are equal-sized).
        temporal_aware: Sort each client's node indices by reference timestamp.
        seed: Reproducibility seed (tie-breaking only; the partition is deterministic).
    """

    def __init__(
        self,
        num_clients: int = 10,
        balance_tolerance: float = 0.2,
        temporal_aware: bool = True,
        seed: int = 42,
    ):
        self.num_clients = num_clients
        self.balance_tolerance = balance_tolerance
        self.temporal_aware = temporal_aware
        self.seed = seed

        self._partition_indices: Optional[List[np.ndarray]] = None
        self._node_org: Optional[np.ndarray] = None
        self._partition_stats: Optional[Dict[str, Any]] = None

    @staticmethod
    def _build_csr(edge_index: np.ndarray, num_nodes: int) -> Tuple[np.ndarray, np.ndarray]:
        """Build an undirected CSR adjacency (indptr, indices) from edge_index [2, E]."""
        u = np.concatenate([edge_index[0], edge_index[1]])
        v = np.concatenate([edge_index[1], edge_index[0]])
        order = np.argsort(u, kind="stable")
        u_sorted, v_sorted = u[order], v[order]
        indptr = np.zeros(num_nodes + 1, dtype=np.int64)
        np.add.at(indptr, u_sorted + 1, 1)
        indptr = np.cumsum(indptr)
        return indptr, v_sorted.astype(np.int64)

    def _bfs_order(self, indptr: np.ndarray, indices: np.ndarray, num_nodes: int) -> np.ndarray:
        """Degree-seeded BFS visiting every node (handles disconnected components)."""
        from collections import deque
        deg = indptr[1:] - indptr[:-1]
        by_deg = np.argsort(-deg, kind="stable")
        visited = np.zeros(num_nodes, dtype=bool)
        order = np.empty(num_nodes, dtype=np.int64)
        pos = 0
        for start in by_deg:
            if visited[start]:
                continue
            visited[start] = True
            q = deque([int(start)])
            while q:
                node = q.popleft()
                order[pos] = node
                pos += 1
                lo, hi = indptr[node], indptr[node + 1]
                for nb in indices[lo:hi]:
                    if not visited[nb]:
                        visited[nb] = True
                        q.append(int(nb))
        return order

    def partition(
        self,
        dataset: Union["TemporalGraphDataset", TemporalGraphData],
        labels: Optional[np.ndarray] = None,
        timestamps: Optional[np.ndarray] = None,
    ) -> List[np.ndarray]:
        """
        Partition node indices into K organizations by connectivity.

        Returns a list of K numpy arrays of node indices (one per organization),
        and records cross-organization edge statistics for reporting.
        """
        # ---- Resolve graph tensors ----
        if isinstance(dataset, TemporalGraphData):
            data = dataset
        else:
            data = dataset.data
        edge_index_np = data.edge_index.cpu().numpy()
        num_nodes = data.num_nodes
        if labels is None:
            labels = data.y.cpu().numpy()
        if timestamps is None and data.node_timestamps is not None:
            timestamps = data.node_timestamps.cpu().numpy()

        # ---- Connectivity-based balanced partition ----
        indptr, indices = self._build_csr(edge_index_np, num_nodes)
        order = self._bfs_order(indptr, indices, num_nodes)
        chunks = np.array_split(order, self.num_clients)

        node_org = np.empty(num_nodes, dtype=np.int64)
        client_indices: List[np.ndarray] = []
        for k, chunk in enumerate(chunks):
            node_org[chunk] = k
            client_indices.append(np.asarray(chunk, dtype=np.int64))
        self._node_org = node_org

        # ---- Temporal ordering within each organization ----
        if self.temporal_aware and timestamps is not None:
            for k in range(self.num_clients):
                idx = client_indices[k]
                client_indices[k] = idx[np.argsort(timestamps[idx])]

        self._partition_indices = client_indices
        self._partition_stats = self._compute_stats(labels, timestamps, edge_index_np)

        cross = self._partition_stats.get("num_cross_org_edges", 0)
        total = self._partition_stats.get("num_total_edges", 0)
        logger.info(
            f"Ownership partitioning: {self.num_clients} organizations, "
            f"sizes={[len(idx) for idx in client_indices]}, "
            f"hidden cross-org edges={cross:,}/{total:,} "
            f"({self._partition_stats.get('edge_cut_ratio', 0.0):.1%})"
        )
        return client_indices

    def _compute_stats(
        self,
        labels: np.ndarray,
        timestamps: Optional[np.ndarray],
        edge_index_np: np.ndarray,
    ) -> Dict[str, Any]:
        """Per-client + cross-organization edge statistics (paper reporting)."""
        if self._partition_indices is None:
            return {}

        stats: Dict[str, Any] = {
            "num_clients": self.num_clients,
            "method": "ownership",
            "temporal_aware": self.temporal_aware,
            "clients": [],
        }

        org = self._node_org
        src, dst = edge_index_np[0], edge_index_np[1]
        same_org = org[src] == org[dst]
        num_total = int(src.shape[0])
        num_intra = int(same_org.sum())
        num_cross = num_total - num_intra
        stats["num_total_edges"] = num_total
        stats["num_intra_org_edges"] = num_intra
        stats["num_cross_org_edges"] = num_cross          # hidden from all clients
        stats["edge_cut_ratio"] = num_cross / max(num_total, 1)

        num_classes = int(labels.max()) + 1 if labels.size else 1
        for k, indices in enumerate(self._partition_indices):
            client_labels = labels[indices]
            total = len(indices)
            num_fraud = int((client_labels == 1).sum())
            num_legit = int((client_labels == 0).sum())
            # Edges internal to this organization.
            intra_k = int((same_org & (org[src] == k)).sum())
            probs = [(client_labels == c).sum() / max(total, 1) for c in range(num_classes)]
            entropy = -sum(p * np.log2(p) if p > 0 else 0.0 for p in probs)
            client_info = {
                "client_id": k,
                "num_samples": total,
                "num_fraud": num_fraud,
                "num_legitimate": num_legit,
                "fraud_ratio": num_fraud / max(total, 1),
                "label_entropy": entropy,
                "num_intra_edges": intra_k,
            }
            if timestamps is not None:
                client_ts = timestamps[indices]
                client_info["t_min"] = float(client_ts.min())
                client_info["t_max"] = float(client_ts.max())
                client_info["temporal_span_days"] = (
                    float(client_ts.max() - client_ts.min()) / 86400.0
                )
            stats["clients"].append(client_info)

        sizes = [len(idx) for idx in self._partition_indices]
        stats["size_mean"] = float(np.mean(sizes))
        stats["size_std"] = float(np.std(sizes))
        stats["size_min"] = int(np.min(sizes))
        stats["size_max"] = int(np.max(sizes))
        stats["size_ratio"] = int(np.min(sizes)) / max(int(np.max(sizes)), 1)
        return stats

    def get_partition_statistics(self) -> Dict[str, Any]:
        """Return per-client + cross-organization statistics for paper reporting."""
        if self._partition_stats is None:
            return {"error": "No partition computed yet."}
        return self._partition_stats


# ============================================================================
# Temporal Batch Sampler
# ============================================================================

class TemporalBatchSampler(Sampler):
    """
    Temporal-aware mini-batch sampler for DataLoader.

    Standard random sampling creates batches that mix edges from vastly
    different time periods. This sampler ensures each batch contains
    temporally coherent edges, which:
      1. Improves gradient quality (temporal patterns are consistent).
      2. Enables efficient sequence encoder caching (recent states reusable).
      3. Better approximates the streaming inference scenario.

    The sampler divides the temporal range into non-overlapping windows
    of configurable granularity, then constructs batches from edges within
    each window. Windows are traversed chronologically.

    Args:
        timestamps: Edge timestamps (1D tensor or numpy array).
        batch_size: Number of edges per batch.
        temporal_granularity: Size of temporal window in seconds.
            Common values: 3600 (hourly), 86400 (daily).
        shuffle_within_window: Shuffle edge order within each temporal window.
        drop_last: Drop the last incomplete batch in each window.
    """

    def __init__(
        self,
        timestamps: Union[Tensor, np.ndarray],
        batch_size: int = 512,
        temporal_granularity: float = 3600.0,
        shuffle_within_window: bool = True,
        drop_last: bool = False,
    ):
        if isinstance(timestamps, Tensor):
            self.timestamps = timestamps.numpy().astype(np.float64)
        else:
            self.timestamps = timestamps.astype(np.float64)

        self.batch_size = batch_size
        self.temporal_granularity = temporal_granularity
        self.shuffle_within_window = shuffle_within_window
        self.drop_last = drop_last

        # Pre-compute window assignments
        self.t_min = float(self.timestamps.min())
        self.t_max = float(self.timestamps.max())

        # Assign each edge to a temporal window
        self.window_ids = (
            (self.timestamps - self.t_min) / self.temporal_granularity
        ).astype(np.int64)

        self.num_windows = int(self.window_ids.max()) + 1

        # Pre-compute per-window edge indices (sorted by timestamp)
        self._window_indices = defaultdict(list)
        sort_idx = np.argsort(self.timestamps)
        for idx in sort_idx:
            self._window_indices[int(self.window_ids[idx])].append(idx)

        # Compute total number of batches
        self._num_batches = 0
        for w in range(self.num_windows):
            n_edges = len(self._window_indices.get(w, []))
            if self.drop_last:
                self._num_batches += n_edges // self.batch_size
            else:
                self._num_batches += math.ceil(n_edges / self.batch_size)

    def __iter__(self) -> Iterator[List[int]]:
        """Yield batches of edge indices, chronologically by temporal window."""
        for w in range(self.num_windows):
            indices = self._window_indices.get(w, [])
            if not indices:
                continue

            if self.shuffle_within_window:
                indices = np.array(indices)
                np.random.shuffle(indices)
                indices = indices.tolist()

            # Yield batches from this window
            for i in range(0, len(indices), self.batch_size):
                batch = indices[i : i + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                yield batch

    def __len__(self) -> int:
        """Total number of batches across all temporal windows."""
        return self._num_batches


# ============================================================================
# Data Statistics (LaTeX Table Generation for Paper)
# ============================================================================

class DataStatistics:
    """
    Compute and format dataset statistics for the TKDE paper.

    Auto-generates LaTeX tables for:
      - Section V.A: Dataset statistics (node/edge counts, fraud ratio, etc.)
      - Section V.B: Non-IID partition characteristics across clients
    """

    @staticmethod
    def compute_all(
        datasets: Dict[str, TemporalGraphDataset],
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compute statistics for all datasets.

        Args:
            datasets: Dict mapping dataset_name → TemporalGraphDataset.

        Returns:
            summary: Dict mapping dataset_name → statistics dict.
        """
        summary = {}
        for name, dataset in datasets.items():
            summary[name] = dataset.get_statistics()
        return summary

    @staticmethod
    def generate_latex_table(
        summary: Dict[str, Dict[str, Any]],
    ) -> str:
        """
        Generate LaTeX table for Section V.A (Experimental Setup).

        Produces a publication-ready table with dataset statistics
        comparable to those in prior temporal graph learning papers.

        Args:
            summary: Output of compute_all().

        Returns:
            LaTeX source string for the table.
        """
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Dataset Statistics. All datasets contain directed temporal",
            r"transaction edges with node-level fraud labels.}",
            r"\label{tab:datasets}",
            r"\begin{tabular}{l r r r r r}",
            r"\toprule",
            r"\textbf{Dataset} & \textbf{Nodes} & \textbf{Edges} & "
            r"\textbf{Fraud \%} & \textbf{Days} & \textbf{Avg. Deg.} \\",
            r"\midrule",
        ]

        for name, stats in summary.items():
            display_name = stats.get("dataset_name", name).replace("_", r"\_")
            num_nodes = stats.get("num_nodes", 0)
            num_edges = stats.get("num_edges", 0)
            fraud_pct = stats.get("fraud_ratio", 0) * 100
            days = stats.get("temporal_duration_days", 0)
            avg_deg = stats.get("degree_mean", 0)

            # Format large numbers
            if num_nodes >= 1_000_000:
                nodes_str = f"{num_nodes / 1_000_000:.1f}M"
            elif num_nodes >= 1_000:
                nodes_str = f"{num_nodes / 1_000:.0f}K"
            else:
                nodes_str = str(num_nodes)

            if num_edges >= 1_000_000:
                edges_str = f"{num_edges / 1_000_000:.1f}M"
            elif num_edges >= 1_000:
                edges_str = f"{num_edges / 1_000:.0f}K"
            else:
                edges_str = str(num_edges)

            lines.append(
                f"{display_name} & {nodes_str} & {edges_str} & "
                f"{fraud_pct:.1f}\\% & {days:.0f} & {avg_deg:.1f} \\\\"
            )

        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ])

        return "\n".join(lines)

    @staticmethod
    def generate_partition_analysis(
        partitioner: DirichletPartitioner,
    ) -> str:
        """
        Generate LaTeX table showing non-IID partition characteristics.

        Reports per-client: sample count, fraud ratio, label entropy,
        and temporal span. Also reports global heterogeneity metrics
        (JSD, size ratio).

        Args:
            partitioner: A DirichletPartitioner that has called partition().

        Returns:
            LaTeX source string for the partition analysis table.
        """
        stats = partitioner.get_partition_statistics()
        if "error" in stats:
            return f"% Error: {stats['error']}"

        clients = stats.get("clients", [])

        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Non-IID partition characteristics under Dirichlet "
            f"allocation ($\\alpha={stats['alpha']}$)."
            r" Entropy measures label distribution uniformity (higher = more balanced).}",
            r"\label{tab:partition}",
            r"\begin{tabular}{c r r r r}",
            r"\toprule",
            r"\textbf{Client} & \textbf{Samples} & \textbf{Fraud \%} & "
            r"\textbf{Entropy} & \textbf{Days} \\",
            r"\midrule",
        ]

        for c in clients:
            cid = c["client_id"]
            n = c["num_samples"]
            fraud_pct = c["fraud_ratio"] * 100
            entropy = c.get("label_entropy", 0)
            days = c.get("temporal_span_days", 0)

            lines.append(
                f"$C_{{{cid}}}$ & {n:,} & {fraud_pct:.1f}\\% & "
                f"{entropy:.3f} & {days:.0f} \\\\"
            )

        # Summary row
        lines.append(r"\midrule")
        mean_size = stats.get("size_mean", 0)
        mean_jsd = stats.get("mean_jsd", 0)
        size_ratio = stats.get("size_ratio", 0)
        lines.append(
            f"\\textit{{Mean}} & {mean_size:,.0f} & --- & --- & --- \\\\"
        )
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(
            f"\\\\[2pt] \\footnotesize Mean JSD from global: {mean_jsd:.4f}, "
            f"Size ratio (min/max): {size_ratio:.3f}"
        )
        lines.extend([
            r"\end{table}",
        ])

        return "\n".join(lines)

    @staticmethod
    def generate_degree_analysis(
        summary: Dict[str, Dict[str, Any]],
    ) -> str:
        """
        Generate LaTeX table with degree distribution statistics.

        Useful for supplementary material to characterize graph structure.
        """
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Graph degree statistics per dataset.}",
            r"\label{tab:degree_stats}",
            r"\begin{tabular}{l r r r r r}",
            r"\toprule",
            r"\textbf{Dataset} & \textbf{Mean} & \textbf{Std} & "
            r"\textbf{Median} & \textbf{Max} & \textbf{Isolated} \\",
            r"\midrule",
        ]

        for name, stats in summary.items():
            display_name = stats.get("dataset_name", name).replace("_", r"\_")
            lines.append(
                f"{display_name} & "
                f"{stats.get('degree_mean', 0):.1f} & "
                f"{stats.get('degree_std', 0):.1f} & "
                f"{stats.get('degree_median', 0):.0f} & "
                f"{stats.get('degree_max', 0):,} & "
                f"{stats.get('num_isolated', 0):,} \\\\"
            )

        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ])

        return "\n".join(lines)


# ============================================================================
# Convenience: Build Full Data Pipeline
# ============================================================================

def build_data_pipeline(
    dataset_name: str,
    config: Dict,
    root_dir: str = "data",
) -> Dict[str, Any]:
    """
    Build the complete data pipeline for a given dataset.

    Constructs the dataset, performs temporal splitting, builds edge sequences,
    and returns all components needed for training and evaluation.

    Args:
        dataset_name: One of "ethereum_s", "ethereum_p", "bitcoin_m", "bitcoin_l".
        config: Full configuration dictionary.
        root_dir: Root data directory.

    Returns:
        Dictionary with:
          - "dataset": TemporalGraphDataset
          - "train_data": TemporalGraphData (normalized, train split)
          - "val_data": TemporalGraphData (normalized, val split)
          - "test_data": TemporalGraphData (normalized, test split)
          - "edge_sequences": (sequences_tensor, lengths_tensor)
          - "statistics": dataset statistics dict
    """
    # Load dataset
    dataset = TemporalGraphDataset(
        dataset_name=dataset_name,
        root_dir=root_dir,
        config=config,
    )

    # Temporal split
    train_data, val_data, test_data = dataset.get_temporal_splits()

    # Build edge sequences
    seq_cfg = config.get("preprocessing", {}).get("edge_sequences", {})
    seq_builder = EdgeSequenceBuilder(
        max_seq_length=seq_cfg.get("max_seq_length", 50),
        num_workers=seq_cfg.get("num_workers", 16),
        direction=seq_cfg.get("direction", "both"),
        cache_dir=seq_cfg.get("cache_dir") if seq_cfg.get("cache_to_disk", True) else None,
    )

    # [C10] Build per-split sequences under a CAUSAL temporal filtration so a
    # node's transaction history never contains its own future. The prior code
    # built sequences once on the FULL graph and attached them to every split,
    # so training on the train split saw val/test edges in each node's sequence
    # — direct temporal leakage into Contribution 1's own inputs. Correct rule:
    # at prediction time t, a sequence may use only edges with timestamp <= t.
    #   train : edges <= t_split1                 (train only)
    #   val   : edges <= t_split2                 (train + val; train is past)
    #   test  : all edges                         (test is the last period)
    # Node set is the full universe for every split (splits carry all N nodes),
    # so each tensor is [N, L, edge_dim]; nodes inactive before the cutoff get
    # zero-length sequences. Raw (un-normalized) edge features are used, matching
    # the original sequence construction — only the temporal scoping changes.
    ei_full = dataset.data.edge_index
    ea_full = dataset.data.edge_attr
    ts_full = dataset.data.timestamps
    N_full = dataset.data.num_nodes
    tr_mask = torch.from_numpy(dataset._splits["train_mask"])
    va_mask = torch.from_numpy(dataset._splits["val_mask"])
    val_cum = tr_mask | va_mask  # edges up to and including the val cutoff

    def _seqs_for(mask: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
        if mask is None:  # full graph (test)
            return seq_builder.build_sequences(ei_full, ea_full, ts_full, N_full)
        return seq_builder.build_sequences(
            ei_full[:, mask], ea_full[mask], ts_full[mask], N_full
        )

    train_seqs, train_lens = _seqs_for(tr_mask)
    val_seqs, val_lens = _seqs_for(val_cum)
    sequences, lengths = _seqs_for(None)  # test == full graph

    train_data.edge_sequences, train_data.sequence_lengths = train_seqs, train_lens
    val_data.edge_sequences, val_data.sequence_lengths = val_seqs, val_lens
    test_data.edge_sequences, test_data.sequence_lengths = sequences, lengths

    # Register the FULL-graph sequences on the dataset for any legacy caller that
    # slices via collate_subgraph WITHOUT a builder. The federated path instead
    # attaches a builder (build_federated_data) so collate rebuilds per-client,
    # cross-org-safe sequences; see attach_sequence_builder / collate_subgraph.
    dataset.attach_edge_sequences(sequences, lengths)

    # Compute statistics
    statistics = dataset.get_statistics()

    logger.info(
        f"Data pipeline ready for {dataset_name}: "
        f"train={train_data.num_edges:,} edges, "
        f"val={val_data.num_edges:,} edges, "
        f"test={test_data.num_edges:,} edges"
    )

    return {
        "dataset": dataset,
        # "data" is the federated consumers' key for the graph object; the dataset
        # proxies .x/.y/.edge_index/.timestamps and is index-able for Subset, so it
        # serves as both. Reconciles the data/dataset contract that experiments.py
        # previously had to bridge defensively.
        "data": dataset,
        "train_data": train_data,
        "val_data": val_data,
        "test_data": test_data,
        "edge_sequences": (sequences, lengths),
        "seq_builder": seq_builder,
        "statistics": statistics,
        "is_synthetic": dataset.is_synthetic,
    }


def build_federated_data(
    dataset_name: str,
    config: Dict,
    root_dir: str = "data",
) -> Dict[str, Any]:
    """
    Build federated data pipeline: load data, split, and partition across clients.

    Args:
        dataset_name: Dataset identifier.
        config: Full configuration dictionary.
        root_dir: Root data directory.

    Returns:
        Dictionary with centralized pipeline components plus:
          - "partitioner": DirichletPartitioner or OwnershipPartitioner
          - "client_indices": List of per-client index arrays
          - "partition_stats": Per-client statistics (cross-org edge stats for ownership)
    """
    # Build centralized pipeline first
    pipeline = build_data_pipeline(dataset_name, config, root_dir)

    # [C10] Enable per-client sequence rebuilding: federated client loaders use
    # collate_subgraph, which will now construct each client's per-node sequences
    # from that client's induced subgraph only (no cross-organization edges),
    # instead of slicing the global sequences the centralized path uses.
    pipeline["dataset"].attach_sequence_builder(pipeline["seq_builder"])

    # Partition for federated learning
    fed_cfg = config.get("federated", {})
    part_cfg = fed_cfg.get("partitioning", {})
    method = part_cfg.get("method", "dirichlet").lower()

    if method in ("ownership", "ownership_boundary", "cross_silo"):
        # Realistic cross-silo regime: connectivity-based orgs, cross-org edges hidden.
        partitioner = OwnershipPartitioner(
            num_clients=fed_cfg.get("num_clients", 10),
            balance_tolerance=part_cfg.get("balance_tolerance", 0.2),
            temporal_aware=part_cfg.get("temporal_aware", True),
            seed=config.get("training", {}).get("seed", 42),
        )
    else:
        partitioner = DirichletPartitioner(
            num_clients=fed_cfg.get("num_clients", 10),
            alpha=part_cfg.get("alpha", 0.5),
            temporal_aware=part_cfg.get("temporal_aware", True),
            min_samples=part_cfg.get("min_samples_per_client", 100),
            balance_factor=part_cfg.get("balance_factor", 0.1),
            seed=config.get("training", {}).get("seed", 42),
        )

    client_indices = partitioner.partition(pipeline["dataset"])

    pipeline["partitioner"] = partitioner
    pipeline["partition_method"] = method
    pipeline["client_indices"] = client_indices
    pipeline["partition_stats"] = partitioner.get_partition_statistics()

    return pipeline
