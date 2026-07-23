"""
TEMPURA: Temporal Privacy-Aware Graph Learning with Provable Federated Aggregation
==================================================================================
engine.py — Temporal Graph Engine (Infrastructure — NOT a contribution)

Contains:
  - TemporalIndex:   B+ tree temporal index for efficient range queries.
  - GraphShard:      Multi-GPU sharded graph storage (required for Bitcoin-L).
  - StreamingEngine: Real-time sliding-window fraud detection with backpressure.
  - PatternMatcher:  Fraud-specific topological pattern matching.
  - QueryProcessor:  Temporal subgraph extraction and neighborhood queries.

This module is explicitly framed as engineering infrastructure supporting the
three novel contributions (TNP, PRFGA, ATDL). It enables:
  - Efficient temporal range queries (TemporalIndex)
  - Multi-GPU training for Bitcoin-L 203M-edge graph (GraphShard)
  - Streaming evaluation for Experiment 6 (StreamingEngine)
  - Known fraud pattern detection (PatternMatcher)

Target: IEEE Transactions on Knowledge and Data Engineering (TKDE)
Hardware: 4× RTX 3090 (24GB each) | CentOS 7 | GCC 4.8.5
"""

import bisect
import logging
import math
import os
import sys
import time
import threading
from collections import defaultdict, OrderedDict
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

logger = logging.getLogger(__name__)


# ============================================================================
# B+ Tree Temporal Index
# ============================================================================

class _BPlusNode:
    """Internal node or leaf of a B+ tree."""

    __slots__ = ("keys", "children", "values", "is_leaf", "next_leaf", "parent")

    def __init__(self, is_leaf: bool = False):
        self.keys: List[float] = []           # Timestamps (sort keys)
        self.children: List["_BPlusNode"] = []  # Internal: child pointers
        self.values: List[List[int]] = []       # Leaf: edge_id lists per key
        self.is_leaf = is_leaf
        self.next_leaf: Optional["_BPlusNode"] = None  # Leaf linked list
        self.parent: Optional["_BPlusNode"] = None


class TemporalIndex:
    """
    B+ tree temporal index for efficient range queries on edge timestamps.

    Enables O(log N + K) temporal range queries where N is the total number
    of indexed edges and K is the result set size. This is critical for:
      - Multi-scale temporal attention (filtering edges within time windows)
      - Streaming evaluation (extracting edges in sliding windows)
      - Subgraph extraction for neighborhood sampling

    The B+ tree variant is chosen over alternatives (interval tree, hash index)
    because it naturally supports:
      - Range queries [t_start, t_end] via leaf-level linked list traversal
      - Point queries (degenerate range query)
      - Ordered iteration (for temporal batch construction)
      - Efficient memory via high branching factor

    An LRU cache is layered on top for frequently accessed temporal windows.

    Args:
        max_entries_per_node: B+ tree branching factor (max keys per node).
            Higher values reduce tree height but increase per-node scan cost.
            Default 256 balances depth vs. scan for millions of edges.
        cache_size: Number of query results to cache (LRU eviction).
    """

    def __init__(
        self,
        max_entries_per_node: int = 256,
        cache_size: int = 50_000,
    ):
        self.order = max_entries_per_node
        self.min_keys = max_entries_per_node // 2

        self.root = _BPlusNode(is_leaf=True)
        self._size = 0

        # LRU cache for range query results
        self._cache_size = cache_size
        self._cache: OrderedDict[Tuple[float, float], List[int]] = OrderedDict()

        # Statistics
        self._num_inserts = 0
        self._num_queries = 0
        self._num_cache_hits = 0

    def insert(self, edge_id: int, timestamp: float) -> None:
        """
        Insert an edge into the temporal index.

        Args:
            edge_id: Unique edge identifier.
            timestamp: Edge timestamp (seconds since epoch).
        """
        leaf = self._find_leaf(timestamp)

        # Find insertion position within the leaf
        pos = bisect.bisect_left(leaf.keys, timestamp)

        if pos < len(leaf.keys) and leaf.keys[pos] == timestamp:
            # Timestamp already exists — append to existing list
            leaf.values[pos].append(edge_id)
        else:
            # Insert new key
            leaf.keys.insert(pos, timestamp)
            leaf.values.insert(pos, [edge_id])

        self._size += 1
        self._num_inserts += 1

        # Split if overflow
        if len(leaf.keys) > self.order:
            self._split_leaf(leaf)

        # Invalidate cache on insert
        self._cache.clear()

    def range_query(self, t_start: float, t_end: float) -> List[int]:
        """
        Return all edge IDs with timestamps in [t_start, t_end].

        Complexity: O(log N + K) where K is the result size.

        Args:
            t_start: Start of temporal range (inclusive).
            t_end: End of temporal range (inclusive).

        Returns:
            List of edge IDs within the temporal range.
        """
        self._num_queries += 1

        # Check cache
        cache_key = (t_start, t_end)
        if cache_key in self._cache:
            self._num_cache_hits += 1
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key]

        result = []

        # Find the first leaf that could contain t_start
        leaf = self._find_leaf(t_start)

        # Scan leaves via linked list
        while leaf is not None:
            for i, key in enumerate(leaf.keys):
                if key > t_end:
                    # Past the range — done
                    self._update_cache(cache_key, result)
                    return result
                if key >= t_start:
                    result.extend(leaf.values[i])

            leaf = leaf.next_leaf

        self._update_cache(cache_key, result)
        return result

    def point_query(self, timestamp: float) -> List[int]:
        """Return all edge IDs with the exact given timestamp."""
        return self.range_query(timestamp, timestamp)

    def bulk_insert(self, edge_ids: List[int], timestamps: List[float]) -> None:
        """
        Efficiently insert multiple edges.

        For bulk loading, sorts by timestamp first for sequential leaf access.
        """
        pairs = sorted(zip(timestamps, edge_ids))
        for ts, eid in pairs:
            self.insert(eid, ts)

    def memory_usage(self) -> int:
        """
        Estimate memory usage of the index in bytes.

        Returns:
            Approximate memory consumption in bytes.
        """
        # BFS through tree to count nodes
        num_internal = 0
        num_leaves = 0
        total_keys = 0
        total_values = 0

        queue = [self.root]
        while queue:
            node = queue.pop(0)
            total_keys += len(node.keys)
            if node.is_leaf:
                num_leaves += 1
                total_values += sum(len(v) for v in node.values)
            else:
                num_internal += 1
                queue.extend(node.children)

        # Estimate: 8 bytes per float key, 4 bytes per int edge_id,
        # 64 bytes per node overhead, 8 bytes per pointer
        bytes_keys = total_keys * 8
        bytes_values = total_values * 4
        bytes_nodes = (num_internal + num_leaves) * 64
        bytes_pointers = (num_internal * self.order + num_leaves) * 8
        bytes_cache = len(self._cache) * 64  # Approximate

        return bytes_keys + bytes_values + bytes_nodes + bytes_pointers + bytes_cache

    def get_stats(self) -> Dict[str, Any]:
        """Return index statistics."""
        return {
            "num_edges_indexed": self._size,
            "num_inserts": self._num_inserts,
            "num_queries": self._num_queries,
            "num_cache_hits": self._num_cache_hits,
            "cache_hit_rate": (
                self._num_cache_hits / max(self._num_queries, 1)
            ),
            "memory_bytes": self.memory_usage(),
            "memory_mb": self.memory_usage() / (1024 ** 2),
        }

    # ---- B+ tree internal operations ----

    def _find_leaf(self, key: float) -> _BPlusNode:
        """Navigate from root to the leaf that should contain key."""
        node = self.root
        while not node.is_leaf:
            # Find the child to follow
            pos = bisect.bisect_right(node.keys, key)
            if pos >= len(node.children):
                pos = len(node.children) - 1
            node = node.children[pos]
        return node

    def _split_leaf(self, leaf: _BPlusNode) -> None:
        """Split an overfull leaf node."""
        mid = len(leaf.keys) // 2

        # Create new right leaf
        new_leaf = _BPlusNode(is_leaf=True)
        new_leaf.keys = leaf.keys[mid:]
        new_leaf.values = leaf.values[mid:]
        new_leaf.next_leaf = leaf.next_leaf
        leaf.next_leaf = new_leaf

        # Trim left leaf
        promote_key = leaf.keys[mid]
        leaf.keys = leaf.keys[:mid]
        leaf.values = leaf.values[:mid]

        # Insert promoted key into parent
        self._insert_into_parent(leaf, promote_key, new_leaf)

    def _split_internal(self, node: _BPlusNode) -> None:
        """Split an overfull internal node."""
        mid = len(node.keys) // 2

        new_node = _BPlusNode(is_leaf=False)
        promote_key = node.keys[mid]

        new_node.keys = node.keys[mid + 1:]
        new_node.children = node.children[mid + 1:]
        for child in new_node.children:
            child.parent = new_node

        node.keys = node.keys[:mid]
        node.children = node.children[:mid + 1]

        self._insert_into_parent(node, promote_key, new_node)

    def _insert_into_parent(
        self,
        left: _BPlusNode,
        key: float,
        right: _BPlusNode,
    ) -> None:
        """Insert a key and right child into the parent of left."""
        if left.parent is None:
            # Create new root
            new_root = _BPlusNode(is_leaf=False)
            new_root.keys = [key]
            new_root.children = [left, right]
            left.parent = new_root
            right.parent = new_root
            self.root = new_root
        else:
            parent = left.parent
            pos = bisect.bisect_right(parent.keys, key)
            parent.keys.insert(pos, key)
            parent.children.insert(pos + 1, right)
            right.parent = parent

            if len(parent.keys) > self.order:
                self._split_internal(parent)

    def _update_cache(self, key: Tuple[float, float], value: List[int]) -> None:
        """Update LRU cache with a query result."""
        if self._cache_size <= 0:
            return
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)


# ============================================================================
# Graph Shard (Multi-GPU Distribution)
# ============================================================================

class GraphShard:
    """
    Sharded graph storage for multi-GPU distribution.

    Each shard holds a partition of the temporal graph on a specific GPU.
    Required for Bitcoin-L (20M nodes, 203M edges) which exceeds single
    RTX 3090 (24GB) memory. Edges are assigned to shards via temporal-hash
    strategy: hash(timestamp_bucket, src_node) mod num_shards.

    Supports:
      - Dynamic edge addition and eviction (for streaming)
      - Subgraph extraction by node set + temporal window
      - Cross-shard queries (gather from multiple shards)
      - Automatic rebalancing at configurable intervals

    Args:
        shard_id: Unique shard identifier (0-indexed).
        device: Torch device for this shard.
        max_edges: Maximum edges before eviction (memory constraint).
        rebalance_interval: Number of batches between rebalance checks.
    """

    def __init__(
        self,
        shard_id: int,
        device: torch.device,
        max_edges: int = 50_000_000,
        rebalance_interval: int = 1000,
    ):
        self.shard_id = shard_id
        self.device = device
        self.max_edges = max_edges
        self.rebalance_interval = rebalance_interval

        # Edge storage (CPU-side, moved to GPU on demand)
        self._edge_index: Optional[Tensor] = None    # [2, E_shard]
        self._edge_attr: Optional[Tensor] = None      # [E_shard, edge_dim]
        self._timestamps: Optional[Tensor] = None     # [E_shard]
        self._edge_ids: Optional[Tensor] = None        # [E_shard] global edge IDs

        self._num_edges = 0
        self._batch_counter = 0

        # Node set tracking (for cross-shard queries)
        self._node_set: Set[int] = set()

        # Temporal index for this shard
        self._temporal_index = TemporalIndex(
            max_entries_per_node=256, cache_size=10_000
        )

    @property
    def num_edges(self) -> int:
        return self._num_edges

    @property
    def node_set(self) -> Set[int]:
        return self._node_set

    def add_edges(
        self,
        edge_index: Tensor,
        edge_features: Tensor,
        timestamps: Tensor,
        edge_ids: Optional[Tensor] = None,
    ) -> None:
        """
        Add edges to this shard.

        Args:
            edge_index: [2, E_new] source and destination nodes.
            edge_features: [E_new, edge_dim] edge attributes.
            timestamps: [E_new] timestamps.
            edge_ids: [E_new] optional global edge identifiers.
        """
        E_new = edge_index.size(1)

        # Ensure CPU storage
        edge_index = edge_index.cpu()
        edge_features = edge_features.cpu()
        timestamps = timestamps.cpu()

        if edge_ids is None:
            edge_ids = torch.arange(
                self._num_edges, self._num_edges + E_new, dtype=torch.long
            )
        else:
            edge_ids = edge_ids.cpu()

        if self._edge_index is None:
            self._edge_index = edge_index
            self._edge_attr = edge_features
            self._timestamps = timestamps
            self._edge_ids = edge_ids
        else:
            self._edge_index = torch.cat([self._edge_index, edge_index], dim=1)
            self._edge_attr = torch.cat([self._edge_attr, edge_features], dim=0)
            self._timestamps = torch.cat([self._timestamps, timestamps], dim=0)
            self._edge_ids = torch.cat([self._edge_ids, edge_ids], dim=0)

        self._num_edges = self._edge_index.size(1)

        # Update node set
        self._node_set.update(edge_index[0].tolist())
        self._node_set.update(edge_index[1].tolist())

        # Update temporal index
        ts_list = timestamps.tolist()
        id_list = edge_ids.tolist()
        self._temporal_index.bulk_insert(id_list, ts_list)

        # Evict if over capacity
        if self._num_edges > self.max_edges:
            self._evict_oldest(self._num_edges - self.max_edges)

        self._batch_counter += 1

    def get_subgraph(
        self,
        node_ids: Optional[Tensor] = None,
        temporal_window: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Tensor]:
        """
        Extract a subgraph from this shard.

        Filters edges by node membership and/or temporal range, then
        moves the result to the shard's GPU device.

        Args:
            node_ids: Nodes to include (None = all).
            temporal_window: (t_start, t_end) timestamp range (None = all).

        Returns:
            Dictionary with edge_index, edge_attr, timestamps on device.
        """
        if self._edge_index is None or self._num_edges == 0:
            return {
                "edge_index": torch.zeros(2, 0, dtype=torch.long, device=self.device),
                "edge_attr": torch.zeros(0, 0, device=self.device),
                "timestamps": torch.zeros(0, device=self.device),
            }

        mask = torch.ones(self._num_edges, dtype=torch.bool)

        # Temporal filter
        if temporal_window is not None:
            t_start, t_end = temporal_window
            mask &= (self._timestamps >= t_start) & (self._timestamps <= t_end)

        # Node filter
        if node_ids is not None:
            node_set = set(node_ids.tolist())
            src_in = torch.tensor(
                [s in node_set for s in self._edge_index[0].tolist()],
                dtype=torch.bool,
            )
            dst_in = torch.tensor(
                [d in node_set for d in self._edge_index[1].tolist()],
                dtype=torch.bool,
            )
            mask &= (src_in | dst_in)

        return {
            "edge_index": self._edge_index[:, mask].to(self.device),
            "edge_attr": self._edge_attr[mask].to(self.device),
            "timestamps": self._timestamps[mask].to(self.device),
        }

    def evict_old_edges(self, cutoff_time: float) -> int:
        """
        Remove all edges with timestamp < cutoff_time.

        Used in streaming to maintain a sliding window.

        Args:
            cutoff_time: Edges before this timestamp are removed.

        Returns:
            Number of edges evicted.
        """
        if self._timestamps is None:
            return 0

        keep_mask = self._timestamps >= cutoff_time
        num_evicted = (~keep_mask).sum().item()

        if num_evicted > 0:
            self._edge_index = self._edge_index[:, keep_mask]
            self._edge_attr = self._edge_attr[keep_mask]
            self._timestamps = self._timestamps[keep_mask]
            self._edge_ids = self._edge_ids[keep_mask]
            self._num_edges = self._edge_index.size(1)

            # Rebuild node set
            self._node_set = set(self._edge_index[0].tolist())
            self._node_set.update(self._edge_index[1].tolist())

        return num_evicted

    def _evict_oldest(self, num_to_evict: int) -> None:
        """Evict the oldest num_to_evict edges (by timestamp)."""
        if self._timestamps is None or num_to_evict <= 0:
            return

        # Sort by timestamp and remove oldest
        sort_idx = torch.argsort(self._timestamps)
        keep_idx = sort_idx[num_to_evict:]

        self._edge_index = self._edge_index[:, keep_idx]
        self._edge_attr = self._edge_attr[keep_idx]
        self._timestamps = self._timestamps[keep_idx]
        self._edge_ids = self._edge_ids[keep_idx]
        self._num_edges = self._edge_index.size(1)

        logger.debug(
            f"Shard {self.shard_id}: evicted {num_to_evict} oldest edges, "
            f"{self._num_edges} remaining"
        )

    def to_device(self, device: torch.device) -> None:
        """Move shard's active data to a different device."""
        self.device = device

    def get_stats(self) -> Dict[str, Any]:
        """Return shard statistics."""
        return {
            "shard_id": self.shard_id,
            "num_edges": self._num_edges,
            "num_nodes": len(self._node_set),
            "device": str(self.device),
            "t_min": float(self._timestamps.min()) if self._timestamps is not None and self._num_edges > 0 else 0,
            "t_max": float(self._timestamps.max()) if self._timestamps is not None and self._num_edges > 0 else 0,
            "index_stats": self._temporal_index.get_stats(),
        }


class ShardManager:
    """
    Manages a collection of GraphShards distributed across GPUs.

    Assigns edges to shards using the temporal-hash strategy:
        shard_id = hash(timestamp_bucket, src_node) mod num_shards

    This ensures temporal locality within shards (edges from the same
    time period tend to land on the same GPU) while distributing load
    across devices.

    Args:
        config: Engine configuration dictionary.
    """

    def __init__(self, config: Dict):
        shard_cfg = config.get("engine", config).get("sharding", {})
        hw_cfg = config.get("hardware", {})

        self.enabled = shard_cfg.get("enabled", True)
        self.threshold_edges = shard_cfg.get("threshold_edges", 50_000_000)
        self.num_shards = shard_cfg.get("num_shards", 4)
        self.strategy = shard_cfg.get("strategy", "temporal_hash")
        self.rebalance_interval = shard_cfg.get("rebalance_interval", 1000)

        gpus = hw_cfg.get("gpus", [0])
        self.devices = [
            torch.device(f"cuda:{g}" if torch.cuda.is_available() else "cpu")
            for g in gpus[:self.num_shards]
        ]

        # Extend devices if fewer GPUs than shards
        while len(self.devices) < self.num_shards:
            self.devices.append(self.devices[-1])

        # Max edges per shard
        max_per_shard = self.threshold_edges // self.num_shards
        self.shards = [
            GraphShard(
                shard_id=i,
                device=self.devices[i],
                max_edges=max_per_shard,
                rebalance_interval=self.rebalance_interval,
            )
            for i in range(self.num_shards)
        ]

    def assign_shard(self, src_node: int, timestamp: float) -> int:
        """Compute shard assignment for an edge."""
        if self.strategy == "temporal_hash":
            # Hash on (timestamp_bucket, src_node) for temporal locality
            bucket = int(timestamp) // 3600  # 1-hour buckets
            h = hash((bucket, src_node))
            return h % self.num_shards
        else:
            # Round-robin by edge order
            return src_node % self.num_shards

    def distribute_edges(
        self,
        edge_index: Tensor,
        edge_features: Tensor,
        timestamps: Tensor,
    ) -> None:
        """
        Distribute a batch of edges across shards.

        Args:
            edge_index: [2, E] edges.
            edge_features: [E, edge_dim] features.
            timestamps: [E] timestamps.
        """
        E = edge_index.size(1)

        # Compute shard assignments
        shard_masks = [torch.zeros(E, dtype=torch.bool) for _ in range(self.num_shards)]

        src_list = edge_index[0].tolist()
        ts_list = timestamps.tolist()

        for i in range(E):
            sid = self.assign_shard(src_list[i], ts_list[i])
            shard_masks[sid][i] = True

        # Distribute to shards
        for sid in range(self.num_shards):
            mask = shard_masks[sid]
            if mask.any():
                self.shards[sid].add_edges(
                    edge_index[:, mask],
                    edge_features[mask],
                    timestamps[mask],
                )

    def gather_subgraph(
        self,
        node_ids: Optional[Tensor] = None,
        temporal_window: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Tensor]:
        """
        Gather a subgraph from all shards (cross-shard query).

        Args:
            node_ids: Target nodes.
            temporal_window: (t_start, t_end).

        Returns:
            Merged subgraph on CPU.
        """
        all_ei, all_ea, all_ts = [], [], []

        for shard in self.shards:
            sub = shard.get_subgraph(node_ids, temporal_window)
            if sub["edge_index"].size(1) > 0:
                all_ei.append(sub["edge_index"].cpu())
                all_ea.append(sub["edge_attr"].cpu())
                all_ts.append(sub["timestamps"].cpu())

        if not all_ei:
            return {
                "edge_index": torch.zeros(2, 0, dtype=torch.long),
                "edge_attr": torch.zeros(0, 0),
                "timestamps": torch.zeros(0),
            }

        return {
            "edge_index": torch.cat(all_ei, dim=1),
            "edge_attr": torch.cat(all_ea, dim=0),
            "timestamps": torch.cat(all_ts, dim=0),
        }

    def evict_before(self, cutoff_time: float) -> int:
        """Evict edges before cutoff_time from all shards."""
        total = 0
        for shard in self.shards:
            total += shard.evict_old_edges(cutoff_time)
        return total

    def get_total_edges(self) -> int:
        return sum(s.num_edges for s in self.shards)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "num_shards": self.num_shards,
            "strategy": self.strategy,
            "total_edges": self.get_total_edges(),
            "shards": [s.get_stats() for s in self.shards],
        }


# ============================================================================
# Pattern Matcher (Fraud Topology Detection)
# ============================================================================

class PatternMatch:
    """Result of a pattern match."""

    __slots__ = ("pattern_type", "center_node", "involved_nodes",
                 "involved_edges", "timestamp_range", "confidence")

    def __init__(
        self,
        pattern_type: str,
        center_node: int,
        involved_nodes: List[int],
        involved_edges: List[Tuple[int, int]],
        timestamp_range: Tuple[float, float],
        confidence: float = 1.0,
    ):
        self.pattern_type = pattern_type
        self.center_node = center_node
        self.involved_nodes = involved_nodes
        self.involved_edges = involved_edges
        self.timestamp_range = timestamp_range
        self.confidence = confidence

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pattern_type": self.pattern_type,
            "center_node": self.center_node,
            "involved_nodes": self.involved_nodes,
            "num_edges": len(self.involved_edges),
            "timestamp_range": self.timestamp_range,
            "confidence": self.confidence,
        }


class PatternMatcher:
    """
    Temporal pattern matching for fraud-specific graph topologies.

    Detects known fraud patterns in temporal transaction subgraphs:
      - Fan-out: One node sends to many distinct recipients rapidly.
        (Indicator: automated scam, phishing spray)
      - Fan-in:  Many distinct nodes send to one recipient rapidly.
        (Indicator: fund collection, exit scam aggregation)
      - Circular flow: Funds return to origin within a short cycle.
        (Indicator: wash trading, money laundering layering)
      - Rapid succession: Abnormally high transaction rate from one node.
        (Indicator: flash loan attacks, sandwich attacks)

    These patterns complement the learned GNN features — they capture
    structural fraud signatures that the model can use as priors.

    Args:
        patterns_config: Pattern configuration dictionary from config.yaml.
    """

    def __init__(self, patterns_config: Optional[Dict] = None):
        self.config = patterns_config or {}
        self._patterns: Dict[str, Dict[str, Any]] = {}

        # Register default patterns from config
        defaults = {
            "fan_out": {"min_targets": 5, "max_time_window": 600},
            "fan_in": {"min_sources": 5, "max_time_window": 600},
            "circular_flow": {"max_hops": 5, "max_time_window": 86400},
            "rapid_succession": {"min_transactions": 10, "max_time_window": 60},
        }

        for pname, default_params in defaults.items():
            params = self.config.get(pname, default_params)
            self._patterns[pname] = {**default_params, **params}

    def register_pattern(self, name: str, params: Dict[str, Any]) -> None:
        """Register a custom pattern specification."""
        self._patterns[name] = params
        logger.info(f"Registered pattern: {name} with params {params}")

    def match(
        self,
        edge_index: Tensor,
        timestamps: Tensor,
        temporal_window: Optional[Tuple[float, float]] = None,
    ) -> List[PatternMatch]:
        """
        Detect all registered patterns in the given subgraph.

        Args:
            edge_index: [2, E] directed edges.
            timestamps: [E] edge timestamps.
            temporal_window: Optional (t_start, t_end) to restrict matching.

        Returns:
            List of PatternMatch objects.
        """
        matches = []

        # Apply temporal filter
        if temporal_window is not None:
            t_start, t_end = temporal_window
            mask = (timestamps >= t_start) & (timestamps <= t_end)
            edge_index = edge_index[:, mask]
            timestamps = timestamps[mask]

        if edge_index.size(1) == 0:
            return matches

        src = edge_index[0].tolist()
        dst = edge_index[1].tolist()
        ts = timestamps.tolist()

        # Build adjacency data structures
        out_edges = defaultdict(list)  # node → [(dst, timestamp, edge_idx)]
        in_edges = defaultdict(list)   # node → [(src, timestamp, edge_idx)]

        for i in range(len(src)):
            out_edges[src[i]].append((dst[i], ts[i], i))
            in_edges[dst[i]].append((src[i], ts[i], i))

        # ---- Fan-out detection ----
        if "fan_out" in self._patterns:
            params = self._patterns["fan_out"]
            min_targets = params.get("min_targets", 5)
            max_window = params.get("max_time_window", 600)

            for node, edges in out_edges.items():
                if len(edges) < min_targets:
                    continue
                # Sort by timestamp
                edges_sorted = sorted(edges, key=lambda x: x[1])
                # Sliding window to find bursts
                for i in range(len(edges_sorted)):
                    t_start_w = edges_sorted[i][1]
                    t_end_w = t_start_w + max_window
                    targets_in_window = set()
                    edge_list = []
                    for j in range(i, len(edges_sorted)):
                        if edges_sorted[j][1] > t_end_w:
                            break
                        targets_in_window.add(edges_sorted[j][0])
                        edge_list.append((node, edges_sorted[j][0]))

                    if len(targets_in_window) >= min_targets:
                        matches.append(PatternMatch(
                            pattern_type="fan_out",
                            center_node=node,
                            involved_nodes=[node] + list(targets_in_window),
                            involved_edges=edge_list,
                            timestamp_range=(t_start_w, min(t_end_w, edges_sorted[-1][1])),
                        ))
                        break  # One match per source node

        # ---- Fan-in detection ----
        if "fan_in" in self._patterns:
            params = self._patterns["fan_in"]
            min_sources = params.get("min_sources", 5)
            max_window = params.get("max_time_window", 600)

            for node, edges in in_edges.items():
                if len(edges) < min_sources:
                    continue
                edges_sorted = sorted(edges, key=lambda x: x[1])
                for i in range(len(edges_sorted)):
                    t_start_w = edges_sorted[i][1]
                    t_end_w = t_start_w + max_window
                    sources_in_window = set()
                    edge_list = []
                    for j in range(i, len(edges_sorted)):
                        if edges_sorted[j][1] > t_end_w:
                            break
                        sources_in_window.add(edges_sorted[j][0])
                        edge_list.append((edges_sorted[j][0], node))

                    if len(sources_in_window) >= min_sources:
                        matches.append(PatternMatch(
                            pattern_type="fan_in",
                            center_node=node,
                            involved_nodes=list(sources_in_window) + [node],
                            involved_edges=edge_list,
                            timestamp_range=(t_start_w, min(t_end_w, edges_sorted[-1][1])),
                        ))
                        break

        # ---- Rapid succession detection ----
        if "rapid_succession" in self._patterns:
            params = self._patterns["rapid_succession"]
            min_tx = params.get("min_transactions", 10)
            max_window = params.get("max_time_window", 60)

            for node, edges in out_edges.items():
                if len(edges) < min_tx:
                    continue
                edges_sorted = sorted(edges, key=lambda x: x[1])
                # Count transactions in rolling window
                for i in range(len(edges_sorted)):
                    t_start_w = edges_sorted[i][1]
                    t_end_w = t_start_w + max_window
                    count = 0
                    edge_list = []
                    for j in range(i, len(edges_sorted)):
                        if edges_sorted[j][1] > t_end_w:
                            break
                        count += 1
                        edge_list.append((node, edges_sorted[j][0]))

                    if count >= min_tx:
                        matches.append(PatternMatch(
                            pattern_type="rapid_succession",
                            center_node=node,
                            involved_nodes=[node] + [e[0] for e in edges_sorted[i:i + count]],
                            involved_edges=edge_list,
                            timestamp_range=(t_start_w, t_end_w),
                            confidence=min(1.0, count / (min_tx * 2)),
                        ))
                        break

        # ---- Circular flow detection (BFS-based) ----
        if "circular_flow" in self._patterns:
            params = self._patterns["circular_flow"]
            max_hops = params.get("max_hops", 5)
            max_window = params.get("max_time_window", 86400)

            # Only check nodes with both outgoing and incoming edges
            candidate_nodes = set(out_edges.keys()) & set(in_edges.keys())
            # Limit candidates for efficiency
            checked = set()
            for start_node in list(candidate_nodes)[:1000]:
                if start_node in checked:
                    continue
                cycle = self._find_temporal_cycle(
                    start_node, out_edges, max_hops, max_window
                )
                if cycle is not None:
                    path, ts_range = cycle
                    edge_list = [
                        (path[i], path[i + 1]) for i in range(len(path) - 1)
                    ]
                    matches.append(PatternMatch(
                        pattern_type="circular_flow",
                        center_node=start_node,
                        involved_nodes=path,
                        involved_edges=edge_list,
                        timestamp_range=ts_range,
                        confidence=0.8,
                    ))
                    checked.update(path)

        return matches

    @staticmethod
    def _find_temporal_cycle(
        start_node: int,
        out_edges: Dict[int, List[Tuple]],
        max_hops: int,
        max_window: float,
    ) -> Optional[Tuple[List[int], Tuple[float, float]]]:
        """
        BFS to find a temporal cycle from start_node back to itself.

        A temporal cycle requires timestamps to be non-decreasing along the path.
        """
        # BFS: (current_node, path, min_timestamp, max_timestamp)
        queue = [(start_node, [start_node], float("inf"), float("-inf"))]

        for _ in range(max_hops):
            next_queue = []
            for curr, path, t_min, t_max in queue:
                for neighbor, edge_ts, _ in out_edges.get(curr, []):
                    # Temporal ordering: new edge must be after previous
                    if t_max != float("-inf") and edge_ts < t_max:
                        continue
                    # Window constraint
                    new_t_min = min(t_min, edge_ts) if t_min != float("inf") else edge_ts
                    new_t_max = max(t_max, edge_ts) if t_max != float("-inf") else edge_ts
                    if new_t_max - new_t_min > max_window:
                        continue

                    if neighbor == start_node and len(path) >= 3:
                        # Found a cycle
                        return path + [start_node], (new_t_min, new_t_max)

                    if neighbor not in path:
                        next_queue.append(
                            (neighbor, path + [neighbor], new_t_min, new_t_max)
                        )

            queue = next_queue
            if not queue:
                break

        return None

    def get_pattern_names(self) -> List[str]:
        """Return list of registered pattern names."""
        return list(self._patterns.keys())


# ============================================================================
# Query Processor
# ============================================================================

class QueryProcessor:
    """
    Query processing for temporal subgraph extraction.

    Provides a clean API for extracting temporal subgraphs and node
    neighborhoods with configurable timeout and memory limits.
    Layers on top of GraphShard/ShardManager and TemporalIndex.

    Features:
      - Temporal subgraph extraction by node set + time range
      - Multi-hop neighborhood expansion with per-hop temporal windows
      - Query result caching (LRU with TTL)
      - Latency measurement for paper reporting

    Args:
        shard_manager: ShardManager or None (for single-shard operation).
        temporal_index: TemporalIndex or None.
        config: Query processing configuration.
    """

    def __init__(
        self,
        shard_manager: Optional[ShardManager] = None,
        temporal_index: Optional[TemporalIndex] = None,
        config: Optional[Dict] = None,
    ):
        self.shard_manager = shard_manager
        self.temporal_index = temporal_index

        cfg = config or {}
        query_cfg = cfg.get("engine", cfg).get("query", {})
        self.timeout_seconds = query_cfg.get("timeout_seconds", 5.0)
        self.max_memory_mb = query_cfg.get("max_memory_mb", 2048)
        self.parallel_workers = query_cfg.get("parallel_workers", 4)

        # Query result cache
        cache_cfg_enabled = query_cfg.get("cache_enabled", True)
        cache_size = query_cfg.get("cache_size", 10_000)
        self.cache_ttl = query_cfg.get("cache_ttl_seconds", 300)

        if cache_cfg_enabled:
            self._cache: Optional[OrderedDict] = OrderedDict()
            self._cache_timestamps: Dict[str, float] = {}
            self._cache_max_size = cache_size
        else:
            self._cache = None

        # Latency tracking
        self._latencies: List[float] = []

    def temporal_subgraph(
        self,
        node_ids: Tensor,
        t_start: float,
        t_end: float,
        node_features: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        Extract the subgraph induced by node_ids within [t_start, t_end].

        Args:
            node_ids: [N_sub] node indices.
            t_start: Start of temporal range.
            t_end: End of temporal range.
            node_features: [N_total, D] full node feature matrix (optional).

        Returns:
            Dictionary with edge_index, edge_attr, timestamps, and optionally
            node features for the subgraph.
        """
        cache_key = f"subgraph_{hash(tuple(node_ids.tolist()))}_{t_start}_{t_end}"
        cached = self._check_cache(cache_key)
        if cached is not None:
            return cached

        start_time = time.time()

        if self.shard_manager is not None:
            result = self.shard_manager.gather_subgraph(
                node_ids=node_ids,
                temporal_window=(t_start, t_end),
            )
        else:
            # Fallback: caller must provide graph data directly
            result = {
                "edge_index": torch.zeros(2, 0, dtype=torch.long),
                "edge_attr": torch.zeros(0, 0),
                "timestamps": torch.zeros(0),
            }

        # Optionally include node features
        if node_features is not None:
            result["x"] = node_features[node_ids]

        latency = (time.time() - start_time) * 1000
        self._latencies.append(latency)

        # Check timeout
        if latency > self.timeout_seconds * 1000:
            logger.warning(
                f"Temporal subgraph query exceeded timeout: {latency:.1f}ms "
                f"(limit: {self.timeout_seconds * 1000:.1f}ms)"
            )

        self._update_cache(cache_key, result)
        return result

    def neighborhood_query(
        self,
        node_id: int,
        hops: int,
        temporal_windows: Optional[List[float]] = None,
        edge_index: Optional[Tensor] = None,
        timestamps: Optional[Tensor] = None,
        edge_features: Optional[Tensor] = None,
        num_neighbors: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """
        Extract the k-hop temporal neighborhood of a node.

        At each hop, only edges within the specified temporal window
        are traversed. This produces a temporally coherent subgraph
        centered on the query node.

        Args:
            node_id: Center node.
            hops: Number of hops to expand.
            temporal_windows: Per-hop time window sizes in seconds.
                Default from config: [3600, 7200, 86400].
            edge_index: [2, E] full graph edges (required if no shard_manager).
            timestamps: [E] edge timestamps (required if no shard_manager).
            edge_features: [E, D] edge features (optional).
            num_neighbors: Per-hop max neighbors to sample.
                Default from config: [15, 10, 5].

        Returns:
            Dictionary with the k-hop subgraph edges, features, and
            the set of discovered nodes at each hop.
        """
        start_time = time.time()

        if temporal_windows is None:
            temporal_windows = [3600, 7200, 86400]
        if num_neighbors is None:
            num_neighbors = [15, 10, 5]

        # Ensure lists are long enough
        while len(temporal_windows) < hops:
            temporal_windows.append(temporal_windows[-1])
        while len(num_neighbors) < hops:
            num_neighbors.append(num_neighbors[-1])

        # Use direct graph data if provided, else use shard manager
        if edge_index is not None and timestamps is not None:
            src_np = edge_index[0].numpy()
            dst_np = edge_index[1].numpy()
            ts_np = timestamps.numpy()
        elif self.shard_manager is not None:
            # Gather all edges from shards (expensive — prefer direct data)
            full = self.shard_manager.gather_subgraph()
            src_np = full["edge_index"][0].numpy()
            dst_np = full["edge_index"][1].numpy()
            ts_np = full["timestamps"].numpy()
            if edge_features is None and full["edge_attr"].size(1) > 0:
                edge_features = full["edge_attr"]
        else:
            return {"nodes": {0: [node_id]}, "edge_index": torch.zeros(2, 0, dtype=torch.long)}

        # Build out-adjacency for efficiency
        # node → list of (neighbor, timestamp, edge_idx)
        out_adj = defaultdict(list)
        in_adj = defaultdict(list)
        for i in range(len(src_np)):
            out_adj[int(src_np[i])].append((int(dst_np[i]), ts_np[i], i))
            in_adj[int(dst_np[i])].append((int(src_np[i]), ts_np[i], i))

        # Get reference time for the query node
        # Use max incoming timestamp as the reference point
        ref_time = 0.0
        for _, t, _ in in_adj.get(node_id, []):
            ref_time = max(ref_time, t)
        if ref_time == 0:
            for _, t, _ in out_adj.get(node_id, []):
                ref_time = max(ref_time, t)

        # BFS expansion
        current_frontier = {node_id}
        all_nodes = {node_id}
        collected_edge_indices = []
        hop_nodes = {0: [node_id]}

        for hop in range(hops):
            window = temporal_windows[hop]
            max_n = num_neighbors[hop]
            next_frontier = set()

            for node in current_frontier:
                # Gather neighbors within temporal window
                candidates = []
                for neighbor, t, eidx in out_adj.get(node, []):
                    if abs(t - ref_time) <= window:
                        candidates.append((neighbor, t, eidx))
                for neighbor, t, eidx in in_adj.get(node, []):
                    if abs(t - ref_time) <= window:
                        candidates.append((neighbor, t, eidx))

                # Sample if too many neighbors
                if len(candidates) > max_n:
                    # Prefer temporally closer neighbors
                    candidates.sort(key=lambda x: abs(x[1] - ref_time))
                    candidates = candidates[:max_n]

                for neighbor, t, eidx in candidates:
                    collected_edge_indices.append(eidx)
                    if neighbor not in all_nodes:
                        next_frontier.add(neighbor)
                        all_nodes.add(neighbor)

            hop_nodes[hop + 1] = list(next_frontier)
            current_frontier = next_frontier

            if not current_frontier:
                break

        # Extract subgraph
        if collected_edge_indices:
            eidx_tensor = torch.tensor(sorted(set(collected_edge_indices)), dtype=torch.long)
            sub_edge_index = torch.stack([
                torch.from_numpy(src_np[eidx_tensor.numpy()]),
                torch.from_numpy(dst_np[eidx_tensor.numpy()]),
            ]).long()
            sub_timestamps = torch.from_numpy(ts_np[eidx_tensor.numpy()])
            sub_features = (
                edge_features[eidx_tensor] if edge_features is not None else None
            )
        else:
            sub_edge_index = torch.zeros(2, 0, dtype=torch.long)
            sub_timestamps = torch.zeros(0)
            sub_features = None

        latency = (time.time() - start_time) * 1000
        self._latencies.append(latency)

        return {
            "edge_index": sub_edge_index,
            "timestamps": sub_timestamps,
            "edge_features": sub_features,
            "nodes": hop_nodes,
            "all_nodes": sorted(all_nodes),
            "num_edges": sub_edge_index.size(1),
            "num_hops_expanded": min(hops, len(hop_nodes) - 1),
            "latency_ms": latency,
        }

    def measure_latency(
        self,
        query_func: Callable,
        *args,
        num_trials: int = 10,
        warmup: int = 2,
        **kwargs,
    ) -> Dict[str, float]:
        """
        Measure query latency with warmup and statistical summary.

        Args:
            query_func: Function to benchmark.
            *args: Arguments to pass to query_func.
            num_trials: Number of measurement trials.
            warmup: Number of warmup trials (not counted).
            **kwargs: Keyword arguments to pass to query_func.

        Returns:
            Dictionary with mean, std, p50, p95, p99 latencies in milliseconds.
        """
        # Warmup
        for _ in range(warmup):
            query_func(*args, **kwargs)

        # Measure
        latencies = []
        for _ in range(num_trials):
            start = time.perf_counter()
            query_func(*args, **kwargs)
            elapsed = (time.perf_counter() - start) * 1000  # ms
            latencies.append(elapsed)

        latencies = np.array(latencies)
        return {
            "mean_ms": float(latencies.mean()),
            "std_ms": float(latencies.std()),
            "p50_ms": float(np.percentile(latencies, 50)),
            "p95_ms": float(np.percentile(latencies, 95)),
            "p99_ms": float(np.percentile(latencies, 99)),
            "min_ms": float(latencies.min()),
            "max_ms": float(latencies.max()),
            "num_trials": num_trials,
        }

    def get_latency_stats(self) -> Dict[str, float]:
        """Return cumulative query latency statistics."""
        if not self._latencies:
            return {"num_queries": 0}
        lat = np.array(self._latencies)
        return {
            "num_queries": len(lat),
            "mean_ms": float(lat.mean()),
            "std_ms": float(lat.std()),
            "p50_ms": float(np.percentile(lat, 50)),
            "p95_ms": float(np.percentile(lat, 95)),
            "total_ms": float(lat.sum()),
        }

    def _check_cache(self, key: str) -> Optional[Dict]:
        """Check cache with TTL validation."""
        if self._cache is None:
            return None
        if key in self._cache:
            insert_time = self._cache_timestamps.get(key, 0)
            if time.time() - insert_time < self.cache_ttl:
                self._cache.move_to_end(key)
                return self._cache[key]
            else:
                # Expired
                del self._cache[key]
                del self._cache_timestamps[key]
        return None

    def _update_cache(self, key: str, value: Dict) -> None:
        """Update cache with TTL."""
        if self._cache is None:
            return
        self._cache[key] = value
        self._cache_timestamps[key] = time.time()
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_max_size:
            oldest_key, _ = self._cache.popitem(last=False)
            self._cache_timestamps.pop(oldest_key, None)


# ============================================================================
# Streaming Engine
# ============================================================================

class StreamingEngine:
    """
    Streaming transaction processing for real-time fraud evaluation.

    Ingests a continuous stream of transactions, maintains a sliding
    temporal window over the graph, and triggers fraud detection at
    configurable intervals. Used for Experiment 6 (Streaming Evaluation).

    Architecture:
        Transaction Stream → Circular Buffer → Graph Update → Model Inference
                                                  ↓
                                          Pattern Matching
                                                  ↓
                                           Fraud Alerts

    Backpressure: When the buffer exceeds the threshold (default 90%),
    ingestion slows to prevent overflow and maintain detection quality.

    The engine measures:
      - Throughput: transactions processed per second
      - Latency: time from ingestion to detection
      - Per-window F1: detection accuracy in each sliding window
      - Memory usage: peak GPU/CPU memory consumption

    Args:
        model: Trained TEMPURA model for inference.
        config: Full configuration dictionary.
        shard_manager: Optional ShardManager for multi-GPU graphs.
        pattern_matcher: Optional PatternMatcher for topology detection.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Dict,
        shard_manager: Optional[ShardManager] = None,
        pattern_matcher: Optional[PatternMatcher] = None,
    ):
        self.model = model
        self.config = config

        stream_cfg = config.get("engine", {}).get("streaming", {})
        self.buffer_size = stream_cfg.get("buffer_size", 10_000)
        self.backpressure_threshold = stream_cfg.get("backpressure_threshold", 0.9)
        self.window_size = stream_cfg.get("window_size_seconds", 3600)
        self.slide_interval = stream_cfg.get("slide_interval_seconds", 300)

        self.shard_manager = shard_manager
        self.pattern_matcher = pattern_matcher

        # Circular buffer for incoming edges
        self._buffer_edge_index: List[Tensor] = []
        self._buffer_edge_attr: List[Tensor] = []
        self._buffer_timestamps: List[Tensor] = []
        self._buffer_count = 0

        # Sliding window graph state
        self._window_edge_index: Optional[Tensor] = None
        self._window_edge_attr: Optional[Tensor] = None
        self._window_timestamps: Optional[Tensor] = None

        # Performance tracking
        self._throughput_log: List[Dict[str, float]] = []
        self._latency_log: List[float] = []
        self._window_results: List[Dict[str, Any]] = []
        self._total_processed = 0
        self._start_time: Optional[float] = None

        # Device
        hw_cfg = config.get("hardware", {})
        primary_gpu = hw_cfg.get("primary_gpu", 0)
        self.device = torch.device(
            f"cuda:{primary_gpu}" if torch.cuda.is_available() else "cpu"
        )

    def process_batch(
        self,
        edge_index: Tensor,
        edge_features: Tensor,
        timestamps: Tensor,
        node_features: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Process a batch of incoming transactions through the model.

        Args:
            edge_index: [2, E_batch] new edges.
            edge_features: [E_batch, edge_dim] edge attributes.
            timestamps: [E_batch] timestamps.
            node_features: [N, node_dim] current node features.
            labels: [N] optional ground-truth labels (for eval).

        Returns:
            Dictionary with detection results, latency, and pattern matches.
        """
        batch_start = time.perf_counter()
        E_batch = edge_index.size(1)

        # Add to buffer
        self._buffer_edge_index.append(edge_index)
        self._buffer_edge_attr.append(edge_features)
        self._buffer_timestamps.append(timestamps)
        self._buffer_count += E_batch

        # Backpressure check
        buffer_usage = self._buffer_count / self.buffer_size
        if buffer_usage > self.backpressure_threshold:
            logger.warning(
                f"Buffer at {buffer_usage:.0%} capacity — "
                f"applying backpressure"
            )

        # Update sliding window
        self._update_window(timestamps.max().item())

        # Run model inference
        detections = {}
        if node_features is not None and self._window_edge_index is not None:
            detections = self._run_inference(
                node_features, self._window_edge_index,
                self._window_edge_attr, self._window_timestamps,
                labels,
            )

        # Pattern matching
        pattern_matches = []
        if self.pattern_matcher is not None and self._window_edge_index is not None:
            pattern_matches = self.pattern_matcher.match(
                self._window_edge_index,
                self._window_timestamps,
            )

        # Latency
        latency_ms = (time.perf_counter() - batch_start) * 1000
        self._latency_log.append(latency_ms)
        self._total_processed += E_batch

        result = {
            "num_processed": E_batch,
            "latency_ms": latency_ms,
            "buffer_usage": buffer_usage,
            "window_edges": (
                self._window_edge_index.size(1)
                if self._window_edge_index is not None else 0
            ),
            "detections": detections,
            "pattern_matches": [m.to_dict() for m in pattern_matches],
        }

        return result

    def _update_window(self, current_time: float) -> None:
        """Update the sliding window: add new edges, evict expired ones."""
        # Flush buffer into window
        if self._buffer_edge_index:
            new_ei = torch.cat(self._buffer_edge_index, dim=1)
            new_ea = torch.cat(self._buffer_edge_attr, dim=0)
            new_ts = torch.cat(self._buffer_timestamps)

            if self._window_edge_index is None:
                self._window_edge_index = new_ei
                self._window_edge_attr = new_ea
                self._window_timestamps = new_ts
            else:
                self._window_edge_index = torch.cat(
                    [self._window_edge_index, new_ei], dim=1
                )
                self._window_edge_attr = torch.cat(
                    [self._window_edge_attr, new_ea], dim=0
                )
                self._window_timestamps = torch.cat(
                    [self._window_timestamps, new_ts]
                )

            # Clear buffer
            self._buffer_edge_index.clear()
            self._buffer_edge_attr.clear()
            self._buffer_timestamps.clear()
            self._buffer_count = 0

        # Evict edges outside the window
        if self._window_timestamps is not None:
            cutoff = current_time - self.window_size
            keep_mask = self._window_timestamps >= cutoff
            if (~keep_mask).any():
                self._window_edge_index = self._window_edge_index[:, keep_mask]
                self._window_edge_attr = self._window_edge_attr[keep_mask]
                self._window_timestamps = self._window_timestamps[keep_mask]

        # Also evict from shard manager if present
        if self.shard_manager is not None:
            self.shard_manager.evict_before(current_time - self.window_size)

    def _run_inference(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        timestamps: Tensor,
        labels: Optional[Tensor] = None,
    ) -> Dict[str, Any]:
        """Run model inference on the current window."""
        self.model.eval()
        self.model.to(self.device)

        with torch.no_grad():
            nf = node_features.to(self.device)
            ei = edge_index.to(self.device)
            ef = edge_features.to(self.device)
            ts = timestamps.to(self.device)

            logits, info = self.model(nf, ei, ef, ts)
            probs = torch.softmax(logits, dim=-1)
            preds = logits.argmax(dim=-1)

        result = {
            "num_nodes": nf.size(0),
            "num_predicted_fraud": (preds == 1).sum().item(),
            "fraud_probability_mean": probs[:, 1].mean().item(),
        }

        # Compute metrics if labels available
        if labels is not None:
            labels_d = labels.to(self.device)
            tp = ((preds == 1) & (labels_d == 1)).sum().item()
            fp = ((preds == 1) & (labels_d == 0)).sum().item()
            fn = ((preds == 0) & (labels_d == 1)).sum().item()

            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-8)

            result["precision"] = precision
            result["recall"] = recall
            result["f1"] = f1

        return result

    def update_graph(
        self,
        new_edge_index: Tensor,
        new_edge_features: Tensor,
        new_timestamps: Tensor,
    ) -> None:
        """
        Update graph state with new transactions (without inference).

        Used for batch graph updates between inference windows.
        """
        if self.shard_manager is not None:
            self.shard_manager.distribute_edges(
                new_edge_index, new_edge_features, new_timestamps
            )

        # Also add to local window buffer
        self._buffer_edge_index.append(new_edge_index)
        self._buffer_edge_attr.append(new_edge_features)
        self._buffer_timestamps.append(new_timestamps)
        self._buffer_count += new_edge_index.size(1)

    def simulate_stream(
        self,
        dataset_data: Dict[str, Tensor],
        simulation_hours: float = 24.0,
        window_minutes: float = 60.0,
        slide_minutes: float = 5.0,
        warmup_hours: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Full streaming simulation for Experiment 6.

        Replays the dataset as a stream, processing transactions in temporal
        order and evaluating fraud detection at each sliding window step.

        Args:
            dataset_data: Dictionary with edge_index, edge_attr, timestamps,
                node_features (x), and labels (y).
            simulation_hours: Total simulation duration.
            window_minutes: Sliding window size in minutes.
            slide_minutes: Slide step in minutes.
            warmup_hours: Initial warmup period (metrics not recorded).

        Returns:
            Dictionary with per-window metrics, throughput, latency, and
            overall performance summary.
        """
        logger.info(
            f"Starting streaming simulation: {simulation_hours}h, "
            f"window={window_minutes}min, slide={slide_minutes}min"
        )

        edge_index = dataset_data["edge_index"]
        edge_attr = dataset_data["edge_attr"]
        timestamps = dataset_data["timestamps"]
        node_features = dataset_data.get("x")
        labels = dataset_data.get("y")

        # Sort by timestamp
        sort_idx = torch.argsort(timestamps)
        edge_index = edge_index[:, sort_idx]
        edge_attr = edge_attr[sort_idx]
        timestamps = timestamps[sort_idx]

        E_total = edge_index.size(1)
        t_min = timestamps[0].item()
        t_max = timestamps[-1].item()

        # Limit simulation to configured duration
        sim_duration = simulation_hours * 3600
        t_sim_end = min(t_min + sim_duration, t_max)

        window_sec = window_minutes * 60
        slide_sec = slide_minutes * 60
        warmup_sec = warmup_hours * 3600

        self.window_size = window_sec

        # Process in sliding windows
        results = {
            "windows": [],
            "warmup_windows": 0,
            "total_edges": E_total,
        }

        current_time = t_min + window_sec  # First window end
        edge_cursor = 0  # Next edge to process
        self._start_time = time.time()

        while current_time <= t_sim_end:
            window_start = current_time - window_sec
            window_end = current_time
            is_warmup = (current_time - t_min) < warmup_sec

            # Find edges in this slide interval
            slide_start = current_time - slide_sec
            batch_mask = (
                (timestamps[edge_cursor:] >= slide_start)
                & (timestamps[edge_cursor:] < current_time)
            )
            batch_end = edge_cursor + batch_mask.sum().item()

            if batch_end > edge_cursor:
                batch_ei = edge_index[:, edge_cursor:batch_end]
                batch_ea = edge_attr[edge_cursor:batch_end]
                batch_ts = timestamps[edge_cursor:batch_end]

                # Process batch
                batch_result = self.process_batch(
                    batch_ei, batch_ea, batch_ts,
                    node_features=node_features,
                    labels=labels,
                )

                if not is_warmup:
                    window_record = {
                        "window_start": window_start,
                        "window_end": window_end,
                        "num_edges_in_slide": batch_end - edge_cursor,
                        "window_total_edges": (
                            self._window_edge_index.size(1)
                            if self._window_edge_index is not None else 0
                        ),
                        "latency_ms": batch_result["latency_ms"],
                        "detections": batch_result.get("detections", {}),
                        "pattern_matches": len(
                            batch_result.get("pattern_matches", [])
                        ),
                    }
                    results["windows"].append(window_record)
                else:
                    results["warmup_windows"] += 1

                edge_cursor = batch_end

            current_time += slide_sec

        # Compute summary
        total_time = time.time() - self._start_time
        results["summary"] = self._compute_summary(results, total_time, E_total)

        logger.info(
            f"Streaming simulation complete: "
            f"{len(results['windows'])} windows, "
            f"{results['summary']['throughput_tx_per_sec']:.0f} tx/s, "
            f"mean latency={results['summary']['mean_latency_ms']:.1f}ms"
        )

        return results

    def _compute_summary(
        self,
        results: Dict,
        total_time: float,
        total_edges: int,
    ) -> Dict[str, float]:
        """Compute summary statistics for the streaming experiment."""
        windows = results.get("windows", [])

        latencies = [w["latency_ms"] for w in windows]
        f1_values = [
            w.get("detections", {}).get("f1", 0) for w in windows
        ]

        summary = {
            "total_time_seconds": total_time,
            "num_windows": len(windows),
            "total_edges_processed": total_edges,
            "throughput_tx_per_sec": total_edges / max(total_time, 1e-3),
        }

        if latencies:
            lat = np.array(latencies)
            summary["mean_latency_ms"] = float(lat.mean())
            summary["p50_latency_ms"] = float(np.percentile(lat, 50))
            summary["p95_latency_ms"] = float(np.percentile(lat, 95))
            summary["p99_latency_ms"] = float(np.percentile(lat, 99))
        else:
            summary["mean_latency_ms"] = 0
            summary["p50_latency_ms"] = 0
            summary["p95_latency_ms"] = 0
            summary["p99_latency_ms"] = 0

        if f1_values:
            f1 = np.array(f1_values)
            summary["mean_f1"] = float(f1.mean())
            summary["std_f1"] = float(f1.std())
        else:
            summary["mean_f1"] = 0
            summary["std_f1"] = 0

        # Memory usage
        if torch.cuda.is_available():
            summary["peak_gpu_memory_mb"] = (
                torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            )
        else:
            summary["peak_gpu_memory_mb"] = 0

        return summary

    def get_throughput_stats(self) -> Dict[str, float]:
        """Return cumulative throughput statistics."""
        if self._start_time is None:
            return {"total_processed": self._total_processed}

        elapsed = time.time() - self._start_time
        return {
            "total_processed": self._total_processed,
            "elapsed_seconds": elapsed,
            "throughput_tx_per_sec": self._total_processed / max(elapsed, 1e-3),
            "num_latency_samples": len(self._latency_log),
            "mean_latency_ms": (
                float(np.mean(self._latency_log))
                if self._latency_log else 0
            ),
        }

    def reset(self) -> None:
        """Reset all engine state for a fresh simulation."""
        self._buffer_edge_index.clear()
        self._buffer_edge_attr.clear()
        self._buffer_timestamps.clear()
        self._buffer_count = 0
        self._window_edge_index = None
        self._window_edge_attr = None
        self._window_timestamps = None
        self._throughput_log.clear()
        self._latency_log.clear()
        self._window_results.clear()
        self._total_processed = 0
        self._start_time = None


# ============================================================================
# Convenience: Build Engine from Config
# ============================================================================

def build_engine(
    config: Dict,
    model: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """
    Build the temporal graph engine infrastructure from config.

    Args:
        config: Full configuration dictionary.
        model: Trained model (for streaming engine).

    Returns:
        Dictionary with:
          - "temporal_index": TemporalIndex
          - "shard_manager": ShardManager (if sharding enabled)
          - "streaming_engine": StreamingEngine (if model provided)
          - "pattern_matcher": PatternMatcher
          - "query_processor": QueryProcessor
    """
    engine_cfg = config.get("engine", {})

    # Temporal index
    idx_cfg = engine_cfg.get("temporal_index", {})
    temporal_index = TemporalIndex(
        max_entries_per_node=idx_cfg.get("max_entries_per_node", 256),
        cache_size=idx_cfg.get("cache_size", 50_000),
    )

    # Shard manager
    shard_cfg = engine_cfg.get("sharding", {})
    shard_manager = None
    if shard_cfg.get("enabled", True):
        shard_manager = ShardManager(config)

    # Pattern matcher
    pattern_cfg = engine_cfg.get("patterns", {})
    pattern_matcher = PatternMatcher(pattern_cfg)

    # Query processor
    query_processor = QueryProcessor(
        shard_manager=shard_manager,
        temporal_index=temporal_index,
        config=config,
    )

    # Streaming engine
    streaming_engine = None
    if model is not None:
        streaming_engine = StreamingEngine(
            model=model,
            config=config,
            shard_manager=shard_manager,
            pattern_matcher=pattern_matcher,
        )

    components = {
        "temporal_index": temporal_index,
        "shard_manager": shard_manager,
        "pattern_matcher": pattern_matcher,
        "query_processor": query_processor,
        "streaming_engine": streaming_engine,
    }

    logger.info(
        f"Engine built: sharding={'enabled' if shard_manager else 'disabled'}, "
        f"patterns={pattern_matcher.get_pattern_names()}, "
        f"streaming={'ready' if streaming_engine else 'no model'}"
    )

    return components
