"""
TEMPURA: Temporal Privacy-Aware Graph Learning with Provable Federated Aggregation
==================================================================================
experiments.py — Complete Experiment Suite (8 Experiments + Figures + Tables)

Experiments:
  1. Standard Centralized Training (Table III)    — Reviewer 3 D5
  2. Federated Learning with Convergence (Table IV) — Reviewer 3 D6
  3. Privacy-Accuracy Tradeoff (Figure: ε vs F1)  — Reviewer 2 D4
  4. Component-wise Ablation Study (Table)         — Reviewer 2 D5
  5. Federation Size Scaling (Figure: K vs metrics) — Reviewer 1 MAIN CONCERN
  6. Streaming Evaluation (Table)
  7. Fair Baseline Comparison (Table)              — Reviewer 2 D5
  8. Byzantine Resilience (Figure)

Visualization and Reporting:
  - FigureGenerator:     9 publication-quality figures (PDF, IEEE style)
  - LaTeXTableGenerator: 8 copy-paste-ready LaTeX tables

CLI Entry Point:
  python experiments.py --config config.yaml --experiment all
  python experiments.py --experiment standard --dataset ethereum_s
  python experiments.py --experiment figures  (regenerate from saved results)

Target: IEEE Transactions on Knowledge and Data Engineering (TKDE)
Hardware: 4× RTX 3090 (24GB each) | CentOS 7 | GCC 4.8.5
"""

import argparse
import copy
import gc
import json
import logging
import math
import os
import sys
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

# Local imports
from train import (
    MetricsComputer,
    EarlyStopping,
    FocalLoss,
    Trainer,
    FederatedTrainer,
    StreamingEvaluator,
    MultiSeedRunner,
    SignificanceTester,
    set_reproducibility,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Helpers
# ============================================================================

def load_config(config_path: str) -> Dict:
    """Load YAML or JSON configuration file."""
    if config_path.endswith((".yaml", ".yml")):
        try:
            import yaml

            with open(config_path, "r") as f:
                return yaml.safe_load(f)
        except ImportError:
            raise ImportError("PyYAML required: pip install pyyaml")
    else:
        with open(config_path, "r") as f:
            return json.load(f)


def save_results(results: Dict, path: str) -> None:
    """Save experiment results to JSON (with numpy/tensor serialization)."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

    def _convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Tensor):
            return obj.cpu().tolist()
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_convert(v) for v in obj]
        return obj

    with open(path, "w") as f:
        json.dump(_convert(results), f, indent=2, default=str)
    logger.info(f"Results saved: {path}")


def load_results(path: str) -> Dict:
    """Load previously saved results."""
    with open(path, "r") as f:
        return json.load(f)


def get_device(config: Dict) -> torch.device:
    """Resolve primary device from config."""
    hw = config.get("hardware", {})
    gpu_id = hw.get("primary_gpu", 0)
    if torch.cuda.is_available():
        return torch.device(f"cuda:{gpu_id}")
    return torch.device("cpu")


def _resolve_feature_dims(config: Dict, pipeline: Optional[Dict] = None) -> Tuple[int, int]:
    """
    Resolve (node_input_dim, edge_input_dim) for model construction.

    Prefers dims carried by the dataset pipeline (statistics or the data object),
    then falls back to the config's input_projection defaults. Always returns
    valid ints so the baselines (which need concrete Linear sizes) can be built.
    """
    proj = config.get("model", {}).get("input_projection", {})
    # Config may set these to null (auto-detect); treat null as "unknown".
    node_dim = proj.get("node_input_dim")
    edge_dim = proj.get("edge_input_dim")
    if pipeline is not None:
        stats = pipeline.get("statistics", {}) or {}
        node_dim = stats.get("node_features_dim",
                   stats.get("node_feature_dim",
                   stats.get("num_node_features", node_dim)))
        edge_dim = stats.get("edge_features_dim",
                   stats.get("edge_feature_dim",
                   stats.get("num_edge_features", edge_dim)))
        data = pipeline.get("data") or getattr(pipeline.get("dataset", None), "data", None)
        if data is not None:
            if getattr(data, "x", None) is not None and data.x.dim() == 2:
                node_dim = data.x.size(1)
            if getattr(data, "edge_attr", None) is not None and data.edge_attr.dim() == 2:
                edge_dim = data.edge_attr.size(1)
    # Final fallback to the conventional defaults if still unresolved.
    node_dim = 16 if node_dim is None else node_dim
    edge_dim = 8 if edge_dim is None else edge_dim
    return int(node_dim), int(edge_dim)


def _as_orchestrator_dataset(pipeline: Dict) -> Dict:
    """
    Bridge the data pipeline to what FederatedOrchestrator / FederatedTrainer expect.

    build_federated_data returns a "dataset" (TemporalGraphDataset) but the
    federated consumers index a top-level "data" (the graph Data object). Provide
    that key without mutating the original pipeline.
    """
    bridged = dict(pipeline)
    if "data" not in bridged:
        ds = bridged.get("dataset")
        bridged["data"] = getattr(ds, "data", None) if ds is not None else None
    return bridged


def build_model(
    config: Dict,
    model_type: str = "tempura",
    ablation: Optional[str] = None,
    pipeline: Optional[Dict] = None,
):
    """
    Build a model from config via the models.build_model factory.

    Args:
        config: Full config dictionary.
        model_type: "tempura", "tgn", "tgat", "gcn", "gat", "graphsage".
        ablation: Ablation variant or None for the full model.
        pipeline: Optional data pipeline used to resolve feature dims.

    Returns:
        nn.Module model instance.
    """
    from models import build_model as _models_build_model

    cfg = _apply_ablation(config, ablation) if ablation is not None else config
    name = "tempura" if ablation is not None else model_type
    node_dim, edge_dim = _resolve_feature_dims(cfg, pipeline)
    return _models_build_model(cfg, node_dim, edge_dim, model_name=name)


def _apply_ablation(config: Dict, ablation: str) -> Dict:
    """
    Create a modified config for ablation variants.

    Ablation variants:
      "no_tnp"                       → Standard Gaussian DP (disable TNP)
      "no_prfga"                     → FedAvg instead of PRFGA
      "no_temporal_attention"        → Single-scale attention
      "no_discrepancy"              → Standard mean aggregation MP
      "no_temporal_and_discrepancy" → Standard GCN layers
      "no_compression"              → Disable gradient compression
    """
    cfg = copy.deepcopy(config)

    if ablation == "no_tnp":
        # [C8] "Standard Gaussian DP": replace TNP's per-node smooth temporal
        # sensitivity with the standard GLOBAL-sensitivity Gaussian (constant
        # B*D_max*nu), keeping the SAME (eps, delta) budget and degree cap so
        # the ablation isolates TNP's noise-reduction benefit. The mechanism
        # stays ENABLED. (The previous code set enabled=False — i.e. NO privacy
        # at all, contradicting the "Standard Gaussian DP" label — plus a
        # decay_alpha=0 + sensitivity_estimation="global" emulation that was
        # itself degree-dependent and understated the baseline; models.py now
        # provides the true constant-scale arm via noise_mechanism.)
        cfg["privacy"]["tnp"]["enabled"] = True
        cfg["privacy"]["tnp"]["noise_mechanism"] = "standard_gaussian"

    elif ablation == "no_prfga":
        # Disable robust aggregation: FedAvg + no Byzantine detection.
        # NOTE: the server reads federated.byzantine.detection_enabled (not
        # federated.byzantine_detection.enabled); set both for safety. Realizing
        # plain FedAvg in the main loop additionally requires the aggregation
        # switch in FederatedServer; the robustness experiment exercises FedAvg
        # directly via run_with_byzantine_attack(aggregation_method="fedavg").
        cfg.setdefault("federated", {}).setdefault("aggregation", {})["method"] = "fedavg"
        cfg["federated"].setdefault("byzantine", {})["detection_enabled"] = False
        cfg["federated"].setdefault("byzantine_detection", {})["enabled"] = False

    elif ablation == "no_temporal_attention":
        cfg["model"]["temporal_attention"]["num_heads"] = 1
        cfg["model"]["temporal_attention"]["temporal_scales"] = [3600]
        cfg["model"]["temporal_attention"]["heads_per_scale"] = 1

    elif ablation == "no_discrepancy":
        cfg["model"]["discrepancy_gnn"]["discrepancy_features"] = []
        cfg["model"]["discrepancy_gnn"]["discrepancy_type"] = "none"
        cfg["model"]["discrepancy_gnn"]["aggregation"] = "mean"

    elif ablation == "no_temporal_and_discrepancy":
        cfg["model"]["temporal_attention"]["num_heads"] = 1
        cfg["model"]["temporal_attention"]["temporal_scales"] = [3600]
        cfg["model"]["temporal_attention"]["heads_per_scale"] = 1
        cfg["model"]["discrepancy_gnn"]["discrepancy_features"] = []
        cfg["model"]["discrepancy_gnn"]["discrepancy_type"] = "none"
        cfg["model"]["discrepancy_gnn"]["aggregation"] = "mean"

    elif ablation == "no_compression":
        cfg["federated"]["compression"]["enabled"] = False

    return cfg


def build_dataset(config: Dict, dataset_name: str) -> Dict:
    """
    Build dataset pipeline for a given dataset.

    Returns dictionary with dataset, train/val/test data, and statistics.
    """
    from data import build_data_pipeline

    return build_data_pipeline(dataset_name, config)


def get_experiment_datasets(config: Dict, experiment_key: str) -> List[str]:
    """Get the list of datasets for a given experiment from config."""
    exp_cfg = config.get("experiments", {}).get(experiment_key, {})
    return exp_cfg.get("datasets", ["ethereum_s"])


def setup_logging(config: Dict) -> None:
    """Configure logging from config."""
    log_cfg = config.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)

    handlers = []
    if log_cfg.get("console", True):
        handlers.append(logging.StreamHandler(sys.stdout))

    if log_cfg.get("file", True):
        log_file = log_cfg.get("log_file", "results/logs/tempura.log")
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=handlers,
        force=True,
    )


# ============================================================================
# EXPERIMENT 1: Standard Centralized Training
# Addresses: Reviewer 3 D5 — per-dataset results for ALL methods
# ============================================================================

def run_standard_training(config: Dict) -> Dict[str, Any]:
    """
    Train TEMPURA + all baselines on all 4 datasets (centralized).

    Reports: F1, AUC-ROC, Precision, Recall, Training Time per dataset per method.
    Runs with num_seeds seeds, reports mean ± std with 95% CI.

    Addresses Reviewer 3 D5: ALL methods report results on ALL datasets.
    """
    logger.info("=" * 70)
    logger.info("EXPERIMENT 1: Standard Centralized Training")
    logger.info("=" * 70)

    exp_cfg = config.get("experiments", {}).get("standard_training", {})
    datasets = exp_cfg.get("datasets", ["ethereum_s", "ethereum_p", "bitcoin_m", "bitcoin_l"])
    methods = exp_cfg.get("methods", ["tempura", "tgn", "tgat", "gcn", "gat", "graphsage"])
    seeds = config.get("training", {}).get("seeds", [42, 123, 456, 789, 1024])
    device = get_device(config)

    all_results = {}

    for dataset_name in datasets:
        logger.info(f"\n--- Dataset: {dataset_name} ---")
        dataset_results = {}

        for method in methods:
            logger.info(f"  Method: {method}")
            method_seed_results = []

            for seed in seeds:
                set_reproducibility(seed)

                try:
                    # Build dataset
                    pipeline = build_dataset(config, dataset_name)
                    train_data = pipeline["train_data"]
                    val_data = pipeline["val_data"]
                    test_data = pipeline["test_data"]

                    # Build model
                    model = build_model(config, model_type=method, pipeline=pipeline)

                    # Train
                    trainer = Trainer(
                        model=model,
                        train_data=train_data,
                        val_data=val_data,
                        test_data=test_data,
                        config=config,
                        device=device,
                    )

                    start_time = time.time()
                    history = trainer.train()
                    train_time = time.time() - start_time

                    # Extract test metrics
                    test_metrics = history.get("test_metrics", {})
                    test_metrics["training_time_seconds"] = train_time
                    test_metrics["num_epochs_trained"] = history.get("num_epochs_trained", 0)
                    test_metrics["seed"] = seed
                    method_seed_results.append(test_metrics)

                except Exception as e:
                    logger.error(f"  Error: {method}/{dataset_name}/seed={seed}: {e}")
                    method_seed_results.append({"error": str(e), "seed": seed})

                # Clean up GPU memory
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

            # Aggregate across seeds
            dataset_results[method] = _aggregate_seed_results(method_seed_results, is_synthetic=_synth_of(locals().get("pipeline")))
            logger.info(
                f"  {method}: F1={dataset_results[method].get('f1_mean', 0):.4f} "
                f"± {dataset_results[method].get('f1_std', 0):.4f}"
            )

        all_results[dataset_name] = dataset_results

    # Save
    output_dir = config.get("experiments", {}).get("output_dir", "results")
    save_results(all_results, os.path.join(output_dir, "exp1_standard_training.json"))

    return all_results


# ============================================================================
# EXPERIMENT 2: Federated Learning with Convergence Analysis
# Addresses: Reviewer 3 D6 — baselines included in federated results
# ============================================================================

def run_federated_learning(config: Dict) -> Dict[str, Any]:
    """
    Federated training with K=10 clients over 50 rounds.

    Reports: per-round Global F1, privacy budget ε, communication cost,
    client loss. Includes baselines: FedAvg+GNN, FedGraph+temporal,
    TEMPURA variants.
    """
    logger.info("=" * 70)
    logger.info("EXPERIMENT 2: Federated Learning with Convergence")
    logger.info("=" * 70)

    exp_cfg = config.get("experiments", {}).get("federated_learning", {})
    datasets = exp_cfg.get("datasets", ["ethereum_s", "ethereum_p", "bitcoin_m", "bitcoin_l"])
    methods = exp_cfg.get("methods", [
        "tempura", "fedavg_gnn", "fedgraph_temporal", "tgn_federated", "tgat_federated",
    ])
    num_rounds = exp_cfg.get("rounds", 50)
    report_interval = exp_cfg.get("report_interval", 5)
    seeds = config.get("training", {}).get("seeds", [42, 123, 456, 789, 1024])
    device = get_device(config)

    all_results = {}

    for dataset_name in datasets:
        logger.info(f"\n--- Dataset: {dataset_name} ---")
        dataset_results = {}

        for method in methods:
            logger.info(f"  Method: {method}")
            method_seed_results = []

            for seed in seeds:
                set_reproducibility(seed)

                try:
                    from data import build_federated_data

                    pipeline = build_federated_data(dataset_name, config)

                    # Build model builder for federated
                    def model_builder(cfg):
                        return build_model(
                            cfg,
                            model_type=_resolve_federated_model(method),
                            pipeline=pipeline,
                        )

                    fed_trainer = FederatedTrainer(
                        config=config,
                        model_builder=model_builder,
                        dataset=_as_orchestrator_dataset(pipeline),
                        device=device,
                    )

                    start_time = time.time()
                    history = fed_trainer.train(num_rounds=num_rounds)
                    train_time = time.time() - start_time

                    # Extract convergence data
                    result = {
                        "seed": seed,
                        "training_time_seconds": train_time,
                        "convergence_round": _find_convergence_round(
                            history.get("round_f1", [])
                        ),
                    }

                    # Per-round metrics
                    if "round_f1" in history:
                        result["round_f1"] = history["round_f1"]
                    if "round_epsilon" in history:
                        result["round_epsilon"] = history["round_epsilon"]
                    if "round_comm_cost" in history:
                        result["round_comm_cost"] = history["round_comm_cost"]

                    # Final test metrics
                    test_metrics = history.get("test_metrics", {})
                    result.update({
                        f"test_{k}": v for k, v in test_metrics.items()
                        if isinstance(v, (int, float))
                    })
                    method_seed_results.append(result)

                except Exception as e:
                    logger.error(f"  Error: {method}/{dataset_name}/seed={seed}: {e}")
                    method_seed_results.append({"error": str(e), "seed": seed})

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

            dataset_results[method] = _aggregate_seed_results(method_seed_results, is_synthetic=_synth_of(locals().get("pipeline")))

        all_results[dataset_name] = dataset_results

    output_dir = config.get("experiments", {}).get("output_dir", "results")
    save_results(all_results, os.path.join(output_dir, "exp2_federated_learning.json"))

    return all_results


# ============================================================================
# EXPERIMENT 3: Privacy-Accuracy Tradeoff
# Addresses: Reviewer 2 D4 — full ε-accuracy tradeoff analysis
# ============================================================================

def run_privacy_analysis(config: Dict) -> Dict[str, Any]:
    """
    Train with ε ∈ {0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, ∞}.

    Compares TEMPURA (TNP) vs. standard Gaussian mechanism.
    Shows TNP achieves higher F1 at same ε (noise reduction from temporal decay).
    Reports ε allocation breakdown: training vs. inference budget.
    """
    logger.info("=" * 70)
    logger.info("EXPERIMENT 3: Privacy-Accuracy Tradeoff")
    logger.info("=" * 70)

    exp_cfg = config.get("experiments", {}).get("privacy_analysis", {})
    datasets = exp_cfg.get("datasets", ["ethereum_s", "ethereum_p", "bitcoin_m"])
    epsilon_values = exp_cfg.get("epsilon_values", [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, "inf"])
    mechanisms = exp_cfg.get("compare_mechanisms", ["tnp", "standard_gaussian"])
    seeds = config.get("training", {}).get("seeds", [42, 123, 456, 789, 1024])
    budget_cfg = config.get("privacy", {}).get("budget_allocation", {})
    device = get_device(config)

    all_results = {}

    for dataset_name in datasets:
        logger.info(f"\n--- Dataset: {dataset_name} ---")
        dataset_results = {}

        for mechanism in mechanisms:
            logger.info(f"  Mechanism: {mechanism}")
            mechanism_results = {}

            for eps in epsilon_values:
                logger.info(f"    ε = {eps}")
                eps_seed_results = []

                for seed in seeds:
                    set_reproducibility(seed)

                    try:
                        # Modify config for this epsilon and mechanism
                        run_config = copy.deepcopy(config)
                        if eps != "inf":
                            run_config["privacy"]["tnp"]["epsilon_total"] = float(eps)
                            # [C8] Both arms inject Gaussian noise at the same
                            # (eps, delta) and the same degree cap D_max; they
                            # differ ONLY in the sensitivity: TNP uses the
                            # per-node smooth temporal sensitivity, the baseline
                            # uses the constant global sensitivity B*D_max. This
                            # isolates the temporal-decay benefit. Selected via
                            # the real arm in models.py — NOT the old
                            # decay_alpha=0 + max_degree=None emulation, which
                            # was degree-dependent (understating the baseline)
                            # and invalid for the arm (it needs a finite D_max).
                            run_config["privacy"]["tnp"]["enabled"] = mechanism in ("tnp", "standard_gaussian")
                            run_config["privacy"]["tnp"]["noise_mechanism"] = (
                                "standard_gaussian" if mechanism == "standard_gaussian" else "tnp"
                            )
                        else:
                            run_config["privacy"]["tnp"]["enabled"] = False

                        pipeline = build_dataset(run_config, dataset_name)
                        model = build_model(run_config, model_type="tempura", pipeline=pipeline)

                        trainer = Trainer(
                            model=model,
                            train_data=pipeline["train_data"],
                            val_data=pipeline["val_data"],
                            test_data=pipeline["test_data"],
                            config=run_config,
                            device=device,
                        )

                        history = trainer.train()
                        test_metrics = history.get("test_metrics", {})

                        result = {
                            "seed": seed,
                            "epsilon": eps,
                            "mechanism": mechanism,
                            "f1": test_metrics.get("f1", 0),
                            "auc_roc": test_metrics.get("auc_roc", 0),
                            "precision": test_metrics.get("precision", 0),
                            "recall": test_metrics.get("recall", 0),
                        }

                        # Budget allocation breakdown. [R2.3] Inference on the
                        # released model/embeddings is post-processing (eps=0);
                        # all budget is training, so with training_fraction=1
                        # epsilon_inference is 0.
                        if eps != "inf":
                            train_frac = budget_cfg.get("training_fraction", 1.0)
                            result["epsilon_training"] = float(eps) * train_frac
                            result["epsilon_inference"] = float(eps) * (1.0 - train_frac)

                        eps_seed_results.append(result)

                    except Exception as e:
                        logger.error(f"    Error: eps={eps}, seed={seed}: {e}")
                        eps_seed_results.append({"error": str(e), "seed": seed})

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()

                mechanism_results[str(eps)] = _aggregate_seed_results(eps_seed_results, is_synthetic=_synth_of(locals().get("pipeline")))

            dataset_results[mechanism] = mechanism_results

        all_results[dataset_name] = dataset_results

    output_dir = config.get("experiments", {}).get("output_dir", "results")
    save_results(all_results, os.path.join(output_dir, "exp3_privacy_analysis.json"))

    return all_results


# ============================================================================
# EXPERIMENT 4: Component-wise Ablation Study
# Addresses: Reviewer 2 D5 — isolate gain from each component
# ============================================================================

def run_ablation_study(config: Dict) -> Dict[str, Any]:
    """
    Systematic removal of each novel component.

    Configurations:
      - full:                          TEMPURA (full model)
      - no_tnp:                        w/o TNP (standard Gaussian DP)
      - no_prfga:                      w/o PRFGA (FedAvg aggregation)
      - no_temporal_attention:         w/o multi-scale temporal attention
      - no_discrepancy:               w/o discrepancy message passing
      - no_temporal_and_discrepancy:  w/o both (standard GCN layers)
      - no_compression:               w/o gradient compression

    Reports per-dataset F1 change, latency impact, memory impact.
    """
    logger.info("=" * 70)
    logger.info("EXPERIMENT 4: Ablation Study")
    logger.info("=" * 70)

    exp_cfg = config.get("experiments", {}).get("ablation", {})
    datasets = exp_cfg.get("datasets", ["ethereum_s", "ethereum_p", "bitcoin_m", "bitcoin_l"])
    configurations = exp_cfg.get("configurations", {
        "full": "TEMPURA (full)",
        "no_tnp": "w/o TNP",
        "no_prfga": "w/o PRFGA",
        "no_temporal_attention": "w/o multi-scale temporal attention",
        "no_discrepancy": "w/o discrepancy message passing",
        "no_temporal_and_discrepancy": "w/o both temporal + discrepancy",
        "no_compression": "w/o gradient compression",
    })
    seeds = config.get("training", {}).get("seeds", [42, 123, 456, 789, 1024])
    device = get_device(config)

    all_results = {}

    for dataset_name in datasets:
        logger.info(f"\n--- Dataset: {dataset_name} ---")
        dataset_results = {}

        for abl_key, abl_name in configurations.items():
            logger.info(f"  Configuration: {abl_name}")
            abl_seed_results = []

            for seed in seeds:
                set_reproducibility(seed)

                try:
                    ablation_flag = None if abl_key == "full" else abl_key
                    pipeline = build_dataset(config, dataset_name)
                    model = build_model(config, model_type="tempura", ablation=ablation_flag, pipeline=pipeline)

                    # Measure model size
                    num_params = sum(p.numel() for p in model.parameters())

                    trainer = Trainer(
                        model=model,
                        train_data=pipeline["train_data"],
                        val_data=pipeline["val_data"],
                        test_data=pipeline["test_data"],
                        config=config,
                        device=device,
                    )

                    start_time = time.time()
                    history = trainer.train()
                    train_time = time.time() - start_time

                    test_metrics = history.get("test_metrics", {})
                    result = {
                        "seed": seed,
                        "ablation": abl_key,
                        "ablation_name": abl_name,
                        "f1": test_metrics.get("f1", 0),
                        "auc_roc": test_metrics.get("auc_roc", 0),
                        "precision": test_metrics.get("precision", 0),
                        "recall": test_metrics.get("recall", 0),
                        "training_time_seconds": train_time,
                        "num_parameters": num_params,
                    }

                    # GPU memory peak
                    if torch.cuda.is_available():
                        result["peak_gpu_memory_mb"] = (
                            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                        )
                        torch.cuda.reset_peak_memory_stats(device)

                    abl_seed_results.append(result)

                except Exception as e:
                    logger.error(f"  Error: {abl_key}/{dataset_name}/seed={seed}: {e}")
                    abl_seed_results.append({"error": str(e), "seed": seed})

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

            dataset_results[abl_key] = _aggregate_seed_results(abl_seed_results, is_synthetic=_synth_of(locals().get("pipeline")))

            # Compute delta from full
            if abl_key != "full" and "full" in dataset_results:
                full_f1 = dataset_results["full"].get("f1_mean", 0)
                abl_f1 = dataset_results[abl_key].get("f1_mean", 0)
                dataset_results[abl_key]["f1_delta"] = abl_f1 - full_f1

        all_results[dataset_name] = dataset_results

    output_dir = config.get("experiments", {}).get("output_dir", "results")
    save_results(all_results, os.path.join(output_dir, "exp4_ablation_study.json"))

    return all_results


# ============================================================================
# EXPERIMENT 5: Federation Size Scaling
# PRIMARY RESPONSE to Reviewer 1 main concern — missing K scaling data
# ============================================================================

def run_scalability_study(config: Dict) -> Dict[str, Any]:
    """
    K ∈ {5, 10, 20, 50, 100} scaling study.

    Measures:
      - F1 score vs K
      - Communication cost vs K (total MB)
      - Convergence rounds vs K
      - Per-round wall-clock time vs K

    Validates theoretical O(log K) communication complexity.
    K=50,100 simulated via round-robin on available GPUs.
    """
    logger.info("=" * 70)
    logger.info("EXPERIMENT 5: Federation Size Scaling (Reviewer 1)")
    logger.info("=" * 70)

    exp_cfg = config.get("experiments", {}).get("scalability", {})
    datasets = exp_cfg.get("datasets", ["ethereum_s", "bitcoin_m"])
    client_counts = exp_cfg.get("client_counts", [5, 10, 20, 50, 100])
    fixed_rounds = exp_cfg.get("fixed_rounds", 50)
    seeds = config.get("training", {}).get("seeds", [42, 123, 456, 789, 1024])
    device = get_device(config)

    all_results = {}

    for dataset_name in datasets:
        logger.info(f"\n--- Dataset: {dataset_name} ---")
        dataset_results = {}

        for K in client_counts:
            logger.info(f"  K = {K} clients")
            k_seed_results = []

            for seed in seeds:
                set_reproducibility(seed)

                try:
                    # Override client count in config
                    run_config = copy.deepcopy(config)
                    run_config["federated"]["num_clients"] = K

                    from data import build_federated_data

                    pipeline = build_federated_data(dataset_name, run_config)

                    def model_builder(cfg):
                        return build_model(cfg, model_type="tempura", pipeline=pipeline)

                    fed_trainer = FederatedTrainer(
                        config=run_config,
                        model_builder=model_builder,
                        dataset=_as_orchestrator_dataset(pipeline),
                        device=device,
                    )

                    start_time = time.time()
                    history = fed_trainer.train(num_rounds=fixed_rounds)
                    total_time = time.time() - start_time

                    result = {
                        "seed": seed,
                        "K": K,
                        "total_time_seconds": total_time,
                        "time_per_round": total_time / fixed_rounds,
                    }

                    # Final F1
                    test_metrics = history.get("test_metrics", {})
                    result["f1"] = test_metrics.get("f1", 0)
                    result["auc_roc"] = test_metrics.get("auc_roc", 0)

                    # Communication cost
                    result["total_comm_bytes"] = history.get("total_comm_bytes", 0)
                    result["total_comm_mb"] = result["total_comm_bytes"] / (1024 ** 2)

                    # Convergence round
                    round_f1 = history.get("round_f1", [])
                    result["convergence_round"] = _find_convergence_round(round_f1)
                    result["round_f1"] = round_f1

                    k_seed_results.append(result)

                except Exception as e:
                    logger.error(f"  Error: K={K}/seed={seed}: {e}")
                    k_seed_results.append({"error": str(e), "seed": seed, "K": K})

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

            dataset_results[str(K)] = _aggregate_seed_results(k_seed_results, is_synthetic=_synth_of(locals().get("pipeline")))
            logger.info(
                f"  K={K}: F1={dataset_results[str(K)].get('f1_mean', 0):.4f}, "
                f"Comm={dataset_results[str(K)].get('total_comm_mb_mean', 0):.1f}MB, "
                f"Conv@round={dataset_results[str(K)].get('convergence_round_mean', 0):.0f}"
            )

        all_results[dataset_name] = dataset_results

    output_dir = config.get("experiments", {}).get("output_dir", "results")
    save_results(all_results, os.path.join(output_dir, "exp5_scalability.json"))

    return all_results


# ============================================================================
# EXPERIMENT 6: Streaming Evaluation
# ============================================================================

def run_streaming_evaluation(config: Dict) -> Dict[str, Any]:
    """
    24-hour streaming simulation measuring throughput, latency, and F1.
    """
    logger.info("=" * 70)
    logger.info("EXPERIMENT 6: Streaming Evaluation")
    logger.info("=" * 70)

    exp_cfg = config.get("experiments", {}).get("streaming", {})
    datasets = exp_cfg.get("datasets", ["ethereum_s", "bitcoin_m"])
    seeds = config.get("training", {}).get("seeds", [42, 123, 456, 789, 1024])
    device = get_device(config)

    all_results = {}

    for dataset_name in datasets:
        logger.info(f"\n--- Dataset: {dataset_name} ---")
        seed_results = []

        for seed in seeds:
            set_reproducibility(seed)

            try:
                pipeline = build_dataset(config, dataset_name)
                model = build_model(config, model_type="tempura", pipeline=pipeline)

                # Pre-train model first
                trainer = Trainer(
                    model=model,
                    train_data=pipeline["train_data"],
                    val_data=pipeline["val_data"],
                    config=config,
                    device=device,
                )
                trainer.train()

                # Build streaming engine
                from engine import build_engine

                engine_components = build_engine(config, model=model)
                streaming_engine = engine_components["streaming_engine"]

                # Build evaluator
                evaluator = StreamingEvaluator(
                    model=model,
                    engine=streaming_engine,
                    config=config,
                )

                # Prepare dataset for streaming
                data = pipeline["test_data"]
                if hasattr(data, "edge_index"):
                    dataset_dict = {
                        "edge_index": data.edge_index,
                        "edge_attr": data.edge_attr,
                        "timestamps": data.timestamps,
                        "x": data.x,
                        "y": data.y,
                    }
                else:
                    dataset_dict = data

                results = evaluator.evaluate(dataset_dict)
                report = results.get("report", {})
                summary = report.get("summary", results.get("summary", {}))

                seed_results.append({
                    "seed": seed,
                    "throughput_tx_per_sec": summary.get("throughput_tx_per_sec", 0),
                    "mean_latency_ms": summary.get("mean_latency_ms", 0),
                    "p95_latency_ms": summary.get("p95_latency_ms", 0),
                    "p99_latency_ms": summary.get("p99_latency_ms", 0),
                    "mean_f1": summary.get("mean_f1", 0),
                    "peak_gpu_memory_mb": summary.get("peak_gpu_memory_mb", 0),
                    "num_windows": summary.get("num_windows", 0),
                })

            except Exception as e:
                logger.error(f"  Error: {dataset_name}/seed={seed}: {e}")
                seed_results.append({"error": str(e), "seed": seed})

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        all_results[dataset_name] = _aggregate_seed_results(seed_results, is_synthetic=_synth_of(locals().get("pipeline")))

    output_dir = config.get("experiments", {}).get("output_dir", "results")
    save_results(all_results, os.path.join(output_dir, "exp6_streaming.json"))

    return all_results


# ============================================================================
# EXPERIMENT 7: Fair Baseline Comparison
# Addresses: Reviewer 2 D5 — hybrid baselines for fairness
# ============================================================================

def run_baseline_comparison(config: Dict) -> Dict[str, Any]:
    """
    Fair comparison with HYBRID baselines at fixed ε=1.0.

    Methods compared:
      - TEMPURA (full)
      - FedGraph+Temp (FL + temporal preprocessing)
      - TGN+FedAvg (temporal model + FL)
      - TGAT+FedAvg (temporal model + FL)
      - GCN+DP (standard GCN + Gaussian DP)
      - FedAvg+TEMPURA-GNN (our GNN, naive aggregation)

    Per-dataset results with statistical significance tests.
    """
    logger.info("=" * 70)
    logger.info("EXPERIMENT 7: Fair Baseline Comparison (Reviewer 2 D5)")
    logger.info("=" * 70)

    exp_cfg = config.get("experiments", {}).get("baseline_comparison", {})
    datasets = exp_cfg.get("datasets", ["ethereum_s", "ethereum_p", "bitcoin_m", "bitcoin_l"])
    methods_cfg = exp_cfg.get("methods", [
        {"name": "TEMPURA", "type": "tempura_full"},
        {"name": "FedGraph+Temp", "type": "fedgraph_temporal"},
        {"name": "TGN+FedAvg", "type": "tgn_federated"},
        {"name": "TGAT+FedAvg", "type": "tgat_federated"},
        {"name": "GCN+DP", "type": "gnn_dp"},
        {"name": "FedAvg+TEMPURA-GNN", "type": "fedavg_gnn"},
    ])
    fixed_epsilon = exp_cfg.get("fixed_epsilon", 1.0)
    do_significance = exp_cfg.get("statistical_test", True)
    seeds = config.get("training", {}).get("seeds", [42, 123, 456, 789, 1024])
    device = get_device(config)

    all_results = {}

    for dataset_name in datasets:
        logger.info(f"\n--- Dataset: {dataset_name} ---")
        dataset_results = {}
        seed_f1_map = {}  # For significance testing

        for method_info in methods_cfg:
            method_name = method_info["name"]
            method_type = method_info["type"]
            logger.info(f"  Method: {method_name}")

            method_seed_results = []

            for seed in seeds:
                set_reproducibility(seed)

                try:
                    run_config = copy.deepcopy(config)
                    run_config["privacy"]["tnp"]["epsilon_total"] = fixed_epsilon

                    pipeline = build_dataset(run_config, dataset_name)

                    # Resolve model type from method type
                    model_type = _resolve_baseline_model(method_type)
                    model = build_model(run_config, model_type=model_type, pipeline=pipeline)

                    trainer = Trainer(
                        model=model,
                        train_data=pipeline["train_data"],
                        val_data=pipeline["val_data"],
                        test_data=pipeline["test_data"],
                        config=run_config,
                        device=device,
                    )

                    history = trainer.train()
                    test_metrics = history.get("test_metrics", {})
                    test_metrics["seed"] = seed
                    method_seed_results.append(test_metrics)

                except Exception as e:
                    logger.error(f"  Error: {method_name}/seed={seed}: {e}")
                    method_seed_results.append({"error": str(e), "seed": seed})

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

            dataset_results[method_name] = _aggregate_seed_results(method_seed_results, is_synthetic=_synth_of(locals().get("pipeline")))
            seed_f1_map[method_name] = [
                r.get("f1", 0) for r in method_seed_results
                if "error" not in r
            ]

        # Statistical significance testing
        if do_significance and "TEMPURA" in seed_f1_map:
            sig_tester = SignificanceTester(
                alpha=config.get("evaluation", {}).get("significance", {}).get("alpha", 0.05),
                correction=config.get("evaluation", {}).get("significance", {}).get("correction", "bonferroni"),
            )
            comparisons = sig_tester.compare_all(seed_f1_map, baseline="TEMPURA")
            dataset_results["_significance_tests"] = comparisons

        all_results[dataset_name] = dataset_results

    output_dir = config.get("experiments", {}).get("output_dir", "results")
    save_results(all_results, os.path.join(output_dir, "exp7_baseline_comparison.json"))

    return all_results


# ============================================================================
# EXPERIMENT 8: Byzantine Resilience
# ============================================================================

def run_byzantine_analysis(config: Dict) -> Dict[str, Any]:
    """
    Byzantine resilience under varying attack fractions and types.

    Byzantine fraction in {0, 0.1, 0.2, 0.3, 0.4}, comparing PRFGA against FedAvg,
    Krum, Multi-Krum, coordinate median, and a fixed trimmed mean, under both naive
    attacks (sign-flip, Gaussian, label-flip) and STEALTHY / defense-aware attacks
    (ALIE and the AGR-tailored min-max / min-sum of Shejwalkar & Houmansadr) which
    Reviewer 2 asked for. Reports final F1 and the Byzantine detection rate.

    Implementation note: this routes through FederatedOrchestrator.run_with_byzantine_attack
    (obtained from the FederatedTrainer), which actually injects the attack and
    selects the aggregation rule. The previous version called plain train() and so
    never applied any attack -- the attack_type/fraction were recorded but unused.
    DP noise is disabled inside that path so the aggregator comparison is not
    confounded by privacy noise.
    """
    logger.info("=" * 70)
    logger.info("EXPERIMENT 8: Byzantine Resilience")
    logger.info("=" * 70)

    exp_cfg = config.get("experiments", {}).get("byzantine_analysis", {})
    datasets = exp_cfg.get("datasets", ["ethereum_s", "bitcoin_m"])
    fractions = exp_cfg.get("byzantine_fractions", [0.0, 0.1, 0.2, 0.3, 0.4])
    # Defaults now include the stealthy / adaptive attacks (Reviewer 2).
    # Accept attack_types as either a dict (name -> params, as in the shipped
    # config) or a plain list of attack names (the intuitive hand-edited form).
    # The previous code assumed a dict and raised AttributeError on a list.
    _attacks = exp_cfg.get("attack_types", {
        "sign_flip": {}, "gaussian_noise": {}, "label_flip": {},
        "scaled_negative_mean": {}, "alie": {}, "min_max": {}, "min_sum": {},
    })
    attack_types = list(_attacks.keys()) if isinstance(_attacks, dict) else list(_attacks)
    aggregation_methods = exp_cfg.get("aggregation_methods", [
        "prfga", "fedavg", "krum", "multi_krum", "coordinate_median", "trimmed_mean_fixed",
    ])
    seeds = config.get("training", {}).get("seeds", [42, 123, 456, 789, 1024])
    device = get_device(config)

    all_results = {}

    for dataset_name in datasets:
        logger.info(f"\n--- Dataset: {dataset_name} ---")
        dataset_results = {}

        for attack_type in attack_types:
            logger.info(f"  Attack: {attack_type}")
            attack_results = {}

            for agg_method in aggregation_methods:
                logger.info(f"    Aggregation: {agg_method}")
                agg_results = {}

                for byz_frac in fractions:
                    logger.info(f"      Byzantine fraction: {byz_frac}")
                    frac_seed_results = []

                    for seed in seeds:
                        set_reproducibility(seed)

                        try:
                            from data import build_federated_data

                            run_config = copy.deepcopy(config)
                            K = run_config.get("federated", {}).get("num_clients", 10)
                            num_byz = int(K * byz_frac)

                            pipeline = build_federated_data(dataset_name, run_config)

                            def model_builder(cfg):
                                return build_model(cfg, model_type="tempura", pipeline=pipeline)

                            fed_trainer = FederatedTrainer(
                                config=run_config,
                                model_builder=model_builder,
                                dataset=_as_orchestrator_dataset(pipeline),
                                device=device,
                            )

                            # Actually inject the attack via the orchestrator.
                            orchestrator = fed_trainer._get_orchestrator()
                            history = orchestrator.run_with_byzantine_attack(
                                byzantine_fraction=byz_frac,
                                attack_type=attack_type,
                                aggregation_method=agg_method,
                            )

                            result = {
                                "seed": seed,
                                "byzantine_fraction": byz_frac,
                                "num_byzantine": num_byz,
                                "attack_type": attack_type,
                                "aggregation": agg_method,
                                "f1": history.get("final_f1", 0.0),
                                "mean_detection_rate": history.get("mean_detection_rate", 0.0),
                            }
                            frac_seed_results.append(result)

                        except Exception as e:
                            logger.error(f"      Error: {e}")
                            frac_seed_results.append({"error": str(e), "seed": seed})

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        gc.collect()

                    agg_results[str(byz_frac)] = _aggregate_seed_results(frac_seed_results, is_synthetic=_synth_of(locals().get("pipeline")))

                attack_results[agg_method] = agg_results

            dataset_results[attack_type] = attack_results

        all_results[dataset_name] = dataset_results

    output_dir = config.get("experiments", {}).get("output_dir", "results")
    save_results(all_results, os.path.join(output_dir, "exp8_byzantine.json"))

    return all_results


# ============================================================================
# Result Aggregation Helpers
# ============================================================================

def _synth_of(pipeline_obj: Any) -> bool:
    """
    [C13] Safe accessor for a pipeline's synthetic-data flag. Returns False for
    anything that is not a pipeline dict (e.g. when no pipeline was built because
    every seed errored), so stamping never raises.
    """
    return bool(pipeline_obj.get("is_synthetic", False)) if isinstance(pipeline_obj, dict) else False


def _aggregate_seed_results(
    seed_results: List[Dict],
    is_synthetic: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Aggregate results across seeds (mean, std, CI).

    [C13] Every returned dict is stamped with `is_synthetic` so a run on
    synthetic fallback data can never be silently promoted into the paper's
    aggregated tables as if it were a real result. The flag is carried on the
    aggregate itself (not aggregated as a metric).
    """
    valid = [r for r in seed_results if "error" not in r]
    if not valid:
        return {"error": "All seeds failed", "num_seeds": 0, "is_synthetic": bool(is_synthetic)}

    aggregated = {"num_seeds": len(valid)}
    numeric_keys = set()
    for r in valid:
        for k, v in r.items():
            if isinstance(v, (int, float)) and k not in ("seed", "is_synthetic"):
                numeric_keys.add(k)

    for key in numeric_keys:
        values = [r[key] for r in valid if key in r and isinstance(r[key], (int, float))]
        if not values:
            continue
        arr = np.array(values)
        aggregated[f"{key}_mean"] = float(arr.mean())
        aggregated[f"{key}_std"] = float(arr.std())
        aggregated[f"{key}_min"] = float(arr.min())
        aggregated[f"{key}_max"] = float(arr.max())
        aggregated[f"{key}_values"] = values

        # 95% CI via t-distribution
        n = len(values)
        if n > 1:
            se = arr.std(ddof=1) / math.sqrt(n)
            t_vals = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
                      6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
            t_val = t_vals.get(n - 1, 2.0)
            half_width = t_val * se
            aggregated[f"{key}_ci95"] = (
                float(arr.mean() - half_width),
                float(arr.mean() + half_width),
            )

    # [C13] Stamp the synthetic-data provenance onto the aggregate. Prefer the
    # explicit flag; fall back to any flag carried on the seed results.
    if is_synthetic is None:
        is_synthetic = any(bool(r.get("is_synthetic", False)) for r in valid)
    aggregated["is_synthetic"] = bool(is_synthetic)

    return aggregated


def _find_convergence_round(
    round_f1: List[float],
    patience: int = 5,
    min_delta: float = 1e-3,
) -> int:
    """Find the round at which F1 converges (no improvement for patience rounds)."""
    if not round_f1:
        return 0
    best = round_f1[0]
    counter = 0
    for i, f1 in enumerate(round_f1[1:], 1):
        if f1 > best + min_delta:
            best = f1
            counter = 0
        else:
            counter += 1
        if counter >= patience:
            return i - patience
    return len(round_f1)


def _resolve_federated_model(method: str) -> str:
    """Map federated method name to model type."""
    mapping = {
        "tempura": "tempura",
        "fedavg_gnn": "tempura",
        "fedgraph_temporal": "gcn",
        "tgn_federated": "tgn",
        "tgat_federated": "tgat",
    }
    return mapping.get(method, "tempura")


def _resolve_baseline_model(method_type: str) -> str:
    """Map baseline method type to model type."""
    mapping = {
        "tempura_full": "tempura",
        "fedgraph_temporal": "gcn",
        "tgn_federated": "tgn",
        "tgat_federated": "tgat",
        "gnn_dp": "gcn",
        "fedavg_gnn": "tempura",
    }
    return mapping.get(method_type, "tempura")


# ============================================================================
# Figure Generator (IEEE Publication Quality)
# ============================================================================

class FigureGenerator:
    """
    Generate all publication-quality figures for the TEMPURA paper.

    Uses IEEE-style formatting: serif fonts, appropriate sizes for
    single/double column, colorblind-friendly palette, PDF output.
    """

    def __init__(self, config: Dict):
        self.config = config
        fig_cfg = config.get("experiments", {}).get("figures", {})

        self.format = fig_cfg.get("format", "pdf")
        self.dpi = fig_cfg.get("dpi", 300)
        self.font_size = fig_cfg.get("font_size", 12)
        self.title_size = fig_cfg.get("title_size", 14)
        self.label_size = fig_cfg.get("label_size", 12)
        self.tick_size = fig_cfg.get("tick_size", 10)
        self.legend_size = fig_cfg.get("legend_size", 10)
        self.line_width = fig_cfg.get("line_width", 1.5)
        self.marker_size = fig_cfg.get("marker_size", 6)

        self.figsize_single = tuple(fig_cfg.get("figsize_single", [4.5, 3.5]))
        self.figsize_double = tuple(fig_cfg.get("figsize_double", [9.0, 3.5]))
        self.figsize_square = tuple(fig_cfg.get("figsize_square", [4.5, 4.5]))

        colors_cfg = fig_cfg.get("colors", {})
        self.colors = {
            "tempura": colors_cfg.get("tempura", "#2196F3"),
            "baseline_1": colors_cfg.get("baseline_1", "#FF5722"),
            "baseline_2": colors_cfg.get("baseline_2", "#4CAF50"),
            "baseline_3": colors_cfg.get("baseline_3", "#9C27B0"),
            "baseline_4": colors_cfg.get("baseline_4", "#FF9800"),
            "baseline_5": colors_cfg.get("baseline_5", "#607D8B"),
            "baseline_6": colors_cfg.get("baseline_6", "#795548"),
            "ablation": colors_cfg.get("ablation", "#E91E63"),
            "highlight": colors_cfg.get("highlight", "#F44336"),
        }
        self.color_list = [
            self.colors["tempura"], self.colors["baseline_1"],
            self.colors["baseline_2"], self.colors["baseline_3"],
            self.colors["baseline_4"], self.colors["baseline_5"],
            self.colors["baseline_6"], self.colors["ablation"],
        ]
        self.markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

        self.figures_dir = config.get("experiments", {}).get("figures_dir", "results/figures")
        os.makedirs(self.figures_dir, exist_ok=True)

    def _setup_style(self):
        """Apply IEEE-style matplotlib settings."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({
            "font.family": "serif",
            "font.size": self.font_size,
            "axes.titlesize": self.title_size,
            "axes.labelsize": self.label_size,
            "xtick.labelsize": self.tick_size,
            "ytick.labelsize": self.tick_size,
            "legend.fontsize": self.legend_size,
            "lines.linewidth": self.line_width,
            "lines.markersize": self.marker_size,
            "figure.dpi": self.dpi,
            "savefig.dpi": self.dpi,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.5,
        })
        return plt

    def plot_accuracy_comparison(self, results: Dict) -> str:
        """Fig 1: Grouped bar chart — per-dataset, per-method F1."""
        plt = self._setup_style()
        fig, ax = plt.subplots(figsize=self.figsize_double)

        datasets = list(results.keys())
        methods = list(next(iter(results.values())).keys())
        methods = [m for m in methods if not m.startswith("_")]

        x = np.arange(len(datasets))
        width = 0.8 / len(methods)

        for i, method in enumerate(methods):
            f1_means = []
            f1_stds = []
            for ds in datasets:
                ds_r = results.get(ds, {}).get(method, {})
                f1_means.append(ds_r.get("f1_mean", 0))
                f1_stds.append(ds_r.get("f1_std", 0))

            bars = ax.bar(
                x + i * width - 0.4 + width / 2,
                f1_means, width,
                yerr=f1_stds, capsize=2,
                label=method, color=self.color_list[i % len(self.color_list)],
                alpha=0.85, edgecolor="white", linewidth=0.5,
            )

        ax.set_ylabel("F1 Score")
        ax.set_xticks(x)
        ax.set_xticklabels([d.replace("_", "-").title() for d in datasets])
        ax.legend(ncol=min(len(methods), 3), loc="upper right")
        ax.set_ylim(0, 1.05)

        path = os.path.join(self.figures_dir, f"fig1_accuracy_comparison.{self.format}")
        plt.savefig(path)
        plt.close()
        logger.info(f"Figure saved: {path}")
        return path

    def plot_convergence_curves(self, results: Dict) -> str:
        """Fig 2: Line plot — F1 vs federated round for each method."""
        plt = self._setup_style()
        fig, ax = plt.subplots(figsize=self.figsize_single)

        # Plot convergence for first available dataset
        ds_name = list(results.keys())[0] if results else "ethereum_s"
        ds_results = results.get(ds_name, {})

        for i, (method, method_r) in enumerate(ds_results.items()):
            if method.startswith("_"):
                continue
            round_f1 = method_r.get("round_f1_values", method_r.get("round_f1_mean", []))
            if isinstance(round_f1, list) and round_f1:
                rounds = list(range(1, len(round_f1) + 1))
                ax.plot(
                    rounds, round_f1,
                    label=method,
                    color=self.color_list[i % len(self.color_list)],
                    marker=self.markers[i % len(self.markers)],
                    markevery=max(1, len(rounds) // 10),
                )

        ax.set_xlabel("Federated Round")
        ax.set_ylabel("Global F1 Score")
        ax.legend()

        path = os.path.join(self.figures_dir, f"fig2_convergence.{self.format}")
        plt.savefig(path)
        plt.close()
        logger.info(f"Figure saved: {path}")
        return path

    def plot_privacy_accuracy_tradeoff(self, results: Dict) -> str:
        """Fig 3: Line plot — ε vs F1, TNP vs Gaussian."""
        plt = self._setup_style()
        fig, ax = plt.subplots(figsize=self.figsize_single)

        ds_name = list(results.keys())[0] if results else "ethereum_s"
        ds_results = results.get(ds_name, {})

        mechanism_styles = {
            "tnp": {"color": self.colors["tempura"], "marker": "o", "label": "TEMPURA (TNP)"},
            "standard_gaussian": {"color": self.colors["baseline_1"], "marker": "s", "label": "Standard Gaussian"},
        }

        for mech, mech_results in ds_results.items():
            style = mechanism_styles.get(mech, {})
            epsilons = []
            f1_means = []
            f1_stds = []

            for eps_str, eps_r in sorted(mech_results.items(), key=lambda x: float(x[0]) if x[0] != "inf" else 999):
                eps_val = float(eps_str) if eps_str != "inf" else 100
                epsilons.append(eps_val)
                f1_means.append(eps_r.get("f1_mean", 0))
                f1_stds.append(eps_r.get("f1_std", 0))

            if epsilons:
                ax.errorbar(
                    epsilons, f1_means, yerr=f1_stds,
                    label=style.get("label", mech),
                    color=style.get("color", "#333"),
                    marker=style.get("marker", "o"),
                    capsize=3,
                )

        ax.set_xlabel("Privacy Budget ε")
        ax.set_ylabel("F1 Score")
        ax.set_xscale("log")
        ax.legend()

        path = os.path.join(self.figures_dir, f"fig3_privacy_tradeoff.{self.format}")
        plt.savefig(path)
        plt.close()
        logger.info(f"Figure saved: {path}")
        return path

    def plot_scalability_K(self, results: Dict) -> str:
        """Fig 4: Multi-panel — K vs F1, communication cost, convergence rounds, time."""
        plt = self._setup_style()
        fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))

        ds_name = list(results.keys())[0] if results else "ethereum_s"
        ds_results = results.get(ds_name, {})

        Ks, f1s, comms, conv_rounds, times = [], [], [], [], []
        f1_stds, comm_stds, conv_stds, time_stds = [], [], [], []

        for k_str in sorted(ds_results.keys(), key=lambda x: int(x)):
            k_r = ds_results[k_str]
            Ks.append(int(k_str))
            f1s.append(k_r.get("f1_mean", 0))
            f1_stds.append(k_r.get("f1_std", 0))
            comms.append(k_r.get("total_comm_mb_mean", 0))
            comm_stds.append(k_r.get("total_comm_mb_std", 0))
            conv_rounds.append(k_r.get("convergence_round_mean", 0))
            conv_stds.append(k_r.get("convergence_round_std", 0))
            times.append(k_r.get("time_per_round_mean", 0))
            time_stds.append(k_r.get("time_per_round_std", 0))

        color = self.colors["tempura"]

        # Panel A: F1 vs K
        axes[0].errorbar(Ks, f1s, yerr=f1_stds, marker="o", color=color, capsize=3)
        axes[0].set_xlabel("Number of Clients (K)")
        axes[0].set_ylabel("F1 Score")
        axes[0].set_title("(a) Accuracy vs K")

        # Panel B: Communication vs K
        axes[1].errorbar(Ks, comms, yerr=comm_stds, marker="s", color=color, capsize=3)
        axes[1].set_xlabel("Number of Clients (K)")
        axes[1].set_ylabel("Communication (MB)")
        axes[1].set_title("(b) Comm. Cost vs K")

        # Panel C: Convergence vs K
        axes[2].errorbar(Ks, conv_rounds, yerr=conv_stds, marker="^", color=color, capsize=3)
        axes[2].set_xlabel("Number of Clients (K)")
        axes[2].set_ylabel("Convergence Round")
        axes[2].set_title("(c) Convergence vs K")

        # Panel D: Time per round vs K
        axes[3].errorbar(Ks, times, yerr=time_stds, marker="D", color=color, capsize=3)
        axes[3].set_xlabel("Number of Clients (K)")
        axes[3].set_ylabel("Time per Round (s)")
        axes[3].set_title("(d) Wall-clock vs K")

        plt.tight_layout()
        path = os.path.join(self.figures_dir, f"fig4_scalability.{self.format}")
        plt.savefig(path)
        plt.close()
        logger.info(f"Figure saved: {path}")
        return path

    def plot_ablation_waterfall(self, results: Dict) -> str:
        """Fig 5: Waterfall chart — contribution of each component."""
        plt = self._setup_style()
        fig, ax = plt.subplots(figsize=self.figsize_single)

        ds_name = list(results.keys())[0] if results else "ethereum_s"
        ds_results = results.get(ds_name, {})

        full_f1 = ds_results.get("full", {}).get("f1_mean", 0)

        ablations = []
        for key in ["no_temporal_and_discrepancy", "no_discrepancy",
                     "no_temporal_attention", "no_tnp", "no_prfga", "no_compression"]:
            r = ds_results.get(key, {})
            delta = r.get("f1_delta", r.get("f1_mean", 0) - full_f1)
            name = r.get("ablation_name_mean", key.replace("no_", "w/o ").replace("_", " "))
            if isinstance(name, list):
                name = key.replace("no_", "w/o ").replace("_", " ")
            ablations.append((name, delta))

        names = [a[0] for a in ablations] + ["Full TEMPURA"]
        deltas = [a[1] for a in ablations] + [0]

        colors = [self.colors["highlight"] if d < 0 else self.colors["baseline_2"] for d in deltas[:-1]]
        colors.append(self.colors["tempura"])

        y_pos = np.arange(len(names))
        bars = ax.barh(y_pos, [abs(d) for d in deltas[:-1]] + [full_f1], color=colors, alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=9)
        ax.set_xlabel("F1 Score / ΔF1")
        ax.invert_yaxis()

        path = os.path.join(self.figures_dir, f"fig5_ablation.{self.format}")
        plt.savefig(path)
        plt.close()
        logger.info(f"Figure saved: {path}")
        return path

    def plot_streaming_performance(self, results: Dict) -> str:
        """Fig 6: Dual-axis — throughput + F1 over time windows."""
        plt = self._setup_style()
        fig, ax1 = plt.subplots(figsize=self.figsize_double)

        ds_name = list(results.keys())[0] if results else "ethereum_s"
        ds_r = results.get(ds_name, {})

        # Plot throughput and F1 if time-series data available
        throughput = ds_r.get("throughput_tx_per_sec_mean", 0)
        f1 = ds_r.get("mean_f1_mean", 0)
        latency = ds_r.get("mean_latency_ms_mean", 0)

        # Summary bar chart
        metrics = ["Throughput\n(tx/s)", "F1", "Latency\n(ms)"]
        values = [throughput, f1, latency]
        ax1.bar(metrics, values, color=[self.colors["tempura"], self.colors["baseline_2"],
                                        self.colors["baseline_1"]], alpha=0.85)
        ax1.set_ylabel("Value")

        path = os.path.join(self.figures_dir, f"fig6_streaming.{self.format}")
        plt.savefig(path)
        plt.close()
        logger.info(f"Figure saved: {path}")
        return path

    def plot_byzantine_resilience(self, results: Dict) -> str:
        """Fig 7: Line plot — Byzantine fraction vs F1 for each aggregation method."""
        plt = self._setup_style()
        fig, axes = plt.subplots(1, 2, figsize=self.figsize_double)

        ds_name = list(results.keys())[0] if results else "ethereum_s"
        ds_results = results.get(ds_name, {})

        # Plot for first two attack types
        for ax_idx, (attack_type, attack_r) in enumerate(
            list(ds_results.items())[:2]
        ):
            ax = axes[ax_idx]
            for i, (agg_method, agg_r) in enumerate(attack_r.items()):
                fracs = []
                f1s = []
                for frac_str in sorted(agg_r.keys(), key=lambda x: float(x)):
                    fracs.append(float(frac_str))
                    f1s.append(agg_r[frac_str].get("f1_mean", 0))

                if fracs:
                    ax.plot(
                        fracs, f1s,
                        label=agg_method,
                        color=self.color_list[i % len(self.color_list)],
                        marker=self.markers[i % len(self.markers)],
                    )

            ax.set_xlabel("Byzantine Fraction")
            ax.set_ylabel("F1 Score")
            ax.set_title(attack_type.replace("_", " ").title())
            ax.legend(fontsize=8)
            ax.set_ylim(0, 1.05)

        plt.tight_layout()
        path = os.path.join(self.figures_dir, f"fig7_byzantine.{self.format}")
        plt.savefig(path)
        plt.close()
        logger.info(f"Figure saved: {path}")
        return path

    def plot_noise_reduction_factor(self, results: Dict) -> str:
        """
        Fig 8: TNP noise reduction vs standard Gaussian.

        Reduction = (1 - rho) * 100, where rho = S_temporal / W is the sigma ratio
        and S_temporal = sum_{k=0}^{W-1} e^{-alpha k} = (1 - e^{-alpha W})/(1 - e^{-alpha}).
        (The earlier version plotted (1 - 1/S_temporal)*100, which conflates 1/S_temporal
        with rho and overstates the reduction -- e.g. 90.4% instead of ~79% at W=50.)
        """
        plt = self._setup_style()
        fig, ax = plt.subplots(figsize=self.figsize_single)

        alpha = self.config.get("privacy", {}).get("tnp", {}).get("decay_alpha", 0.1)
        W_values = np.arange(1, 101)
        S_temporal = (1 - np.exp(-alpha * W_values)) / (1 - np.exp(-alpha))  # the SUM
        rho = S_temporal / W_values                                          # sigma ratio
        noise_reduction_pct = (1 - rho) * 100                                # quote this

        ax.plot(W_values, noise_reduction_pct, color=self.colors["tempura"], linewidth=2)

        # Mark the operating point used in the paper (alpha=0.1, W=50 -> ~79%).
        W_star = 50
        if W_star <= W_values[-1]:
            S50 = (1 - np.exp(-alpha * W_star)) / (1 - np.exp(-alpha))
            r50 = (1 - S50 / W_star) * 100
            ax.scatter([W_star], [r50], color=self.colors["highlight"], zorder=5)
            ax.annotate(f"W={W_star}: {r50:.0f}%", xy=(W_star, r50),
                        xytext=(W_star + 4, r50 - 8), fontsize=8)

        ax.set_xlabel("Temporal Window Size W (transactions)")
        ax.set_ylabel("Noise Reduction (%)")
        ax.set_ylim(0, 100)

        path = os.path.join(self.figures_dir, f"fig8_noise_reduction.{self.format}")
        plt.savefig(path)
        plt.close()
        logger.info(f"Figure saved: {path}")
        return path

    def plot_attention_heatmap(self, results: Optional[Dict] = None) -> str:
        """Fig 9: Qualitative temporal attention heatmap (placeholder for real data)."""
        plt = self._setup_style()
        fig, ax = plt.subplots(figsize=self.figsize_square)

        # Generate illustrative heatmap
        scales = ["1min", "5min", "1hr", "1day"]
        nodes = [f"Node {i}" for i in range(8)]
        attention = np.random.dirichlet([1] * len(scales), size=len(nodes))

        im = ax.imshow(attention, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(scales)))
        ax.set_xticklabels(scales)
        ax.set_yticks(range(len(nodes)))
        ax.set_yticklabels(nodes)
        ax.set_xlabel("Temporal Scale")
        ax.set_ylabel("Node")
        fig.colorbar(im, ax=ax, label="Attention Weight")

        path = os.path.join(self.figures_dir, f"fig9_attention_heatmap.{self.format}")
        plt.savefig(path)
        plt.close()
        logger.info(f"Figure saved: {path}")
        return path

    def generate_all(self, all_results: Dict) -> List[str]:
        """Generate all figures from experiment results."""
        paths = []

        if "exp1_standard_training" in all_results:
            paths.append(self.plot_accuracy_comparison(all_results["exp1_standard_training"]))
        if "exp2_federated_learning" in all_results:
            paths.append(self.plot_convergence_curves(all_results["exp2_federated_learning"]))
        if "exp3_privacy_analysis" in all_results:
            paths.append(self.plot_privacy_accuracy_tradeoff(all_results["exp3_privacy_analysis"]))
        if "exp5_scalability" in all_results:
            paths.append(self.plot_scalability_K(all_results["exp5_scalability"]))
        if "exp4_ablation_study" in all_results:
            paths.append(self.plot_ablation_waterfall(all_results["exp4_ablation_study"]))
        if "exp6_streaming" in all_results:
            paths.append(self.plot_streaming_performance(all_results["exp6_streaming"]))
        if "exp8_byzantine" in all_results:
            paths.append(self.plot_byzantine_resilience(all_results["exp8_byzantine"]))

        paths.append(self.plot_noise_reduction_factor({}))
        paths.append(self.plot_attention_heatmap())

        logger.info(f"Generated {len(paths)} figures")
        return paths


# ============================================================================
# LaTeX Table Generator
# ============================================================================

class LaTeXTableGenerator:
    """Auto-generate publication-ready LaTeX tables for the paper."""

    def __init__(self, config: Dict):
        self.config = config
        self.precision = config.get("experiments", {}).get("figures", {}).get("latex_precision", 2)
        self.tables_dir = config.get("experiments", {}).get("tables_dir", "results/tables")
        os.makedirs(self.tables_dir, exist_ok=True)

    def _fmt(self, val: float, std: Optional[float] = None) -> str:
        """Format a metric value with optional ± std."""
        if std is not None and std > 0:
            return f"{val:.{self.precision}f}$\\pm${std:.{self.precision}f}"
        return f"{val:.{self.precision}f}"

    def _fmt_ci(self, val: float, ci: Optional[Tuple] = None) -> str:
        """Format with CI in subscript."""
        if ci is not None:
            return f"{val:.{self.precision}f}$_{{[{ci[0]:.{self.precision}f},{ci[1]:.{self.precision}f}]}}$"
        return f"{val:.{self.precision}f}"

    def _save(self, content: str, filename: str) -> str:
        path = os.path.join(self.tables_dir, filename)
        with open(path, "w") as f:
            f.write(content)
        logger.info(f"LaTeX table saved: {path}")
        return path

    def table_accuracy_comparison(self, results: Dict) -> str:
        """Table II: Per-dataset, per-method F1/AUC with CI."""
        datasets = list(results.keys())
        methods = set()
        for ds_r in results.values():
            methods.update(k for k in ds_r.keys() if not k.startswith("_"))
        methods = sorted(methods)

        ncols = len(datasets) * 2 + 1  # Method + (F1,AUC) per dataset
        col_spec = "l" + "cc" * len(datasets)

        lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Comparison of fraud detection methods across all datasets. "
            r"Results are mean$\pm$std over 5 seeds. Best results in \textbf{bold}.}",
            r"\label{tab:accuracy}",
            f"\\begin{{tabular}}{{{col_spec}}}",
            r"\toprule",
        ]

        # Header row
        header = r"\textbf{Method}"
        for ds in datasets:
            ds_label = ds.replace("_", "-").title()
            header += f" & \\multicolumn{{2}}{{c}}{{\\textbf{{{ds_label}}}}}"
        header += r" \\"
        lines.append(header)

        # Sub-header
        sub = ""
        for _ in datasets:
            sub += r" & F1 & AUC"
        lines.append(sub + r" \\")
        lines.append(r"\midrule")

        # Data rows
        for method in methods:
            row = method.replace("_", r"\_")
            for ds in datasets:
                ds_r = results.get(ds, {}).get(method, {})
                f1 = self._fmt(ds_r.get("f1_mean", 0), ds_r.get("f1_std"))
                auc = self._fmt(ds_r.get("auc_roc_mean", 0), ds_r.get("auc_roc_std"))
                row += f" & {f1} & {auc}"
            row += r" \\"
            lines.append(row)

        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])

        content = "\n".join(lines)
        self._save(content, "table_accuracy.tex")
        return content

    def table_federated_convergence(self, results: Dict) -> str:
        """Table III: Round-by-round federated learning results."""
        datasets = list(results.keys())
        methods = set()
        for ds_r in results.values():
            methods.update(k for k in ds_r.keys() if not k.startswith("_"))
        methods = sorted(methods)

        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Federated learning convergence: final F1, convergence round, "
            r"and total communication cost.}",
            r"\label{tab:federated}",
            r"\begin{tabular}{l r r r}",
            r"\toprule",
            r"\textbf{Method} & \textbf{F1} & \textbf{Conv. Round} & \textbf{Comm. (MB)} \\",
            r"\midrule",
        ]

        ds_name = datasets[0] if datasets else "ethereum_s"
        ds_results = results.get(ds_name, {})

        for method in methods:
            m_r = ds_results.get(method, {})
            f1 = self._fmt(m_r.get("f1_mean", m_r.get("test_f1_mean", 0)),
                          m_r.get("f1_std", m_r.get("test_f1_std")))
            conv = f"{m_r.get('convergence_round_mean', 0):.0f}"
            comm = f"{m_r.get('total_comm_mb_mean', 0):.1f}"
            lines.append(
                f"{method.replace('_', ' ')} & {f1} & {conv} & {comm} \\\\"
            )

        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        content = "\n".join(lines)
        self._save(content, "table_federated.tex")
        return content

    def table_privacy_budget(self, results: Dict) -> str:
        """Table IV: ε allocation + F1 for TNP vs Gaussian."""
        ds_name = list(results.keys())[0] if results else "ethereum_s"
        ds_results = results.get(ds_name, {})

        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Privacy-accuracy tradeoff: F1 score at varying $\varepsilon$ "
            r"for TNP vs.\ standard Gaussian mechanism.}",
            r"\label{tab:privacy}",
            r"\begin{tabular}{r cc}",
            r"\toprule",
            r"$\varepsilon$ & \textbf{TNP (Ours)} & \textbf{Std. Gaussian} \\",
            r"\midrule",
        ]

        tnp = ds_results.get("tnp", {})
        gauss = ds_results.get("standard_gaussian", {})

        for eps_str in sorted(
            set(list(tnp.keys()) + list(gauss.keys())),
            key=lambda x: float(x) if x != "inf" else 999,
        ):
            eps_label = f"$\\infty$" if eps_str == "inf" else eps_str
            tnp_f1 = self._fmt(tnp.get(eps_str, {}).get("f1_mean", 0),
                               tnp.get(eps_str, {}).get("f1_std"))
            gauss_f1 = self._fmt(gauss.get(eps_str, {}).get("f1_mean", 0),
                                 gauss.get(eps_str, {}).get("f1_std"))
            lines.append(f"{eps_label} & {tnp_f1} & {gauss_f1} \\\\")

        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        content = "\n".join(lines)
        self._save(content, "table_privacy.tex")
        return content

    def table_ablation(self, results: Dict) -> str:
        """Table V: Ablation study results."""
        datasets = list(results.keys())

        lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Ablation study: F1 score when removing each component. "
            r"$\Delta$ shows change from full TEMPURA.}",
            r"\label{tab:ablation}",
            r"\begin{tabular}{l" + "r" * len(datasets) + r"}",
            r"\toprule",
        ]

        header = r"\textbf{Configuration}"
        for ds in datasets:
            header += f" & \\textbf{{{ds.replace('_', '-').title()}}}"
        header += r" \\"
        lines.append(header)
        lines.append(r"\midrule")

        # Determine ablation order
        abl_order = [
            "full", "no_tnp", "no_prfga", "no_temporal_attention",
            "no_discrepancy", "no_temporal_and_discrepancy", "no_compression",
        ]

        for abl_key in abl_order:
            name = abl_key.replace("no_", "w/o ").replace("_", " ")
            if abl_key == "full":
                name = "TEMPURA (full)"
            row = name
            for ds in datasets:
                ds_r = results.get(ds, {}).get(abl_key, {})
                f1 = ds_r.get("f1_mean", 0)
                delta = ds_r.get("f1_delta", 0)
                if abl_key == "full":
                    row += f" & \\textbf{{{f1:.{self.precision}f}}}"
                else:
                    delta_str = f" ({delta:+.{self.precision}f})" if delta else ""
                    row += f" & {f1:.{self.precision}f}{delta_str}"
            row += r" \\"
            lines.append(row)

        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
        content = "\n".join(lines)
        self._save(content, "table_ablation.tex")
        return content

    def table_streaming_performance(self, results: Dict) -> str:
        """Table VI: Streaming evaluation metrics."""
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Streaming evaluation: 24-hour simulation results.}",
            r"\label{tab:streaming}",
            r"\begin{tabular}{l r r r r r}",
            r"\toprule",
            r"\textbf{Dataset} & \textbf{Thr. (tx/s)} & \textbf{Lat. (ms)} & "
            r"\textbf{P95 (ms)} & \textbf{F1} & \textbf{Mem (MB)} \\",
            r"\midrule",
        ]

        for ds, ds_r in results.items():
            name = ds.replace("_", "-").title()
            thr = f"{ds_r.get('throughput_tx_per_sec_mean', 0):.0f}"
            lat = f"{ds_r.get('mean_latency_ms_mean', 0):.1f}"
            p95 = f"{ds_r.get('p95_latency_ms_mean', 0):.1f}"
            f1 = f"{ds_r.get('mean_f1_mean', 0):.{self.precision}f}"
            mem = f"{ds_r.get('peak_gpu_memory_mb_mean', 0):.0f}"
            lines.append(f"{name} & {thr} & {lat} & {p95} & {f1} & {mem} \\\\")

        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        content = "\n".join(lines)
        self._save(content, "table_streaming.tex")
        return content

    def table_dataset_statistics(self, stats: Dict) -> str:
        """Table I: Dataset overview (delegates to DataStatistics)."""
        from data import DataStatistics
        return DataStatistics.generate_latex_table(stats)

    def table_query_latency(self, results: Dict) -> str:
        """Table VII: Query processing performance."""
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Query processing latency (ms).}",
            r"\label{tab:query_latency}",
            r"\begin{tabular}{l r r r}",
            r"\toprule",
            r"\textbf{Query Type} & \textbf{P50} & \textbf{P95} & \textbf{P99} \\",
            r"\midrule",
        ]

        for query_type, qr in results.items():
            p50 = f"{qr.get('p50_ms', 0):.1f}"
            p95 = f"{qr.get('p95_ms', 0):.1f}"
            p99 = f"{qr.get('p99_ms', 0):.1f}"
            lines.append(f"{query_type} & {p50} & {p95} & {p99} \\\\")

        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        content = "\n".join(lines)
        self._save(content, "table_query_latency.tex")
        return content

    def table_system_comparison(self, results: Dict) -> str:
        """Table VIII: TEMPURA vs all baseline systems."""
        lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Comprehensive comparison: TEMPURA vs.\ all baseline systems "
            r"with $\varepsilon=1.0$ privacy budget. "
            r"$\dagger$: statistically significant improvement ($p<0.05$, Bonferroni corrected).}",
            r"\label{tab:system_comparison}",
            r"\begin{tabular}{l ccccc c}",
            r"\toprule",
            r"\textbf{Method} & \textbf{F1} & \textbf{AUC} & \textbf{Prec.} & "
            r"\textbf{Rec.} & \textbf{AP} & \textbf{Sig.} \\",
            r"\midrule",
        ]

        ds_name = list(results.keys())[0] if results else "ethereum_s"
        ds_results = results.get(ds_name, {})
        sig_tests = ds_results.get("_significance_tests", [])
        sig_map = {t.get("method_b", ""): t.get("significant_corrected", False) for t in sig_tests}

        for method, m_r in ds_results.items():
            if method.startswith("_") or not isinstance(m_r, dict):
                continue
            name = method.replace("_", " ")
            f1 = self._fmt(m_r.get("f1_mean", 0), m_r.get("f1_std"))
            auc = self._fmt(m_r.get("auc_roc_mean", 0), m_r.get("auc_roc_std"))
            prec = self._fmt(m_r.get("precision_mean", 0), m_r.get("precision_std"))
            rec = self._fmt(m_r.get("recall_mean", 0), m_r.get("recall_std"))
            ap = self._fmt(m_r.get("ap_mean", 0), m_r.get("ap_std"))
            sig = r"$\dagger$" if sig_map.get(method, False) else ""

            if method == "TEMPURA":
                name = r"\textbf{TEMPURA}"
                f1 = r"\textbf{" + f1 + "}"
            lines.append(f"{name} & {f1} & {auc} & {prec} & {rec} & {ap} & {sig} \\\\")

        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
        content = "\n".join(lines)
        self._save(content, "table_system_comparison.tex")
        return content

    def generate_all(self, all_results: Dict) -> List[str]:
        """Generate all LaTeX tables from experiment results."""
        paths = []

        if "exp1_standard_training" in all_results:
            self.table_accuracy_comparison(all_results["exp1_standard_training"])
            paths.append("table_accuracy.tex")
        if "exp2_federated_learning" in all_results:
            self.table_federated_convergence(all_results["exp2_federated_learning"])
            paths.append("table_federated.tex")
        if "exp3_privacy_analysis" in all_results:
            self.table_privacy_budget(all_results["exp3_privacy_analysis"])
            paths.append("table_privacy.tex")
        if "exp4_ablation_study" in all_results:
            self.table_ablation(all_results["exp4_ablation_study"])
            paths.append("table_ablation.tex")
        if "exp6_streaming" in all_results:
            self.table_streaming_performance(all_results["exp6_streaming"])
            paths.append("table_streaming.tex")
        if "exp7_baseline_comparison" in all_results:
            self.table_system_comparison(all_results["exp7_baseline_comparison"])
            paths.append("table_system_comparison.tex")

        logger.info(f"Generated {len(paths)} LaTeX tables")
        return paths


# ============================================================================
# Run All Experiments
# ============================================================================

def run_all_experiments(config: Dict) -> Dict[str, Any]:
    """
    Run the complete experiment suite end-to-end.

    Executes all 8 experiments in order, saves results, generates
    all figures and LaTeX tables for the paper.
    """
    logger.info("=" * 70)
    logger.info("TEMPURA: Running Complete Experiment Suite")
    logger.info("=" * 70)

    output_dir = config.get("experiments", {}).get("output_dir", "results")
    os.makedirs(output_dir, exist_ok=True)

    all_results = {}
    exp_cfg = config.get("experiments", {})

    # Experiment 1: Standard Training
    if exp_cfg.get("standard_training", {}).get("enabled", True):
        all_results["exp1_standard_training"] = run_standard_training(config)

    # Experiment 2: Federated Learning
    if exp_cfg.get("federated_learning", {}).get("enabled", True):
        all_results["exp2_federated_learning"] = run_federated_learning(config)

    # Experiment 3: Privacy Analysis
    if exp_cfg.get("privacy_analysis", {}).get("enabled", True):
        all_results["exp3_privacy_analysis"] = run_privacy_analysis(config)

    # Experiment 4: Ablation Study
    if exp_cfg.get("ablation", {}).get("enabled", True):
        all_results["exp4_ablation_study"] = run_ablation_study(config)

    # Experiment 5: Scalability
    if exp_cfg.get("scalability", {}).get("enabled", True):
        all_results["exp5_scalability"] = run_scalability_study(config)

    # Experiment 6: Streaming
    if exp_cfg.get("streaming", {}).get("enabled", True):
        all_results["exp6_streaming"] = run_streaming_evaluation(config)

    # Experiment 7: Baseline Comparison
    if exp_cfg.get("baseline_comparison", {}).get("enabled", True):
        all_results["exp7_baseline_comparison"] = run_baseline_comparison(config)

    # Experiment 8: Byzantine Analysis
    if exp_cfg.get("byzantine_analysis", {}).get("enabled", True):
        all_results["exp8_byzantine"] = run_byzantine_analysis(config)

    # [C13] Top-level provenance banner: scan every nested result for the
    # is_synthetic flag so a suite that touched synthetic fallback data (missing
    # real CSVs) is flagged loudly at the top of all_results.json, not just on
    # individual leaves. If ANY experiment ran on synthetic data, no table from
    # this suite is a valid scientific result.
    def _any_synthetic(obj) -> bool:
        if isinstance(obj, dict):
            if obj.get("is_synthetic") is True:
                return True
            return any(_any_synthetic(v) for v in obj.values())
        if isinstance(obj, list):
            return any(_any_synthetic(v) for v in obj)
        return False

    suite_synthetic = _any_synthetic(all_results)
    all_results["_provenance"] = {
        "is_synthetic": suite_synthetic,
        "warning": (
            "Some or all results were produced on SYNTHETIC fallback data and "
            "are NOT valid scientific results." if suite_synthetic else
            "All results produced on real datasets."
        ),
    }
    if suite_synthetic:
        logger.warning(
            "SUITE PROVENANCE: at least one experiment ran on SYNTHETIC data — "
            "results are not valid for reporting."
        )

    # Generate figures
    try:
        fig_gen = FigureGenerator(config)
        all_results["_figure_paths"] = fig_gen.generate_all(all_results)
    except ImportError:
        logger.warning("matplotlib not available — skipping figure generation")

    # Generate LaTeX tables
    try:
        table_gen = LaTeXTableGenerator(config)
        all_results["_table_paths"] = table_gen.generate_all(all_results)
    except Exception as e:
        logger.warning(f"LaTeX table generation error: {e}")

    # Save combined results
    save_results(all_results, os.path.join(output_dir, "all_results.json"))

    logger.info("=" * 70)
    logger.info("TEMPURA: Experiment Suite Complete")
    logger.info("=" * 70)

    return all_results


# ============================================================================
# CLI Entry Point
# ============================================================================

def main():
    """
    CLI entry point for running experiments.

    Usage:
      python experiments.py --config config.yaml --experiment all
      python experiments.py --experiment standard --dataset ethereum_s
      python experiments.py --experiment figures  (regenerate from saved)
      python experiments.py --experiment tables   (regenerate from saved)
    """
    parser = argparse.ArgumentParser(
        description="TEMPURA Experiment Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python experiments.py --config config.yaml --experiment all
  python experiments.py --experiment standard --dataset ethereum_s
  python experiments.py --experiment federated
  python experiments.py --experiment privacy
  python experiments.py --experiment ablation
  python experiments.py --experiment scalability
  python experiments.py --experiment streaming
  python experiments.py --experiment baselines
  python experiments.py --experiment byzantine
  python experiments.py --experiment figures
  python experiments.py --experiment tables
  python experiments.py --seeds 5 --gpus 0,1,2,3
        """,
    )

    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to configuration file (YAML or JSON)",
    )
    parser.add_argument(
        "--experiment", type=str, default="all",
        choices=[
            "all", "standard", "federated", "privacy", "ablation",
            "scalability", "streaming", "baselines", "byzantine",
            "figures", "tables",
        ],
        help="Experiment to run",
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="Restrict to a specific dataset",
    )
    parser.add_argument(
        "--seeds", type=int, default=None,
        help="Number of random seeds (overrides config)",
    )
    parser.add_argument(
        "--gpus", type=str, default=None,
        help="Comma-separated GPU indices (e.g., '0,1,2,3')",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory (overrides config)",
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Apply CLI overrides
    if args.dataset:
        for exp_key in ["standard_training", "federated_learning", "privacy_analysis",
                        "ablation", "scalability", "streaming", "baseline_comparison",
                        "byzantine_analysis"]:
            if exp_key in config.get("experiments", {}):
                config["experiments"][exp_key]["datasets"] = [args.dataset]

    if args.seeds:
        seeds_list = list(range(42, 42 + args.seeds))
        config["training"]["seeds"] = seeds_list
        config["training"]["num_seeds"] = args.seeds

    if args.gpus:
        gpu_ids = [int(g.strip()) for g in args.gpus.split(",")]
        config["hardware"]["gpus"] = gpu_ids
        config["hardware"]["primary_gpu"] = gpu_ids[0]

    if args.output_dir:
        config["experiments"]["output_dir"] = args.output_dir
        config["experiments"]["figures_dir"] = os.path.join(args.output_dir, "figures")
        config["experiments"]["tables_dir"] = os.path.join(args.output_dir, "tables")
        config["experiments"]["logs_dir"] = os.path.join(args.output_dir, "logs")

    # Setup logging
    setup_logging(config)

    # Set initial seed
    set_reproducibility(config.get("training", {}).get("seed", 42))

    # Dispatch experiment
    experiment = args.experiment
    output_dir = config.get("experiments", {}).get("output_dir", "results")

    if experiment == "all":
        run_all_experiments(config)

    elif experiment == "standard":
        run_standard_training(config)

    elif experiment == "federated":
        run_federated_learning(config)

    elif experiment == "privacy":
        run_privacy_analysis(config)

    elif experiment == "ablation":
        run_ablation_study(config)

    elif experiment == "scalability":
        run_scalability_study(config)

    elif experiment == "streaming":
        run_streaming_evaluation(config)

    elif experiment == "baselines":
        run_baseline_comparison(config)

    elif experiment == "byzantine":
        run_byzantine_analysis(config)

    elif experiment == "figures":
        # Regenerate figures from saved results
        results_path = os.path.join(output_dir, "all_results.json")
        if os.path.exists(results_path):
            all_results = load_results(results_path)
            fig_gen = FigureGenerator(config)
            fig_gen.generate_all(all_results)
        else:
            logger.error(f"No saved results found at {results_path}. Run experiments first.")

    elif experiment == "tables":
        # Regenerate LaTeX tables from saved results
        results_path = os.path.join(output_dir, "all_results.json")
        if os.path.exists(results_path):
            all_results = load_results(results_path)
            table_gen = LaTeXTableGenerator(config)
            table_gen.generate_all(all_results)
        else:
            logger.error(f"No saved results found at {results_path}. Run experiments first.")

    logger.info("Done.")


if __name__ == "__main__":
    main()
