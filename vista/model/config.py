from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ModelConfig:
    hidden: int = 128
    detector_hidden: int = 128
    fusion_hidden: int = 32
    utility_hidden: int = 32
    dropout: float = 0.4
    feature_dropout: float = 0.1
    chunk_size: int = 32768
    percentile_sample: int = 20000
    dual_exclude_singletons: bool = True
    dual_beta_max: float = 0.25
    dual_only_scale: float = 0.2
    dual_count_tau: float = 2.0
    dual_var_tau: float = 0.25
    utility_floor: float = 0.2
    noise_ratio: float = 0.1
    noise_max_changes: int = 4096
    detection_weight: float = 0.2
    repair_start: int = 20
    repair_ramp: int = 40
    alpha_clean: float = 0.45
    risk_tau: float = 0.08
    risk_temp: float = 0.08
    reliability_floor: float = 0.55
    regime_disp_tau: float = 0.55
    regime_disp_temp: float = 0.2
    regime_learned_scale: float = 0.1
    alt_temp: float = 0.25
    conf_tau: float = 0.15
    conf_temp: float = 0.1
    conf_floor: float = 0.05
    cmr_floor: float = 0.3
    edge_floor: float = 0.45
    node_preserve: float = 0.35
    dual_conf_floor: float = 0.25
    mass_rms_weight: float = 0.75
    mass_peak_weight: float = 0.15
    edge_strength: float = 1.0
    mass_action_scale: float = 0.6
    blend_max: float = 0.35
    blend_start: int = 20
    blend_ramp: int = 30
    node_risk_tau: float = 0.04
    node_risk_temp: float = 0.04
    blend_conf_floor: float = 0.35
    blend_agreement_floor: float = 0.5
    repair_ce_weight: float = 0.1
    counterfactual_weight: float = 0.1
    counterfactual_temp: float = 2.0
    teacher_conf_tau: float = 0.55
    base_ce_weight: float = 0.1


def config_for(dataset: str) -> ModelConfig:
    cfg = ModelConfig()
    if dataset == "pokec":
        return replace(cfg, chunk_size=2048)
    if dataset in {"walmart-trips-100", "ogbn_arxiv_cocitation"}:
        return replace(cfg, chunk_size=128, percentile_sample=1024, noise_max_changes=128)
    return cfg
