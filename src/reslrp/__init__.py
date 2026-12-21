"""ResLRP: residual-aware layer-wise relevance propagation for transformers."""

from reslrp.checks import RuleSite, check_conservation, find_rule_sites, trace_relevance, zero_biases
from reslrp.patcher import Patcher, attribute
from reslrp.rules import (
    attention_qkv_rule,
    cp_gated_mlp_forward,
    divide_gradient,
    gated_mlp_forward,
    identity_rule_implicit,
    layer_norm_forward,
    non_linear_forward,
    residual_gamma,
    rms_norm_forward,
    stop_gradient,
    zplus_conv_forward,
)

__version__ = "1.0.0"

__all__ = [
    "Patcher",
    "RuleSite",
    "attention_qkv_rule",
    "attribute",
    "check_conservation",
    "cp_gated_mlp_forward",
    "divide_gradient",
    "find_rule_sites",
    "gated_mlp_forward",
    "identity_rule_implicit",
    "layer_norm_forward",
    "non_linear_forward",
    "residual_gamma",
    "rms_norm_forward",
    "stop_gradient",
    "trace_relevance",
    "zero_biases",
    "zplus_conv_forward",
]
