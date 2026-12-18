"""Stage 3 multi-witness critic, six-panel plates, and local VLM export."""

from earthmark.critic.hypotheses import (
    HYPOTHESIS_NAMES,
    CriticVerdict,
    HypothesisName,
    parse_critic_verdict,
)
from earthmark.critic.plates import CrossSectionLike, render_six_panel_plate
from earthmark.critic.vlm import (
    CRITIC_SYSTEM_PROMPT,
    LocalVLMCritic,
    export_unsloth_mlx_sft_dataset,
)

__all__ = [
    "CRITIC_SYSTEM_PROMPT",
    "HYPOTHESIS_NAMES",
    "CriticVerdict",
    "CrossSectionLike",
    "HypothesisName",
    "LocalVLMCritic",
    "export_unsloth_mlx_sft_dataset",
    "parse_critic_verdict",
    "render_six_panel_plate",
]
