"""Stage 3 multi-witness critic, six-panel plates, and local VLM export."""

from earthmark.critic.hypotheses import (
    HYPOTHESIS_NAMES,
    CriticVerdict,
    HypothesisName,
    parse_critic_verdict,
)
from earthmark.critic.lora import (
    MlxVlmLoraConfig,
    build_mlx_vlm_train_command,
    prepare_mlx_vlm_dataset,
    run_mlx_vlm_lora_sft,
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
    "MlxVlmLoraConfig",
    "build_mlx_vlm_train_command",
    "export_unsloth_mlx_sft_dataset",
    "parse_critic_verdict",
    "prepare_mlx_vlm_dataset",
    "render_six_panel_plate",
    "run_mlx_vlm_lora_sft",
]
