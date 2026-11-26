# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Target-side capability bounds for GLM-5.3-Flash adaptive verification."""

from vllm.config import VllmConfig


def glm_verification_method(vllm_config: VllmConfig) -> str | None:
    spec = getattr(vllm_config, "speculative_config", None)
    text_config = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
    if getattr(text_config, "model_type", None) not in ("glm5_next", "glm5_next_text"):
        return None
    method = getattr(spec, "method", None)
    if method == "dflash":
        # Other candidate heads also use method="dflash" but have their own
        # sampling paths. Match the plain and selector-based drafts explicitly.
        architectures = getattr(getattr(spec, "draft_model_config", None), "architectures", None) or ()
        if not {"DFlashDraftModel", "DFlash2DraftModel"}.intersection(architectures):
            return None
    elif method not in ("mtp", "deepseek_mtp"):
        return None
    return method


def glm_adaptive_query_len(vllm_config: VllmConfig) -> int | None:
    spec = getattr(vllm_config, "speculative_config", None)
    if not getattr(spec, "enable_adaptive_verification", False) or glm_verification_method(vllm_config) is None:
        return None
    # Target verification consumes the base token plus the admitted draft prefix.
    return spec.num_speculative_tokens + 1


def validate_glm_adaptive(vllm_config: VllmConfig) -> None:
    if glm_adaptive_query_len(vllm_config) is None:
        return
    parallel = vllm_config.parallel_config
    if parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
        raise ValueError("GLM adaptive verification requires PCP=1 and DCP=1")
    if vllm_config.cache_config.use_replayssm:
        raise ValueError("GLM adaptive verification does not support RecoverSSM")
