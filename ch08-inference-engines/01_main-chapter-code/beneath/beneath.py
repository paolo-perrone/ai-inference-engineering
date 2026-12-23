"""A vLLM plugin that registers an attention backend and changes nothing: section 8.5.

vLLM loads it in every process through the `vllm.general_plugins` entry point, and
`--attention-backend CUSTOM` selects it. It inherits FlashAttention whole, so the step
time should not move; what you learn is where an extension attaches and what it signs
up for at every vLLM release. Checked against vLLM 0.30.0's registry.py and flash_attn.py.
"""
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend


class PassThrough(FlashAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "CUSTOM"


def register():
    register_backend(AttentionBackendEnum.CUSTOM, "beneath.PassThrough")
