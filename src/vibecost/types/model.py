"""Model type definitions for LLM configurations and pricing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


TokenizerEngine = Literal["tiktoken", "transformers", "heuristic"]


@dataclass
class CalibrationFactor:
    """Multiplicative token calibration factors per content type."""
    english: float = 1.0
    code: float = 1.0
    cjk: float = 1.0
    json: float = 1.0


@dataclass
class Pricing:
    """Per-million-token pricing for a model."""
    input_per_million: float
    output_per_million: float
    cache_read_per_million: float | None = None
    cache_write_per_million: float | None = None


@dataclass
class OpenAIChatOverhead:
    type: Literal["openai"] = "openai"
    per_message: int = 4
    per_name: int = -1
    per_tool_call: int = 7
    priming_tokens: int = 2


@dataclass
class AnthropicChatOverhead:
    type: Literal["anthropic"] = "anthropic"
    per_message: int = 3
    per_tool_use_block: int = 8
    per_tool_result_block: int = 3
    cache_control_overhead: int = 4
    thinking_prefix: int = 1


@dataclass
class GenericChatOverhead:
    type: Literal["generic"] = "generic"
    per_message: int = 4
    per_tool_call: int = 8
    priming_tokens: int = 2


ChatFormatOverhead = OpenAIChatOverhead | AnthropicChatOverhead | GenericChatOverhead


@dataclass
class ReasoningDefaults:
    """Default reasoning configuration for reasoning models."""
    default_profile: str = "standard"  # light, standard, deep, maximum
    thinking_ratio: float = 2.0
    max_thinking_tokens: int = 32768


@dataclass
class Model:
    """Full model configuration."""
    id: str
    provider: str
    display_name: str
    tokenizer: str
    tokenizer_engine: TokenizerEngine
    context_window: int
    max_output: int
    pricing: Pricing
    calibration_factor: CalibrationFactor | None = None
    supports_prompt_caching: bool = False
    supports_tool_use: bool = True
    is_reasoning: bool = False
    supports_extended_thinking: bool = False
    reasoning_defaults: ReasoningDefaults | None = None
    chat_format_overhead: ChatFormatOverhead | None = None
    per_loop_overhead: int = 4
    hf_repo: str | None = None
    notes: str = ""


@dataclass
class ModelDefinition:
    """A model as it appears in the JSON data file."""
    id: str
    provider: str
    display_name: str
    tokenizer: str
    tokenizer_engine: TokenizerEngine
    context_window: int
    max_output: int
    input_per_million: float
    output_per_million: float
    cache_read_per_million: float | None = None
    cache_write_per_million: float | None = None
    calibration_factor: CalibrationFactor | None = None
    supports_prompt_caching: bool = False
    supports_tool_use: bool = True
    is_reasoning: bool = False
    supports_extended_thinking: bool = False
    reasoning_defaults: ReasoningDefaults | None = None
    chat_format_overhead: ChatFormatOverhead | None = None
    per_loop_overhead: int = 4
    hf_repo: str | None = None
    notes: str = ""

    def to_model(self) -> Model:
        """Convert this definition to a Model instance."""
        return Model(
            id=self.id,
            provider=self.provider,
            display_name=self.display_name,
            tokenizer=self.tokenizer,
            tokenizer_engine=self.tokenizer_engine,
            context_window=self.context_window,
            max_output=self.max_output,
            pricing=Pricing(
                input_per_million=self.input_per_million,
                output_per_million=self.output_per_million,
                cache_read_per_million=self.cache_read_per_million,
                cache_write_per_million=self.cache_write_per_million,
            ),
            calibration_factor=self.calibration_factor,
            supports_prompt_caching=self.supports_prompt_caching,
            supports_tool_use=self.supports_tool_use,
            is_reasoning=self.is_reasoning,
            supports_extended_thinking=self.supports_extended_thinking,
            reasoning_defaults=self.reasoning_defaults,
            chat_format_overhead=self.chat_format_overhead,
            per_loop_overhead=self.per_loop_overhead,
            hf_repo=self.hf_repo,
            notes=self.notes,
        )


# Registry of all known model IDs
ModelId = str
