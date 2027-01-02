import logging
import time
from typing import Literal

from shared.config import Config
from shared.cost_calculator import llm_cost
from shared.types import LLMResponse

logger = logging.getLogger(__name__)

# (requested alias, served snapshot, system fingerprint) of every call in this process. An
# alias such as gpt-4o-mini can point to a newer snapshot later, which matters when a run
# is supplemented weeks after the original one (results/*/supplement/)
SERVED_MODELS: set[tuple[str, str, str | None]] = set()

LLMModel = Literal[
    "gpt-4o-mini",
    "gpt-4o",
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
]

# Request that turns thinking off, per model. RQ4 compares models on one short grounded
# answer; OpenAI's gpt-4o family does not reason before answering, so leaving thinking on
# would compare reasoning vs. non-reasoning models, not model families. Haiku 5.5 accepts
# "disabled" (effort high or below, default medium); Sonnet 5.5 rejects "disabled" and turns
# thinking off with "between_tools" instead (no tools here, so it never thinks)
_THINKING_OFF: dict[str, dict] = {
    "claude-haiku-5-5": {"type": "disabled"},
    "claude-sonnet-5-5": {"type": "between_tools"},
}


class LLMClient:
    def __init__(self, model: str, config: Config):
        self.model = model
        self._config = config
        self._is_anthropic = model.startswith("claude-")
        self._setup_client()

    def _setup_client(self) -> None:
        if self._is_anthropic:
            self._config.require_anthropic()
            import anthropic
            self._client = anthropic.Anthropic(api_key=self._config.anthropic_api_key)
        else:
            self._config.require_openai()
            from openai import OpenAI
            self._client = OpenAI(api_key=self._config.openai_api_key)

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> LLMResponse:
        t0 = time.perf_counter()

        if self._is_anthropic:
            response = self._generate_anthropic(system_prompt, user_prompt, temperature)
        else:
            response = self._generate_openai(system_prompt, user_prompt, temperature)

        response.latency_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            f"[{self.model}] in={response.input_tokens} out={response.output_tokens} "
            f"cost=${response.cost_usd:.4f} latency={response.latency_ms:.0f}ms"
        )
        return response

    def _generate_openai(self, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        completion = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )
        input_tokens = completion.usage.prompt_tokens
        output_tokens = completion.usage.completion_tokens
        SERVED_MODELS.add((self.model, getattr(completion, "model", self.model), getattr(completion, "system_fingerprint", None)))
        return LLMResponse(
            text=completion.choices[0].message.content or "",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=llm_cost(self.model, input_tokens, output_tokens),
            latency_ms=0.0,
            model=self.model,
        )

    def _generate_anthropic(self, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        # temperature is not sent: API version 2026-10-21 (anthropic SDK >= 2.x) rejects
        # sampling parameters on every model. Determinism therefore differs from the
        # OpenAI path (temperature 0), which docs/RQ4_topk_llm.md reports
        kwargs: dict = {}
        if self._config.claude_thinking == "off" and self.model in _THINKING_OFF:
            kwargs["thinking"] = _THINKING_OFF[self.model]
        # No server-side refusal fallback: a fallback would answer with a different
        # model and silently mix two models into one run; refusals are counted instead
        message = self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            **kwargs,
        )
        if message.stop_reason == "refusal":
            category = getattr(getattr(message, "stop_details", None), "category", None)
            logger.warning(f"[{self.model}] odmowa (stop_reason=refusal, kategoria={category})")
        input_tokens = message.usage.input_tokens
        output_tokens = message.usage.output_tokens
        SERVED_MODELS.add((self.model, getattr(message, "model", self.model), None))
        # With thinking on, the first block is a thinking block, not the answer
        text = "".join(b.text for b in message.content if b.type == "text")
        return LLMResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=llm_cost(self.model, input_tokens, output_tokens),
            latency_ms=0.0,
            model=self.model,
            refused=message.stop_reason == "refusal",
        )

RAG_REFUSAL_ANSWER = "I don't have enough information to answer this question."

RAG_SYSTEM_PROMPT = f"""You are a helpful product information assistant.
Answer the user's question based ONLY on the provided product information context.
If the answer cannot be found in the context, respond with exactly: "{RAG_REFUSAL_ANSWER}"
Be concise and factual."""

# RQ5 E5.3: RAG_SYSTEM_PROMPT without its refusal sentence, so the refusal instruction is
# the only difference between the two
RAG_SYSTEM_PROMPT_NO_REFUSAL = """You are a helpful product information assistant.
Answer the user's question based ONLY on the provided product information context.
Be concise and factual."""


def build_rag_prompt(question: str, contexts: list[str]) -> str:
    context_block = "\n\n---\n\n".join(
        f"[Context {i + 1}]\n{ctx}" for i, ctx in enumerate(contexts)
    )
    return f"Product Information:\n\n{context_block}\n\nQuestion: {question}"
