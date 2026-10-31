import logging
import time
from typing import Literal

from shared.config import Config
from shared.cost_calculator import llm_cost
from shared.types import LLMResponse

logger = logging.getLogger(__name__)

LLMModel = Literal[
    "gpt-4o-mini",
    "gpt-4o",
    "claude-3-5-haiku-20241022",
    "claude-3-5-sonnet-20241022",
]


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
        return LLMResponse(
            text=completion.choices[0].message.content or "",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=llm_cost(self.model, input_tokens, output_tokens),
            latency_ms=0.0,
            model=self.model,
        )

    def _generate_anthropic(self, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        message = self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            temperature=temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        input_tokens = message.usage.input_tokens
        output_tokens = message.usage.output_tokens
        text = message.content[0].text if message.content else ""
        return LLMResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=llm_cost(self.model, input_tokens, output_tokens),
            latency_ms=0.0,
            model=self.model,
        )


RAG_SYSTEM_PROMPT = """You are a helpful product information assistant.
Answer the user's question based ONLY on the provided product information context.
If the answer cannot be found in the context, respond with exactly: "I don't have enough information to answer this question."
Be concise and factual."""


def build_rag_prompt(question: str, contexts: list[str]) -> str:
    context_block = "\n\n---\n\n".join(
        f"[Context {i + 1}]\n{ctx}" for i, ctx in enumerate(contexts)
    )
    return f"Product Information:\n\n{context_block}\n\nQuestion: {question}"
