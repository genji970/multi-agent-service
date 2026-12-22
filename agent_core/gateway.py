from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI

# ============================================================
# 1. Token Usage
# ============================================================


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


# ============================================================
# 2. Tool Call
# ============================================================


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


# ============================================================
# 3. Model Response
# ============================================================


@dataclass
class ModelResponse:
    model: str
    content: str | None

    tool_calls: list[ToolCall] = field(default_factory=list)

    usage: TokenUsage = field(default_factory=TokenUsage)

    finish_reason: str | None = None

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


# ============================================================
# 4. Base Model Gateway
# ============================================================


class BaseModelGateway(ABC):
    @abstractmethod
    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        pass

    @abstractmethod
    async def close(self) -> None:
        pass


# ============================================================
# 5. OpenAI Gateway
# ============================================================


class OpenAIGateway(BaseModelGateway):
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        max_retries: int = 2,
        base_url: str | None = None,
    ):

        if not api_key or not api_key.strip():
            raise ValueError("API key is required.")

        if not model or not model.strip():
            raise ValueError("Model name is required.")

        if timeout <= 0:
            raise ValueError("Timeout must be positive.")

        if max_retries < 0:
            raise ValueError("Max retries cannot be negative.")

        self.model = model

        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url or "https://api.openai.com/v1",
            timeout=timeout,
            max_retries=max_retries,
        )

    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelResponse:

        if not messages:
            raise ValueError("Messages cannot be empty.")

        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }

        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"

        response = await self.client.chat.completions.create(**request)

        if not response.choices:
            raise RuntimeError("Model returned no choices.")

        choice = response.choices[0]
        message = choice.message

        tool_calls: list[ToolCall] = []

        for tool_call in message.tool_calls or []:
            if tool_call.type != "function":
                raise RuntimeError(f"Unsupported tool type: {tool_call.type}")

            tool_calls.append(
                ToolCall(
                    id=tool_call.id,
                    name=tool_call.function.name,
                    arguments=tool_call.function.arguments,
                )
            )

        usage = TokenUsage()

        if response.usage:
            usage = TokenUsage(
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
            )

        return ModelResponse(
            model=response.model,
            content=message.content,
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=choice.finish_reason,
        )

    async def close(self) -> None:

        await self.client.close()
