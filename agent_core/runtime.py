import asyncio
from dataclasses import dataclass, field
from typing import Any

from .gateway import (
    BaseModelGateway,
    ModelResponse,
    TokenUsage,
)
from .tools import (
    ToolExecutor,
    ToolResult,
)

# ============================================================
# 1. Agent Exceptions
# ============================================================


class AgentError(Exception):
    pass


class StepLimitExceeded(AgentError):
    pass


class TokenLimitExceeded(AgentError):
    pass


class ToolCallLimitExceeded(AgentError):
    pass


class AgentTimeoutError(AgentError):
    pass


class InvalidModelResponse(AgentError):
    pass


@dataclass
class AgentConfig:
    name: str = "default_agent"

    system_prompt: str = (
        "Help the user achieve their goal. Report only work you actually performed."
    )
    max_steps: int = 8
    max_tool_calls: int = 12
    max_tokens: int = 30000
    timeout: float = 180

    def __post_init__(self):
        if not self.name.strip() or not self.system_prompt.strip():
            raise ValueError("Missing name or prompt")
        if (
            min(self.max_steps, self.max_tokens, self.timeout) <= 0
            or self.max_tool_calls < 0
        ):
            raise ValueError("Invalid limits")


@dataclass
class AgentResult:
    agent_name: str
    content: str
    model: str
    steps: int
    usage: TokenUsage
    tool_results: list[ToolResult] = field(default_factory=list)
    duration: float = 0

    @property
    def total_tokens(self):
        return self.usage.total_tokens

    @property
    def tool_call_count(self):
        return len(self.tool_results)


class AgentRuntime:
    def __init__(
        self,
        gateway: BaseModelGateway,
        tool_executor: ToolExecutor,
        config: AgentConfig | None = None,
    ):
        self.gateway = gateway
        self.tool_executor = tool_executor
        self.config = config or AgentConfig()

    async def run(self, user_input: str) -> AgentResult:
        if not user_input.strip():
            raise ValueError("Empty input")
        loop = asyncio.get_running_loop()
        start = loop.time()
        deadline = asyncio.timeout(self.config.timeout)
        try:
            async with deadline:
                result = await self._execute(user_input)
        except TimeoutError as exc:
            if not deadline.expired():
                raise
            raise AgentTimeoutError("Agent timed out") from exc
        result.duration = loop.time() - start
        return result

    async def _execute(self, prompt: str) -> AgentResult:
        cfg = self.config
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": cfg.system_prompt},
            {"role": "user", "content": prompt},
        ]
        usage = TokenUsage()
        results: list[ToolResult] = []
        for step in range(1, cfg.max_steps + 1):
            response: ModelResponse = await self.gateway.generate(
                messages=messages.copy(), tools=self.tool_executor.get_schemas()
            )
            usage.input_tokens += response.usage.input_tokens
            usage.output_tokens += response.usage.output_tokens
            if usage.total_tokens > cfg.max_tokens:
                raise TokenLimitExceeded()
            if response.finish_reason in ("length", "content_filter"):
                raise InvalidModelResponse(response.finish_reason)
            if not response.has_tool_calls:
                if not (response.content or "").strip():
                    raise InvalidModelResponse("Empty response")
                return AgentResult(
                    cfg.name, response.content, response.model, step, usage, results
                )
            calls = response.tool_calls
            if len(results) + len(calls) > cfg.max_tool_calls:
                raise ToolCallLimitExceeded()
            if len({c.id for c in calls}) != len(calls) or any(
                not c.id or not c.name for c in calls
            ):
                raise InvalidModelResponse("Invalid tool calls")
            if usage.total_tokens >= cfg.max_tokens:
                raise TokenLimitExceeded()
            if step == cfg.max_steps:
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": c.arguments},
                        }
                        for c in calls
                    ],
                }
            )
            for call in calls:
                result = await self.tool_executor.execute(call)
                results.append(result)
                messages.append(result.to_message())
        raise StepLimitExceeded()
