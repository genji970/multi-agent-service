import asyncio
import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator

from .gateway import ToolCall

# ============================================================
# 1. Tool Definition
# ============================================================


@dataclass
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]
    function: Callable[..., Any]

    def to_schema(self) -> dict[str, Any]:

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# ============================================================
# 2. Tool Result
# ============================================================


@dataclass
class ToolResult:
    tool_call_id: str
    name: str
    success: bool

    result: Any = None
    error: str | None = None

    def to_message(self) -> dict[str, Any]:

        content = {
            "success": self.success,
            "result": self.result,
            "error": self.error,
        }

        return {
            "role": "tool",
            "tool_call_id": self.tool_call_id,
            "content": json.dumps(
                content,
                ensure_ascii=False,
                default=str,
            ),
        }


# ============================================================
# 3. Tool Registry
# ============================================================


class ToolRegistry:
    def __init__(self):

        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:

        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")

        if not callable(tool.function):
            raise TypeError(f"Tool function must be callable: {tool.name}")

        Draft202012Validator.check_schema(tool.parameters)
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:

        if name not in self._tools:
            raise KeyError(f"Tool not found: {name}")

        del self._tools[name]

    def get(self, name: str) -> ToolDefinition | None:

        return self._tools.get(name)

    def exists(self, name: str) -> bool:

        return name in self._tools

    def list_tools(self) -> list[str]:

        return list(self._tools.keys())

    def get_schemas(
        self,
        allowed_tools: set[str] | None = None,
    ) -> list[dict[str, Any]]:

        return [
            tool.to_schema()
            for tool in self._tools.values()
            if allowed_tools is None or tool.name in allowed_tools
        ]

    def __len__(self) -> int:

        return len(self._tools)


# ============================================================
# 4. Tool Executor
# ============================================================


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        allowed_tools: set[str] | None = None,
        timeout: float = 30.0,
    ):

        if timeout <= 0:
            raise ValueError("Timeout must be positive.")

        self.registry = registry
        self.timeout = timeout

        self.allowed_tools = (
            frozenset(allowed_tools) if allowed_tools is not None else None
        )

    def get_schemas(self) -> list[dict[str, Any]]:

        return self.registry.get_schemas(
            allowed_tools=(
                set(self.allowed_tools) if self.allowed_tools is not None else None
            )
        )

    async def execute(
        self,
        tool_call: ToolCall,
    ) -> ToolResult:

        tool = self.registry.get(tool_call.name)

        if tool is None:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                success=False,
                error=f"Unknown tool: {tool_call.name}",
            )

        if self.allowed_tools is not None and tool_call.name not in self.allowed_tools:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                success=False,
                error=f"Permission denied: {tool_call.name}",
            )

        try:
            arguments = self._parse_arguments(tool_call.arguments)

            self._validate_arguments(
                tool=tool,
                arguments=arguments,
            )

            result = await asyncio.wait_for(
                self._invoke(
                    function=tool.function,
                    arguments=arguments,
                ),
                timeout=self.timeout,
            )

            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                success=True,
                result=result,
            )

        except TimeoutError:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                success=False,
                error=f"Tool timed out after {self.timeout} seconds.",
            )

        except (ValueError, TypeError) as error:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                success=False,
                error=str(error),
            )

        except Exception:  # noqa: BLE001 - isolate plugin errors
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                success=False,
                error="Tool execution failed.",
            )

    @staticmethod
    def _parse_arguments(
        arguments: str,
    ) -> dict[str, Any]:

        try:
            data = json.loads(arguments)

        except json.JSONDecodeError as error:
            raise ValueError("Invalid JSON arguments.") from error

        if not isinstance(data, dict):
            raise TypeError("Tool arguments must be a JSON object.")

        return data

    @staticmethod
    def _validate_arguments(
        tool: ToolDefinition,
        arguments: dict[str, Any],
    ) -> None:

        validator = Draft202012Validator(tool.parameters)
        error = next(validator.iter_errors(arguments), None)
        if error:
            raise ValueError(f"Invalid arguments ({error.validator})")
        inspect.signature(tool.function).bind(**arguments)

    @staticmethod
    async def _invoke(
        function: Callable[..., Any],
        arguments: dict[str, Any],
    ) -> Any:

        if inspect.iscoroutinefunction(function):
            return await function(**arguments)

        result = await asyncio.to_thread(
            function,
            **arguments,
        )

        if inspect.isawaitable(result):
            return await result

        return result


def create_default_registry() -> ToolRegistry:
    return ToolRegistry()
