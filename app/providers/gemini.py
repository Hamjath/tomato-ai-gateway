import json
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4
from google import genai
from google.genai import types
from app.config import get_settings
from app.providers.base import BaseProvider
from app.schemas import ChatMessage, ChatResponse, UsageInfo


class GeminiProvider(BaseProvider):
    name = "gemini"

    def __init__(self) -> None:
        settings = get_settings()
        self.default_model = settings.gemini_model
        self.client = genai.Client(api_key=settings.gemini_api_key)

    async def aclose(self) -> None:
        await self.client.aio.aclose()

    def _build_contents(
        self, messages: list[ChatMessage]
    ) -> tuple[str | None, list[types.Content]]:
        system_parts: list[str] = []
        contents: list[types.Content] = []

        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.content or "")
            elif msg.role == "tool":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=msg.name or "tool",
                                response={"result": msg.content or ""},
                            )
                        ],
                    )
                )
            elif msg.role == "assistant" and msg.tool_calls:
                parts = []
                for call in msg.tool_calls:
                    function = call.get("function", {})
                    arguments = function.get("arguments", "{}")
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    parts.append(
                        types.Part.from_function_call(
                            name=function.get("name", ""),
                            args=arguments,
                        )
                    )
                contents.append(types.Content(role="model", parts=parts))
            else:
                role = "model" if msg.role == "assistant" else "user"
                contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part.from_text(text=msg.content or "")],
                    )
                )

        system_instruction = "\n".join(system_parts) if system_parts else None
        return system_instruction, contents

    async def generate(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 0.7,
        request_id: str = "",
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> ChatResponse:
        target_model = model or self.default_model
        system_instruction, contents = self._build_contents(messages)

        declarations = []
        for tool in tools or []:
            function = tool.get("function", {})
            declarations.append(
                types.FunctionDeclaration(
                    name=function.get("name", ""),
                    description=function.get("description", ""),
                    parameters_json_schema=function.get("parameters", {}),
                )
            )
        config_options: dict[str, Any] = {
            "temperature": temperature,
            "system_instruction": system_instruction,
        }
        if max_tokens is not None:
            config_options["max_output_tokens"] = max_tokens
        if top_p is not None:
            config_options["top_p"] = top_p
        if response_format:
            config_options["response_mime_type"] = "application/json"
            json_schema = response_format.get("json_schema")
            schema = json_schema.get("schema") if isinstance(json_schema, dict) else None
            if isinstance(schema, dict):
                config_options["response_schema"] = schema
        config = types.GenerateContentConfig(
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
            **config_options,
        )

        response = await self.client.aio.models.generate_content(
            model=target_model,
            contents=contents,
            config=config,
        )

        usage_meta = getattr(response, "usage_metadata", None)
        usage = (
            UsageInfo(
                input_tokens=getattr(usage_meta, "prompt_token_count", None),
                output_tokens=getattr(usage_meta, "candidates_token_count", None),
                total_tokens=getattr(usage_meta, "total_token_count", None),
            )
            if usage_meta
            else None
        )
        tool_calls = []
        for candidate in response.candidates or []:
            for part in (
                candidate.content.parts or [] if candidate.content else []
            ):
                function_call = part.function_call
                if function_call:
                    tool_calls.append(
                        {
                            "id": f"call_{uuid4().hex}",
                            "type": "function",
                            "function": {
                                "name": function_call.name,
                                "arguments": json.dumps(function_call.args or {}),
                            },
                        }
                    )

        return ChatResponse(
            request_id=request_id,
            provider=self.name,
            model=target_model,
            content=response.text or "",
            usage=usage,
            tool_calls=tool_calls or None,
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 0.7,
        request_id: str = "",
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> AsyncIterator[str | dict[str, Any]]:
        target_model = model or self.default_model
        system_instruction, contents = self._build_contents(messages)

        declarations = []
        for tool in tools or []:
            function = tool.get("function", {})
            declarations.append(
                types.FunctionDeclaration(
                    name=function.get("name", ""),
                    description=function.get("description", ""),
                    parameters_json_schema=function.get("parameters", {}),
                )
            )
        config_options: dict[str, Any] = {
            "temperature": temperature,
            "system_instruction": system_instruction,
        }
        if max_tokens is not None:
            config_options["max_output_tokens"] = max_tokens
        if top_p is not None:
            config_options["top_p"] = top_p
        config = types.GenerateContentConfig(
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
            **config_options,
        )

        async for chunk in await self.client.aio.models.generate_content_stream(
            model=target_model,
            contents=contents,
            config=config,
        ):
            if chunk.text:
                yield chunk.text
            for candidate in chunk.candidates or []:
                for part in (
                    candidate.content.parts or [] if candidate.content else []
                ):
                    function_call = part.function_call
                    if function_call:
                        yield {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": f"call_{uuid4().hex}",
                                    "type": "function",
                                    "function": {
                                        "name": function_call.name,
                                        "arguments": json.dumps(function_call.args or {}),
                                    },
                                }
                            ]
                        }
            usage_meta = getattr(chunk, "usage_metadata", None)
            if usage_meta:
                yield {
                    "usage": {
                        "input_tokens": getattr(usage_meta, "prompt_token_count", 0),
                        "output_tokens": getattr(usage_meta, "candidates_token_count", 0),
                        "total_tokens": getattr(usage_meta, "total_token_count", 0),
                    }
                }