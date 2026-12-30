"""Base entity for AI Task integration."""

from __future__ import annotations

import json
import mimetypes
from typing import Any

import aiohttp

try:
    # Home Assistant >= 2026.9: core converts LLM tool schemas with probatio
    # (see homeassistant/helpers/llm.py). Its selector serializer returns
    # probatio.UNSUPPORTED markers for constructs it cannot map.
    from probatio import UNSUPPORTED, to_openapi as convert_schema
except ModuleNotFoundError:  # Home Assistant < 2026.9
    from voluptuous_openapi import convert as convert_schema

    UNSUPPORTED = object()

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntry, ConfigSubentry
from homeassistant.const import CONF_API_KEY
from homeassistant.helpers import device_registry as dr, llm
from homeassistant.helpers.entity import DeviceInfo
from homeassistant.exceptions import HomeAssistantError

from .const import (
    CONF_CHAT_MODEL,
    CONF_CUSTOM_CHAT_MODEL,
    CONF_MAX_TOKENS,
    CONF_PROMPT,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PROMPT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    DOMAIN,
    ERROR_GETTING_RESPONSE,
    INTEGRATION_VERSION,
    LOGGER,
    RECOMMENDED_CHAT_MODEL,
)
from .helpers import DashScopeAPIClient, file_to_data_uri

# Max number of tool iterations to prevent infinite loops
MAX_TOOL_ITERATIONS = 10


def _sanitize_schema(value: Any) -> Any:
    """Return a JSON-serializable copy of a converted schema fragment.

    HA's selector serializer can embed probatio.UNSUPPORTED markers
    (class ``_Unsupported``) that would make json.dumps() of the request
    payload fail with "Object of type _Unsupported is not JSON serializable".
    """
    if value is UNSUPPORTED:
        return {}
    if isinstance(value, dict):
        return {key: _sanitize_schema(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_schema(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        json.dumps(value)
    except TypeError:
        return {}
    return value


def _ensure_object_schema(schema: Any) -> dict[str, Any]:
    """Normalize a tool parameter schema to a JSON object root.

    OpenAI-compatible APIs expect ``parameters`` to be an object schema.
    Some tools (e.g. HassStartTimer) convert to a root union (anyOf/oneOf),
    which many APIs reject. Prefer an object branch when present, otherwise
    drop composition keywords at the root.
    """
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}

    for union_key in ("anyOf", "oneOf"):
        if union_key not in schema:
            continue
        branches = [b for b in (schema.get(union_key) or []) if isinstance(b, dict)]
        object_branches = [
            branch
            for branch in branches
            if branch.get("type") == "object" or "properties" in branch
        ]
        if object_branches:
            chosen = dict(object_branches[0])
            for key, value in schema.items():
                if key not in {"anyOf", "oneOf", "allOf", "not"}:
                    chosen.setdefault(key, value)
            schema = chosen
        else:
            schema = {
                key: value
                for key, value in schema.items()
                if key not in {"anyOf", "oneOf", "allOf", "not"}
            }
        break

    if "properties" in schema or schema.get("type") == "object":
        schema.setdefault("type", "object")
        schema.setdefault("properties", {})
        return schema

    # Last resort: wrap non-object schemas so the API accepts the tool.
    return {
        "type": "object",
        "properties": {"value": schema} if schema else {},
        "additionalProperties": True,
    }


def _format_tool(tool: llm.Tool, custom_serializer: Any | None) -> dict[str, Any]:
    """Format HA tool to OpenAI-compatible format."""
    tool_spec = {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
        }
    }

    # Convert parameters schema if provided
    parameters = getattr(tool, "parameters", None)
    inner_schema = getattr(parameters, "schema", None)
    if parameters is not None and (inner_schema is None or inner_schema):
        try:
            # HA >= 2026.9: probatio.to_openapi; older HA: voluptuous_openapi
            schema = convert_schema(parameters, custom_serializer=custom_serializer)
            schema = _ensure_object_schema(_sanitize_schema(schema))
            tool_spec["function"]["parameters"] = schema
            LOGGER.debug("Converted tool %s parameters: %s", tool.name, schema)
        except Exception as err:
            LOGGER.warning("Failed to convert parameters for tool %s: %s", tool.name, err)
            # Fallback to empty parameters
            tool_spec["function"]["parameters"] = {
                "type": "object",
                "properties": {},
            }

    return tool_spec


class AITaskBaseEntity:
    """Base entity for AI Task."""

    _attr_icon = "mdi:robot-outline"

    def __init__(self, entry: ConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the entity."""
        self.entry = entry
        self.subentry = subentry
        self._attr_name = subentry.title
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="ha_ai_task",
            model="AI Task Integration",
            sw_version=INTEGRATION_VERSION,
            entry_type=dr.DeviceEntryType.SERVICE,
        )

    @property
    def available(self) -> bool:
        """Return if entity is available."""
        return self.entry.runtime_data is not None

    @property
    def session(self) -> aiohttp.ClientSession:
        """Return the HTTP session."""
        return self.entry.runtime_data

    @property
    def api_key(self) -> str:
        """Return the API key."""
        return self.entry.data[CONF_API_KEY]

    @property
    def client(self) -> DashScopeAPIClient:
        """Return the AI API client."""
        return DashScopeAPIClient(self.session, self.api_key)

    def _get_option(self, key: str, default: Any = None) -> Any:
        """Get option from subentry data."""
        return self.subentry.data.get(key, default)

    @property
    def agent_id(self) -> str:
        """Return the conversation agent id used in chat log records."""
        return getattr(self, "entity_id", None) or self.entry.entry_id


class AITaskLLMBaseEntity(AITaskBaseEntity):
    """Base entity for LLM-based entities."""

    _attr_icon = "mdi:brain"


    async def _async_handle_chat_log(
        self,
        chat_log: conversation.ChatLog,
        structure: dict[str, Any] | None = None,
    ) -> None:
        """Handle a chat log by calling the AI API with function calling support."""

        # Get configuration
        # Priority: custom_chat_model > chat_model > default
        custom_model = self._get_option(CONF_CUSTOM_CHAT_MODEL)
        if custom_model and custom_model.strip():
            model = custom_model.strip()
            LOGGER.debug("Using custom chat model: %s", model)
        else:
            model = (
                str(self._get_option(CONF_CHAT_MODEL) or "").strip()
                or RECOMMENDED_CHAT_MODEL
            )
            LOGGER.debug("Using predefined chat model: %s", model)

        temperature = self._get_option(CONF_TEMPERATURE, DEFAULT_TEMPERATURE)
        top_p = self._get_option(CONF_TOP_P, DEFAULT_TOP_P)
        max_tokens = self._get_option(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS)
        prompt = self._get_option(CONF_PROMPT, DEFAULT_PROMPT)

        # Extract tools from chat_log if available
        tools = None
        custom_serializer = getattr(llm, "selector_serializer", None)
        if chat_log.llm_api:
            tools = [
                _format_tool(tool, chat_log.llm_api.custom_serializer)
                for tool in chat_log.llm_api.tools
            ]
            custom_serializer = chat_log.llm_api.custom_serializer
            LOGGER.info("Extracted %d tools from chat_log.llm_api", len(tools))

        # Iterate up to MAX_TOOL_ITERATIONS to handle tool calls
        for iteration in range(MAX_TOOL_ITERATIONS):
            LOGGER.debug("Tool calling iteration %d/%d", iteration + 1, MAX_TOOL_ITERATIONS)

            # Prepare messages from chat_log
            messages = await self._async_prepare_messages_from_chat_log(
                chat_log, prompt, structure, custom_serializer
            )

            LOGGER.debug("Sending %d messages to AI API (iteration %d)", len(messages), iteration + 1)
            LOGGER.debug("Message roles: %s", [msg.get("role") for msg in messages])

            try:
                # Call AI API with tools
                response = await self.client.generate_text(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    tools=tools,
                )

                LOGGER.debug("Received AI API response (iteration %d): %s", iteration + 1, response)

                # Extract response
                if "choices" not in response or not response["choices"]:
                    LOGGER.error("Empty response from AI API: %s", response)
                    raise HomeAssistantError(ERROR_GETTING_RESPONSE)

                choice = response["choices"][0]
                message = choice.get("message", {})

                # Check for tool calls
                tool_calls = message.get("tool_calls")
                content = message.get("content")
                finish_reason = choice.get("finish_reason")

                # Handle edge case: finish_reason='tool_calls' but tool_calls is None
                # This can happen with VL models that don't fully support function calling
                if finish_reason == "tool_calls" and not tool_calls:
                    LOGGER.error(
                        "Model returned finish_reason='tool_calls' but tool_calls is None. "
                        "This usually means the model doesn't fully support function calling. "
                        "Consider using qwen3.6-flash instead of VL models for better function calling support."
                    )
                    # Treat as final response with empty content
                    assistant_content = conversation.AssistantContent(
                        agent_id=self.agent_id,
                        content="抱歉，我遇到了一个问题。请尝试切换到 qwen-plus 或 qwen3.6-flash 模型以获得更好的设备控制支持。"
                    )
                    chat_log.content.append(assistant_content)
                    break

                # Handle truncation for reasoning models (e.g. qwen3.6-flash)
                # When max_tokens is too tight for the reasoning overhead, models may
                # hit the length limit mid-response. We handle each case gracefully.
                if finish_reason == "length":
                    LOGGER.warning(
                        "Model response was truncated (finish_reason='length'). "
                        "Token limit may be insufficient for reasoning models. "
                        "Consider increasing max_tokens (current: %d).", max_tokens
                    )
                    if tool_calls:
                        # Never execute a tool call whose arguments were cut off.
                        LOGGER.warning(
                            "Truncated response contains tool_calls; refusing to execute incomplete tool calls"
                        )
                        response_text = (
                            "抱歉，响应因长度限制被截断，工具调用未执行。"
                            "请在设置中增加 max_tokens 后重试。"
                        )
                    elif content:
                        # Content truncated but we got something useful
                        response_text = content
                    else:
                        # No content and no tool_calls — safe fallback
                        response_text = "抱歉，响应被截断了。请在设置中增加 max_tokens 后重试。"

                    assistant_content = conversation.AssistantContent(
                        agent_id=self.agent_id,
                        content=response_text,
                    )
                    chat_log.content.append(assistant_content)
                    break

                # Add assistant message to chat_log
                if tool_calls:
                    # Model wants to call tools
                    LOGGER.info("Model requested %d tool calls", len(tool_calls))

                    # Convert to HA ToolInput format
                    ha_tool_calls = []
                    invalid_tool_call: str | None = None
                    for tool_call in tool_calls:
                        function = tool_call.get("function", {})
                        tool_name = function.get("name")
                        tool_args = function.get("arguments")

                        # Parse arguments if it's a string
                        if isinstance(tool_args, str):
                            if tool_args.strip():
                                try:
                                    tool_args = json.loads(tool_args)
                                except json.JSONDecodeError as err:
                                    LOGGER.error(
                                        "Failed to parse arguments for tool %s: %s",
                                        tool_name,
                                        err,
                                    )
                                    invalid_tool_call = tool_name or "unknown"
                                    break
                            else:
                                tool_args = {}
                        elif tool_args is None:
                            tool_args = {}
                        elif not isinstance(tool_args, dict):
                            LOGGER.error(
                                "Tool %s arguments are not a JSON object: %r",
                                tool_name,
                                tool_args,
                            )
                            invalid_tool_call = tool_name or "unknown"
                            break

                        ha_tool_calls.append(
                            llm.ToolInput(
                                tool_name=tool_name,
                                tool_args=tool_args,
                                # Preserve the provider's id so the tool result can
                                # reference the exact call when sent back.
                                id=tool_call.get("id") or f"call_{len(ha_tool_calls)}",
                            )
                        )

                    if invalid_tool_call:
                        # Do not call HA tools with guessed/empty arguments.
                        assistant_content = conversation.AssistantContent(
                            agent_id=self.agent_id,
                            content=(
                                f"抱歉，模型返回的工具调用参数无效（{invalid_tool_call}），"
                                "无法执行。请重试。"
                            ),
                        )
                        chat_log.content.append(assistant_content)
                        break

                    # Add assistant content with tool calls
                    assistant_content = conversation.AssistantContent(
                        agent_id=self.agent_id,
                        content=content or "",  # Content may be empty when calling tools
                        tool_calls=ha_tool_calls,
                    )
                    chat_log.content.append(assistant_content)

                    # Execute tools via HA's conversation system
                    if chat_log.llm_api:
                        for tool_call_input in ha_tool_calls:
                            try:
                                # Execute the tool
                                tool_result = await chat_log.llm_api.async_call_tool(tool_call_input)

                                # HA 2026.10 renamed the field to `result` and it
                                # expects an llm.ToolResult instance.
                                tool_result_content = conversation.ToolResultContent(
                                    agent_id=self.agent_id,
                                    tool_call_id=tool_call_input.id,
                                    tool_name=tool_call_input.tool_name,
                                    result=tool_result,
                                )
                                chat_log.content.append(tool_result_content)

                                LOGGER.debug("Tool %s executed successfully", tool_call_input.tool_name)

                            except Exception as err:
                                LOGGER.error("Error executing tool %s: %s", tool_call_input.tool_name, err)
                                # Add error result with required parameters
                                error_result = conversation.ToolResultContent(
                                    agent_id=self.agent_id,
                                    tool_call_id=tool_call_input.id,
                                    tool_name=tool_call_input.tool_name,
                                    result=llm.ToolResult(data={"error": str(err)}, error=True),
                                )
                                chat_log.content.append(error_result)

                    # Continue loop to send tool results back to model
                    continue

                else:
                    # No tool calls, final response
                    if content:
                        assistant_content = conversation.AssistantContent(
                            agent_id=self.agent_id,
                            content=content
                        )
                        chat_log.content.append(assistant_content)
                        LOGGER.debug("Added final assistant response to chat_log")
                    else:
                        LOGGER.warning("Empty content in final response, adding fallback")
                        assistant_content = conversation.AssistantContent(
                            agent_id=self.agent_id,
                            content="已处理完毕。",
                        )
                        chat_log.content.append(assistant_content)

                    # Done, exit loop
                    break

            except conversation.ConverseError:
                # Re-raise ConverseError as-is
                raise
            except Exception as err:
                LOGGER.error("Error calling AI API (iteration %d): %s", iteration + 1, err, exc_info=True)
                raise HomeAssistantError(f"Error calling AI API: {err}") from err

        else:
            # Reached MAX_TOOL_ITERATIONS without finishing
            LOGGER.warning("Reached maximum tool iterations (%d), stopping", MAX_TOOL_ITERATIONS)

        # Safety: ensure chat_log ends with AssistantContent
        # Reasoning models may leave chat_log in an unexpected state (e.g. after
        # finish_reason="length" or empty content), which causes HA to throw
        # "Unexpected error during intent recognition" in async_get_result_from_chat_log.
        if not chat_log.content or not isinstance(chat_log.content[-1], conversation.AssistantContent):
            LOGGER.warning(
                "Chat log does not end with AssistantContent (last: %s), adding fallback",
                type(chat_log.content[-1]).__name__ if chat_log.content else "None",
            )
            chat_log.content.append(
                conversation.AssistantContent(
                    agent_id=self.agent_id,
                    content="已处理完毕。",
                )
            )

    async def _async_prepare_messages_from_chat_log(
        self,
        chat_log: conversation.ChatLog,
        prompt: str | None,
        structure: dict[str, Any] | None,
        custom_serializer: Any,
    ) -> list[dict[str, Any]]:
        """Prepare messages list from chat_log content."""
        messages = []

        # Process chat_log content
        for content in chat_log.content:
            if isinstance(content, conversation.SystemContent):
                # Add system content from HA
                messages.append({"role": "system", "content": content.content})
                LOGGER.debug("Added SystemContent: %d chars", len(content.content))

            elif isinstance(content, conversation.UserContent):
                # Add user message
                if content.attachments:
                    # Multi-modal content with images
                    message_content = []
                    if content.content:
                        message_content.append({"type": "text", "text": content.content})

                    # Add image attachments
                    for attachment in content.attachments:
                        mime_type = (attachment.mime_type or "").strip().lower()
                        if not mime_type:
                            mime_type = (
                                mimetypes.guess_type(str(attachment.path))[0] or ""
                            )
                        mime_type = mime_type.split(";", 1)[0].strip().lower()
                        if mime_type == "image/jpg":
                            mime_type = "image/jpeg"
                        if not mime_type.startswith("image/"):
                            LOGGER.debug(
                                "Skipping non-image attachment %s (%s)",
                                attachment.path,
                                mime_type or "unknown mime type",
                            )
                            continue

                        try:
                            data_uri = await file_to_data_uri(
                                str(attachment.path), mime_type
                            )
                            message_content.append({
                                "type": "image_url",
                                "image_url": {"url": data_uri},
                            })
                        except Exception as err:
                            LOGGER.error("Failed to read image %s: %s", attachment.path, err)

                    if message_content:
                        messages.append({"role": "user", "content": message_content})
                    else:
                        messages.append({"role": "user", "content": ""})
                else:
                    # Simple text message
                    messages.append({"role": "user", "content": content.content})

            elif isinstance(content, conversation.AssistantContent):
                # Add assistant message
                message = {"role": "assistant"}

                if content.content:
                    message["content"] = content.content

                # Add tool calls if present
                if content.tool_calls:
                    message["tool_calls"] = [
                        {
                            "id": tc.id or f"call_{i}",
                            "type": "function",
                            "function": {
                                "name": tc.tool_name,
                                # OpenAI-compatible APIs require a JSON string.
                                "arguments": (
                                    tc.tool_args
                                    if isinstance(tc.tool_args, str)
                                    else json.dumps(tc.tool_args, ensure_ascii=False, default=str)
                                ),
                            }
                        }
                        for i, tc in enumerate(content.tool_calls)
                    ]

                messages.append(message)

            elif isinstance(content, conversation.ToolResultContent):
                # Add tool result as a tool message
                # OpenAI format requires tool_call_id to match the assistant call.
                result_data = content.result.data
                messages.append({
                    "role": "tool",
                    "tool_call_id": content.tool_call_id,
                    "name": content.tool_name,
                    "content": (
                        result_data
                        if isinstance(result_data, str)
                        else json.dumps(result_data, ensure_ascii=False, default=str)
                    ) if result_data else "{}",
                })
                LOGGER.debug("Added tool result for %s", content.tool_name)

        # Add custom prompt if no system content yet
        has_system_content = any(isinstance(c, conversation.SystemContent) for c in chat_log.content)
        if prompt and not has_system_content:
            messages.insert(0, {"role": "system", "content": prompt})

        # Add structure prompt if needed
        if structure:
            structure_prompt = self._format_structure_prompt(structure, custom_serializer)
            messages.append({"role": "system", "content": structure_prompt})

        return messages

    def _format_structure_prompt(self, structure: dict[str, Any], custom_serializer: Any) -> str:
        """Format structure requirements into a prompt."""
        prompt_parts = [
            "Please respond with a JSON object that matches the following JSON Schema:"
        ]
        schema: Any = None

        # Handle voluptuous/probatio Schema objects
        if hasattr(structure, 'schema'):
            # It's a Schema object - convert to an OpenAPI-ish dict
            try:
                schema = _sanitize_schema(
                    convert_schema(structure, custom_serializer=custom_serializer)
                )
            except Exception as err:
                LOGGER.warning("Failed to convert schema: %s", err)
                schema = structure.schema if isinstance(structure.schema, dict) else None
        elif isinstance(structure, dict):
            schema = structure

        LOGGER.debug("Formatting structure schema: %s", schema)

        if isinstance(schema, dict) and (
            "properties" in schema or schema.get("type") == "object"
        ):
            # OpenAPI / JSON Schema object: include the full schema so nested
            # objects, types and required fields all reach the model.
            prompt_parts.append(json.dumps(schema, ensure_ascii=False, indent=2))
            properties = schema.get("properties")
            required = set(schema.get("required") or [])
            if isinstance(properties, dict) and properties:
                prompt_parts.append("\nFields:")
                for field_name, field_info in properties.items():
                    info = field_info if isinstance(field_info, dict) else {}
                    field_type = info.get("type", "any")
                    if field_type == "array":
                        items = info.get("items")
                        if isinstance(items, dict) and items.get("type"):
                            field_type = f"array<{items['type']}>"
                    field_desc = f"- {field_name} ({field_type})"
                    if field_name in required:
                        field_desc += " [REQUIRED]"
                    description = info.get("description")
                    if description:
                        field_desc += f": {description}"
                    prompt_parts.append(field_desc)
        elif isinstance(schema, dict):
            # Legacy flat field map: {field: {"type": ..., "description": ...}}
            for field_name, field_info in schema.items():
                field_type = field_info.get("type", "string") if isinstance(field_info, dict) else "string"
                description = field_info.get("description", "") if isinstance(field_info, dict) else str(field_info)
                required = field_info.get("required", False) if isinstance(field_info, dict) else False

                field_desc = f"- {field_name} ({field_type})"
                if required:
                    field_desc += " [REQUIRED]"
                if description:
                    field_desc += f": {description}"

                prompt_parts.append(field_desc)
        else:
            # Unknown structure format, convert to string
            LOGGER.warning("Unknown structure format: %s", type(structure))
            prompt_parts.append(f"Structure: {structure}")

        prompt_parts.append("\nRespond only with valid JSON, no additional text.")

        return "\n".join(prompt_parts)
