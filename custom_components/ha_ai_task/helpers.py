"""Helper functions for the AI Task integration."""

from __future__ import annotations

import aiohttp
import base64
import json
import re
from typing import Any
from urllib.parse import urlparse

from homeassistant.exceptions import HomeAssistantError

from .const import (
    DECISION_ENDPOINT_TEMPLATE,
    DECISION_REGIONS,
    DEFAULT_TTS_VOICE,
    ERROR_GETTING_RESPONSE,
    ERROR_INVALID_RESPONSE,
    LOGGER,
    DASHSCOPE_API_BASE,
)


class DashScopeAPIClient:
    """Client for DashScope compatible-mode + native API."""

    def __init__(self, session: aiohttp.ClientSession, api_key: str) -> None:
        """Initialize the client."""
        self.session = session
        self.api_key = api_key
        self.compat_base = DASHSCOPE_API_BASE
        self.native_base = "https://dashscope.aliyuncs.com/api/v1/"
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    async def generate_text(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 2048,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        """Generate text using DashScope compatible-mode API with optional function calling."""

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            # Disable reasoning for models that support it (e.g. qwen3.6-flash).
            # Non-reasoning models simply ignore this parameter.
            "enable_thinking": False,
        }

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
            LOGGER.debug("Added %d tools to payload with tool_choice=%s", len(tools), tool_choice)

        try:
            url = f"{self.compat_base}v1/chat/completions"
            headers = {**self.headers}

            LOGGER.debug("Sending DashScope request to %s", url)

            async with self.session.post(
                url,
                headers=headers,
                json=payload,
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    LOGGER.error("DashScope API error: %s - %s", response.status, error_text)
                    raise HomeAssistantError(f"DashScope API error: {response.status}")

                result = await response.json()
                if "choices" in result:
                    return result
                else:
                    LOGGER.error("Invalid DashScope response format: %s", result)
                    raise HomeAssistantError(ERROR_INVALID_RESPONSE)

        except aiohttp.ClientError as err:
            LOGGER.error("Network error calling DashScope API: %s", err)
            raise HomeAssistantError(ERROR_GETTING_RESPONSE) from err
        except json.JSONDecodeError as err:
            LOGGER.error("Failed to decode DashScope JSON response: %s", err)
            raise HomeAssistantError(ERROR_INVALID_RESPONSE) from err

    async def generate_image(
        self,
        model: str,
        prompt: str,
        image_url: str | None = None,
        size: str | None = None,
        n: int = 1,
        negative_prompt: str | None = None,
        prompt_extend: bool | None = None,
    ) -> dict[str, Any]:
        """Generate or edit image using DashScope native multimodal generation API.

        Args:
            model: Model ID (e.g. qwen-image-2.0-pro, qwen-image-3.0)
            prompt: Text prompt
            image_url: Optional input image URL or data URI (for image editing)
            size: Image size (e.g. 2048*1536). If omitted for editing mode,
                  API will auto-match input image aspect ratio.
            n: Number of images to generate
            negative_prompt: Text describing what NOT to include in the image
            prompt_extend: Override prompt auto-expansion. Default: true for
                           text-to-image, false for image editing.

        Returns:
            Dict with key "data": list of dicts {"url": "..."}
        """
        is_editing = image_url is not None

        # Build content array for the native API
        content = []
        if is_editing:
            content.append({"image": image_url})
        content.append({"text": prompt})

        # Build parameters intelligently based on mode
        parameters = {"n": n}

        if is_editing:
            # Image editing: disable prompt_extend to avoid full redraw
            parameters["prompt_extend"] = False if prompt_extend is None else prompt_extend
            # Don't force size; let API match input image aspect ratio
            if size:
                parameters["size"] = size
        else:
            # Text-to-image: enable prompt_extend by default for better results
            parameters["prompt_extend"] = True if prompt_extend is None else prompt_extend
            parameters["size"] = size or "2048*2048"

        if negative_prompt:
            parameters["negative_prompt"] = negative_prompt

        payload = {
            "model": model,
            "input": {
                "messages": [
                    {
                        "role": "user",
                        "content": content,
                    }
                ]
            },
            "parameters": parameters,
        }

        try:
            url = f"{self.native_base}services/aigc/multimodal-generation/generation"
            headers = {**self.headers}

            LOGGER.debug("Sending DashScope image request to %s (model=%s, has_image=%s, prompt_extend=%s)",
                         url, model, is_editing, parameters.get("prompt_extend"))

            async with self.session.post(
                url, headers=headers, json=payload
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    LOGGER.error("DashScope Image API error: %s - %s",
                                 response.status, error_text)
                    raise HomeAssistantError(f"DashScope Image API error: {response.status}")

                result = await response.json()

            # Parse DashScope native response into OpenAI-compatible format
            image_urls = []
            try:
                choices = result.get("output", {}).get("choices", [])
                for choice in choices:
                    contents = choice.get("message", {}).get("content", [])
                    for c in contents:
                        if "image" in c and c["image"]:
                            image_urls.append({"url": c["image"]})
            except Exception as err:
                LOGGER.error("Failed to parse DashScope image response: %s - %s", err, result)
                raise HomeAssistantError("Failed to parse image generation response")

            if not image_urls:
                LOGGER.error("No images found in DashScope response: %s", result)
                raise HomeAssistantError("No images generated")

            return {"data": image_urls}

        except aiohttp.ClientError as err:
            LOGGER.error("Network error calling DashScope Image API: %s", err)
            raise HomeAssistantError(ERROR_GETTING_RESPONSE) from err
        except json.JSONDecodeError as err:
            LOGGER.error("Failed to decode DashScope image response: %s", err)
            raise HomeAssistantError(ERROR_INVALID_RESPONSE) from err

    async def evaluate_decision(
        self,
        *,
        workspace_id: str,
        region: str,
        model: str,
        state: Any,
        questions: dict[str, Any],
        images: list[str] | None = None,
    ) -> dict[str, Any]:
        """Evaluate typed questions with the Bailian decision model."""
        workspace_id = (workspace_id or "").strip()
        if not workspace_id or not re.fullmatch(r"[A-Za-z0-9-]+", workspace_id):
            raise HomeAssistantError("Invalid Bailian workspace ID")
        if region not in DECISION_REGIONS:
            raise HomeAssistantError(f"Unsupported Bailian decision region: {region}")

        if state is None:
            payload_state: Any = ""
        elif isinstance(state, (str, dict, list)):
            payload_state = state
        else:
            payload_state = json.dumps(state)

        payload: dict[str, Any] = {
            "model": model,
            "state": payload_state,
            "questions": questions,
        }
        if images:
            payload["images"] = [{"url": image} for image in images]

        url = DECISION_ENDPOINT_TEMPLATE.format(
            workspace_id=workspace_id, region=region
        )
        try:
            async with self.session.post(
                url, headers={**self.headers}, json=payload
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    LOGGER.error(
                        "DashScope decision API error: %s - %s",
                        response.status,
                        error_text,
                    )
                    detail: str | None = None
                    try:
                        error_json = json.loads(error_text)
                        if isinstance(error_json, dict):
                            detail = (
                                error_json.get("message")
                                or error_json.get("error_code")
                            )
                    except (TypeError, ValueError):
                        pass
                    if not isinstance(detail, str) or not detail:
                        detail = "unexpected response"
                    detail = detail[:200]
                    raise HomeAssistantError(
                        f"DashScope decision API error: {response.status} - {detail}"
                    )

                result = await response.json()

            if not isinstance(result, dict) or "answers" not in result:
                LOGGER.error("Invalid DashScope decision response: %s", result)
                raise HomeAssistantError(ERROR_INVALID_RESPONSE)
            return result

        except aiohttp.ClientError as err:
            LOGGER.error("Network error calling DashScope decision API: %s", err)
            raise HomeAssistantError(ERROR_GETTING_RESPONSE) from err
        except json.JSONDecodeError as err:
            LOGGER.error("Failed to decode DashScope decision response: %s", err)
            raise HomeAssistantError(ERROR_INVALID_RESPONSE) from err

    async def transcribe_audio(
        self,
        *,
        model: str,
        audio_data: bytes,
        content_type: str = "audio/wav",
        language: str | None = None,
    ) -> str:
        """Transcribe audio through compatible chat/completions input_audio."""
        data_uri = (
            f"data:{content_type};base64,"
            f"{base64.b64encode(audio_data).decode('utf-8')}"
        )
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": data_uri},
                        }
                    ],
                }
            ],
            "stream": False,
        }
        if language:
            payload["asr_options"] = {"language": language.split("-", 1)[0]}

        url = f"{self.compat_base}v1/chat/completions"
        try:
            async with self.session.post(
                url, headers=self.headers, json=payload
            ) as response:
                if response.status != 200:
                    error_text = (await response.text())[:300]
                    LOGGER.error(
                        "DashScope ASR API error: %s - %s",
                        response.status,
                        error_text,
                    )
                    raise HomeAssistantError(
                        f"DashScope ASR API error: {response.status}"
                    )
                result = await response.json()
        except aiohttp.ContentTypeError as err:
            LOGGER.error("DashScope ASR response is not JSON: %s", err)
            raise HomeAssistantError(ERROR_INVALID_RESPONSE) from err
        except aiohttp.ClientError as err:
            LOGGER.error("Network error calling DashScope ASR API: %s", err)
            raise HomeAssistantError(ERROR_GETTING_RESPONSE) from err
        except json.JSONDecodeError as err:
            LOGGER.error("Failed to decode DashScope ASR response: %s", err)
            raise HomeAssistantError(ERROR_INVALID_RESPONSE) from err

        choices = result.get("choices") if isinstance(result, dict) else None
        if not isinstance(choices, list) or not choices:
            LOGGER.error("Invalid DashScope ASR response: %s", result)
            raise HomeAssistantError(ERROR_INVALID_RESPONSE)
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise HomeAssistantError(ERROR_INVALID_RESPONSE)
        message = first_choice.get("message")
        if not isinstance(message, dict):
            message = {}
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict)
            )
        text = str(content or "").strip()
        if not text:
            raise HomeAssistantError("Empty transcription response")
        return text

    async def synthesize_speech(
        self,
        *,
        model: str,
        text: str,
        voice: str | None = None,
        language: str | None = None,
    ) -> tuple[str, bytes]:
        """Synthesize speech through Bailian's native TTS endpoints."""
        lowered = model.casefold()
        if "cosyvoice" in lowered:
            if "v3.5" in lowered and not (voice or "").strip():
                raise HomeAssistantError(
                    "cosyvoice-v3.5 系列不支持系统音色，"
                    "请在 tts_voice 中填写自定义音色 ID"
                )
            resolved_voice = (voice or "").strip() or DEFAULT_TTS_VOICE
            url = f"{self.native_base}services/audio/tts/SpeechSynthesizer"
            input_payload = {
                "text": text,
                "voice": resolved_voice,
                "format": "mp3",
                "sample_rate": 24000,
            }
            language_code = _language_code(language)
            if language_code:
                input_payload["language_hints"] = [language_code]
            payload = {
                "model": model,
                "input": input_payload,
            }
        else:
            resolved_voice = (voice or "").strip() or "Cherry"
            url = (
                f"{self.native_base}services/aigc/"
                "multimodal-generation/generation"
            )
            payload = {
                "model": model,
                "input": {
                    "text": text,
                    "voice": resolved_voice,
                    "language_type": _qwen_tts_language(language),
                },
            }

        try:
            async with self.session.post(
                url, headers=self.headers, json=payload
            ) as response:
                if response.status != 200:
                    error_text = (await response.text())[:300]
                    LOGGER.error(
                        "DashScope TTS API error: %s - %s",
                        response.status,
                        error_text,
                    )
                    raise HomeAssistantError(
                        f"DashScope TTS API error: {response.status}"
                    )
                result = await response.json()
        except aiohttp.ContentTypeError as err:
            LOGGER.error("DashScope TTS response is not JSON: %s", err)
            raise HomeAssistantError(ERROR_INVALID_RESPONSE) from err
        except aiohttp.ClientError as err:
            LOGGER.error("Network error calling DashScope TTS API: %s", err)
            raise HomeAssistantError(ERROR_GETTING_RESPONSE) from err
        except json.JSONDecodeError as err:
            LOGGER.error("Failed to decode DashScope TTS response: %s", err)
            raise HomeAssistantError(ERROR_INVALID_RESPONSE) from err

        if not isinstance(result, dict):
            LOGGER.error("Invalid DashScope TTS response: %s", result)
            raise HomeAssistantError(ERROR_INVALID_RESPONSE)
        output = result.get("output")
        if not isinstance(output, dict):
            output = {}
        audio_info = output.get("audio")
        if not isinstance(audio_info, dict):
            raise HomeAssistantError(ERROR_INVALID_RESPONSE)

        encoded = audio_info.get("data")
        if isinstance(encoded, str) and encoded:
            try:
                return (
                    "mp3" if "cosyvoice" in lowered else "wav",
                    base64.b64decode(encoded),
                )
            except (ValueError, TypeError) as err:
                raise HomeAssistantError(ERROR_INVALID_RESPONSE) from err

        audio_url = audio_info.get("url")
        if not isinstance(audio_url, str) or not audio_url:
            LOGGER.error("DashScope TTS response has no audio URL: %s", result)
            raise HomeAssistantError(ERROR_INVALID_RESPONSE)

        try:
            async with self.session.get(audio_url) as response:
                if response.status != 200:
                    raise HomeAssistantError(
                        f"Failed to download synthesized audio: HTTP {response.status}"
                    )
                audio = await response.read()
                content_type = response.headers.get("content-type", "")
        except aiohttp.ClientError as err:
            LOGGER.error("Network error downloading synthesized audio: %s", err)
            raise HomeAssistantError(ERROR_GETTING_RESPONSE) from err
        if not audio:
            raise HomeAssistantError("Empty speech response")
        return _audio_extension(audio_url, content_type), audio


def _qwen_tts_language(language: str | None) -> str:
    """Map a Home Assistant language code to Qwen-TTS language_type."""
    return {
        "zh-CN": "Chinese",
        "en-US": "English",
        "ja-JP": "Japanese",
        "ko-KR": "Korean",
    }.get((language or "").strip(), "Auto")


def _language_code(language: str | None) -> str | None:
    """Return a two-letter language hint for CosyVoice."""
    code = (language or "").strip().lower().split("-", 1)[0]
    return code if code in ("zh", "en", "ja", "ko") else None


def _audio_extension(url: str, content_type: str) -> str:
    """Pick the audio extension from the result URL or response MIME type."""
    suffix = urlparse(url).path.rsplit(".", 1)[-1].lower()
    if suffix in ("mp3", "wav", "pcm", "opus", "ogg"):
        return suffix
    mime = (content_type or "").split(";", 1)[0].strip().lower()
    return {
        "audio/mpeg": "mp3",
        "audio/mp3": "mp3",
        "audio/wav": "wav",
        "audio/x-wav": "wav",
        "audio/ogg": "ogg",
        "audio/opus": "opus",
    }.get(mime, "mp3")


async def file_to_data_uri(file_path: str, mime_type: str | None = None) -> str:
    """Read a local file and convert to a base64 data URI.

    Used for passing local images directly to DashScope's native API
    without needing to upload to a public URL.
    """
    import aiofiles

    if mime_type is None:
        import mimetypes
        mime_type = mimetypes.guess_type(file_path)[0] or "application/octet-stream"

    try:
        async with aiofiles.open(file_path, 'rb') as f:
            data = await f.read()
        b64 = base64.b64encode(data).decode("utf-8")
        return f"data:{mime_type};base64,{b64}"
    except Exception as err:
        LOGGER.error("Failed to read file %s: %s", file_path, err)
        raise HomeAssistantError(f"Failed to read image file: {err}")
