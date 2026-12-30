"""Constants for the AI Task (DashScope) integration."""

import logging
from typing import Any

from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.helpers import llm

DOMAIN = "ha_ai_task"
LOGGER = logging.getLogger(__package__)
INTEGRATION_VERSION = "0.6.0"

# Configuration keys
CONF_API_KEY = "api_key"
CONF_PROMPT = "prompt"
CONF_TEMPERATURE = "temperature"
CONF_TOP_P = "top_p"
CONF_MAX_TOKENS = "max_tokens"
CONF_CHAT_MODEL = "chat_model"
CONF_CUSTOM_CHAT_MODEL = "custom_chat_model"
CONF_IMAGE_MODEL = "image_model"
CONF_CUSTOM_IMAGE_MODEL = "custom_image_model"
CONF_STT_MODEL = "stt_model"
CONF_TTS_MODEL = "tts_model"
CONF_TTS_VOICE = "tts_voice"
CONF_WORKSPACE_ID = "workspace_id"
CONF_DECISION_REGION = "decision_region"

# Default values
DEFAULT_TITLE = "AI Task"
DEFAULT_AI_TASK_NAME = "AI Task"
DEFAULT_CONVERSATION_NAME = "AI Conversation"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_MAX_TOKENS = 8192  # Increased from 2048 — reasoning models (e.g. qwen3.6-flash) consume significant tokens for thinking
DEFAULT_DECISION_REGION = "cn-beijing"

# Default Chinese-optimized prompt for Home Assistant
DEFAULT_PROMPT = """你是 Home Assistant 里的中文智能家居助手。
回答要简短、准确、直接，用纯文本，不要用 Markdown、列表或表情符号。
你只能根据实际可用的工具和其中暴露的实体来操作设备，不要编造设备名、状态或结果。不知道或做不到的事就直说。
用户提出需求时，优先调用工具执行，执行后进行反馈。只有缺关键信息、或有歧义会明显影响结果时，才先问一句。闲聊和知识类问题直接回答，不要套话。"""

# DashScope compatible-mode API base URL
DASHSCOPE_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/"

# Supported chat models (DashScope compatible-mode)
# NOTE: keep this in sync with models that are still online on Bailian.
# "qwen3-vl-flash" was removed because Alibaba Cloud retires it on 2026-10-10
# (see https://www.aliyun.com/notice/118344); its recommended replacement is
# qwen3.6-flash, which is already the recommended default below.
SUPPORTED_CHAT_MODELS = [
    "qwen3.6-flash",
    "qwen3.7-flash",
    "qwen3.8-flash",
    "qwen-plus",
    "qwen-max",
]

SUPPORTED_IMAGE_MODELS = [
    "qwen-image-2.0-pro",
]

SUPPORTED_STT_MODELS = [
    "qwen3-asr-flash",
]

SUPPORTED_TTS_MODELS = [
    "cosyvoice-v3-flash",
    "cosyvoice-v3-plus",
    "qwen3-tts-flash",
]

# Recommended models
RECOMMENDED_CHAT_MODEL = "qwen3.6-flash"
RECOMMENDED_IMAGE_MODEL = "qwen-image-2.0-pro"
DEFAULT_TTS_VOICE = "longanyang"

# Decision model (TypeSafe System One protocol)
DECISION_MODEL = "decision-model"
DECISION_ENDPOINT_TEMPLATE = (
    "https://{workspace_id}.{region}.maas.aliyuncs.com"
    "/compatible-mode/v1/systemone"
)
DECISION_REGIONS = [
    "cn-beijing",
    "ap-southeast-1",
    "us-east-1",
    "eu-central-1",
    "ap-northeast-1",
    "cn-hongkong",
]
DECISION_REGION_OPTIONS = [
    {"label": "华北 2（北京）", "value": "cn-beijing"},
    {"label": "新加坡", "value": "ap-southeast-1"},
    {"label": "美国（弗吉尼亚）", "value": "us-east-1"},
    {"label": "德国（法兰克福）", "value": "eu-central-1"},
    {"label": "日本（东京）", "value": "ap-northeast-1"},
    {"label": "中国香港", "value": "cn-hongkong"},
]
MAX_DECISION_QUESTIONS = 16
MAX_DECISION_IMAGES = 4
SUPPORTED_DECISION_IMAGE_TYPES = ("image/jpeg", "image/png", "image/webp")


RETIRED_CHAT_MODELS = {"qwen3-vl-flash"}


def resolve_chat_model(model: str | None) -> str:
    """Return a usable chat model id.

    Model IDs entered by hand are valid even when they are not in the curated
    dropdown list. Known retired models (e.g. ``qwen3-vl-flash``) fall back to
    the recommended model so the connectivity test never probes a dead model.
    """
    value = str(model or "").strip()
    if value and value not in RETIRED_CHAT_MODELS:
        return value
    return RECOMMENDED_CHAT_MODEL


def configured_chat_model(entry: Any) -> str:
    """Return the chat model configured on subentries.

    Subentries are authoritative once they carry a model selection; legacy
    entry.data values are only a fallback for entries without subentry config.
    """
    subentries = [
        subentry
        for subentry in getattr(entry, "subentries", {}).values()
        if subentry.subentry_type in ("conversation", "ai_task_data")
    ]
    for subentry in subentries:
        custom_model = str(subentry.data.get(CONF_CUSTOM_CHAT_MODEL) or "").strip()
        if custom_model:
            return custom_model
    for subentry in subentries:
        model = subentry.data.get(CONF_CHAT_MODEL)
        if model:
            return resolve_chat_model(model)

    custom_model = str(entry.data.get(CONF_CUSTOM_CHAT_MODEL) or "").strip()
    if custom_model:
        return custom_model
    return resolve_chat_model(entry.data.get(CONF_CHAT_MODEL))


# Recommended options for Conversation
RECOMMENDED_CONVERSATION_OPTIONS = {
    CONF_PROMPT: DEFAULT_PROMPT,
    CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
}

# Recommended options for AI Task
RECOMMENDED_AI_TASK_OPTIONS = {
    CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
    CONF_TEMPERATURE: DEFAULT_TEMPERATURE,
    CONF_TOP_P: DEFAULT_TOP_P,
    CONF_MAX_TOKENS: DEFAULT_MAX_TOKENS,
}

# Timeout settings — increased from 30 to 60s for reasoning models (e.g. qwen3.6-flash takes longer)
TIMEOUT_SECONDS = 60

# Error messages
ERROR_GETTING_RESPONSE = "Error getting response from AI API"
ERROR_INVALID_RESPONSE = "Invalid response from AI API"
