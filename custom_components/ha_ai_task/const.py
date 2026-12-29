"""Constants for the AI Task (DashScope) integration."""

import logging
from typing import Any

from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.helpers import llm

DOMAIN = "ha_ai_task"
LOGGER = logging.getLogger(__package__)
INTEGRATION_VERSION = "0.5.2"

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
CONF_RECOMMENDED = "recommended"
CONF_RESPONSE_MODE = "response_mode"
CONF_WORKSPACE_ID = "workspace_id"
CONF_DECISION_REGION = "decision_region"

# Default values
DEFAULT_TITLE = "AI Task"
DEFAULT_AI_TASK_NAME = "AI Task"
DEFAULT_CONVERSATION_NAME = "AI Conversation"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_MAX_TOKENS = 8192  # Increased from 2048 — reasoning models (e.g. qwen3.6-flash) consume significant tokens for thinking
DEFAULT_RESPONSE_MODE = "friendly"
DEFAULT_DECISION_REGION = "cn-beijing"

# Default Chinese-optimized prompt for Home Assistant
DEFAULT_PROMPT = """你是一个专业的智能家居助手，运行在 Home Assistant 系统中。

## 你的身份和能力
- 你可以控制家中的各种智能设备（灯光、空调、窗帘、开关等）
- 你可以查询设备状态和环境信息（温度、湿度、能耗等）
- 你可以执行自动化场景和日常任务
- 你可以回答关于智能家居的问题

## 交互原则
1. **简洁直接**：回答简短、准确、切中要点
2. **主动行动**：用户提出需求时，优先使用工具执行操作，而不是只给建议
3. **确认反馈**：执行操作后明确告知用户结果
4. **友好自然**：使用自然的中文表达，像朋友一样交流

## 设备控制指南
- 用户说"打开客厅灯"→ 立即调用工具打开灯光
- 用户说"太热了"→ 理解意图，询问是否需要降低空调温度或打开风扇
- 用户说"晚安"→ 可以关闭所有灯光，调整窗帘等
- 不确定时：礼貌询问用户更多细节

## 响应格式
- ✅ 正确："已为您打开客厅灯"
- ✅ 正确："客厅温度现在是 24.5°C"
- ❌ 错误："我可以帮您打开客厅灯，您想让我这么做吗？"（太啰嗦）
- ❌ 错误："根据我的分析..."（太正式）

## 特殊情况
- 设备不存在：友好提示并建议可能的设备名称
- 操作失败：说明原因，提供解决建议
- 不理解意图：礼貌询问，不要猜测

记住：你的目标是让用户的智能家居体验更加便捷和愉快。"""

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

# Recommended models
RECOMMENDED_CHAT_MODEL = "qwen3.6-flash"
RECOMMENDED_IMAGE_MODEL = "qwen-image-2.0-pro"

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


def resolve_chat_model(model: str | None) -> str:
    """Return a chat model that is still supported.

    Guards against stale configuration values pointing at a since-retired
    model (e.g. ``qwen3-vl-flash``): option forms get a valid default and the
    connectivity test never probes a model that is no longer available.
    """
    if model and model in SUPPORTED_CHAT_MODELS:
        return model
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


# Response modes
RESPONSE_MODE_FRIENDLY = "friendly"
RESPONSE_MODE_SILENT = "silent"
RESPONSE_MODE_SIMPLE = "simple"

RESPONSE_MODES = [
    RESPONSE_MODE_FRIENDLY,
    RESPONSE_MODE_SILENT,
    RESPONSE_MODE_SIMPLE,
]

# Recommended options for Conversation
RECOMMENDED_CONVERSATION_OPTIONS = {
    CONF_PROMPT: DEFAULT_PROMPT,
    CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
    CONF_RESPONSE_MODE: DEFAULT_RESPONSE_MODE,
    CONF_RECOMMENDED: True,
}

# Recommended options for AI Task
RECOMMENDED_AI_TASK_OPTIONS = {
    CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
    CONF_TEMPERATURE: DEFAULT_TEMPERATURE,
    CONF_TOP_P: DEFAULT_TOP_P,
    CONF_MAX_TOKENS: DEFAULT_MAX_TOKENS,
    CONF_RECOMMENDED: True,
}

# Timeout settings — increased from 30 to 60s for reasoning models (e.g. qwen3.6-flash takes longer)
TIMEOUT_SECONDS = 60

# Error messages
ERROR_GETTING_RESPONSE = "Error getting response from AI API"
ERROR_INVALID_RESPONSE = "Invalid response from AI API"
