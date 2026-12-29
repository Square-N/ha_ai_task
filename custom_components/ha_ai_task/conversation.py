"""Conversation support for the AI Task integration."""

from __future__ import annotations

import re
from typing import Any, Literal, Optional

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntry, ConfigSubentry
from homeassistant.const import CONF_LLM_HASS_API, MATCH_ALL
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry, intent
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import (
    CONF_PROMPT,
    CONF_RESPONSE_MODE,
    DEFAULT_RESPONSE_MODE,
    DOMAIN,
    LOGGER,
    RESPONSE_MODE_FRIENDLY,
    RESPONSE_MODE_SILENT,
    RESPONSE_MODE_SIMPLE,
)
from .entity import AITaskLLMBaseEntity


def is_service_call(user_input: str) -> bool:
    """Check if user input is a simple service call (Layer 1 detection).

    Layer 1 is deliberately conservative: it only accepts a small set of
    unambiguous imperative device commands. Anything complex, negated or
    interrogative is left to the LLM / HA native intents.
    """
    return _detect_action(user_input) is not None


# Full action words only. Never include single-character "开"/"关": they occur
# inside ordinary words such as "开关"/"开心" and caused false device control.
_ACTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("turn_off", ("关闭", "关掉", "停止")),
    ("turn_on", ("打开", "开启", "启动", "激活", "运行", "执行")),
    ("toggle", ("切换",)),
    ("press", ("按下", "点击")),
    (
        "media",
        (
            "暂停",
            "继续播放",
            "下一首",
            "下一曲",
            "切歌",
            "换歌",
            "上一首",
            "上一曲",
            "音量",
        ),
    ),
)

_NEGATION_RE = re.compile(r"不要|不用|不|别|勿|没|未|谁让")
_QUESTION_RE = re.compile(
    r"吗|呢|[？?]|是不是|是否|有没有|能不能|可不可以|怎么|为什么|什么|哪"
)
_MULTI_ENTITY_RE = re.compile(r"所有|全部|每个|各个")
_POLITE_WORDS = ("请", "麻烦", "帮我", "帮忙", "替我", "给我", "把", "将", "一下")


def _detect_action(user_input: str) -> Optional[tuple[str, str]]:
    """Return (service, matched_action_word) for a simple command."""
    text = (user_input or "").strip()
    if not text:
        return None
    if _NEGATION_RE.search(text) or _QUESTION_RE.search(text):
        return None
    if _MULTI_ENTITY_RE.search(text):
        return None

    for service, keywords in _ACTIONS:
        for keyword in keywords:
            if keyword in text:
                return service, keyword
    return None


def _normalize_name(value: object) -> str:
    """Normalize an entity name for exact, punctuation-insensitive matching."""
    if not value:
        return ""
    text = str(value).lower()
    text = re.sub(r"[\s_\-·.,，。！？!?、:：]+", "", text)
    return text.replace("的", "")


def _clean_entity_text(user_input: str, action_word: str) -> str:
    """Remove the action and polite filler, leaving the entity phrase."""
    text = user_input.replace(action_word, " ", 1)
    for word in _POLITE_WORDS:
        text = text.replace(word, " ")
    return text.strip()


def extract_service_info(user_input: str, hass: HomeAssistant) -> Optional[dict[str, Any]]:
    """Extract service call information from user input (Layer 1 extraction).

    Analyzes the user input to determine:
    - Which entity to control (by name matching)
    - What service to call (turn_on, turn_off, etc.)
    - What parameters to pass

    Returns a dict with 'domain', 'service', 'data' keys, or None if extraction fails.
    """

    def find_entity(domain: str, text: str) -> Optional[str]:
        """Find a single entity whose name/alias exactly matches text."""
        target = _normalize_name(text)
        if not target:
            return None

        matches: set[str] = set()
        ent_reg = entity_registry.async_get(hass)
        for entity_id in hass.states.async_entity_ids(domain):
            state = hass.states.get(entity_id)
            if not state:
                continue

            names = {
                _normalize_name(state.attributes.get("friendly_name", "")),
                _normalize_name(entity_id.split(".", 1)[1]),
            }
            reg_entity = ent_reg.async_get(entity_id)
            if reg_entity and hasattr(reg_entity, "aliases") and reg_entity.aliases:
                names.update(_normalize_name(alias) for alias in reg_entity.aliases)
            if target in names:
                matches.add(entity_id)

        # Ambiguous names must fall back to the LLM instead of guessing.
        if len(matches) == 1:
            return next(iter(matches))
        return None

    action = _detect_action(user_input)
    if action is None:
        return None
    service, action_word = action
    if service not in {"turn_on", "turn_off", "toggle"}:
        return None

    # Try domain hints before the common domains.
    domains_to_try: list[str] = []

    if any(k in user_input for k in ["灯", "light"]):
        domains_to_try.append("light")
    if any(k in user_input for k in ["空调", "climate", "ac"]):
        domains_to_try.append("climate")
    if any(k in user_input for k in ["开关", "switch"]):
        domains_to_try.append("switch")
    if any(k in user_input for k in ["风扇", "fan"]):
        domains_to_try.append("fan")

    for domain in ("light", "switch", "climate", "fan", "cover"):
        if domain not in domains_to_try:
            domains_to_try.append(domain)

    cleaned_input = _clean_entity_text(user_input, action_word)

    for domain in domains_to_try:
        entity_id = find_entity(domain, cleaned_input)
        if entity_id:
            return {
                "domain": domain,
                "service": service,
                "data": {"entity_id": entity_id},
            }

    # No exact unambiguous match: fall back to the LLM / native intents.
    return None


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up conversation entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != "conversation":
            continue

        async_add_entities(
            [AITaskConversationEntity(config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class AITaskConversationEntity(
    conversation.ConversationEntity,
    AITaskLLMBaseEntity,
):
    """AI Task conversation agent."""

    _attr_supports_streaming = False  # ModelScope doesn't support streaming yet

    def __init__(self, entry: ConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the agent."""
        super().__init__(entry, subentry)
        if self.subentry.data.get(CONF_LLM_HASS_API):
            self._attr_supported_features = (
                conversation.ConversationEntityFeature.CONTROL
            )

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return a list of supported languages."""
        return MATCH_ALL

    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Handle user message with three-layer processing.

        Layer 1: Quick service call detection (50-200ms)
        Layer 2/3: AI processing with LLM
        """
        options = self.subentry.data
        user_text = user_input.text

        # Layer 1: Fast service call detection
        if is_service_call(user_text):
            LOGGER.debug("🔍 Layer 1: Detected potential service call: %s", user_text)
            service_info = extract_service_info(user_text, self.hass)

            if service_info:
                LOGGER.info("✅ Layer 1: Service call matched - executing %s.%s",
                           service_info["domain"], service_info["service"])

                try:
                    # Execute the service directly
                    await self.hass.services.async_call(
                        service_info["domain"],
                        service_info["service"],
                        service_info["data"],
                        blocking=True,
                    )

                    # Create success response (like HAOS built-in intents)
                    intent_response = intent.IntentResponse(language=user_input.language or "zh")
                    intent_response.response_type = intent.IntentResponseType.ACTION_DONE

                    # Get response mode configuration
                    response_mode = options.get(CONF_RESPONSE_MODE, DEFAULT_RESPONSE_MODE)

                    # Generate response based on configured mode
                    response_text = ""

                    if response_mode == RESPONSE_MODE_SILENT:
                        # Silent mode: no speech, just audio cue
                        response_text = ""
                        LOGGER.debug("Layer 1: Using silent mode - no speech")

                    elif response_mode == RESPONSE_MODE_SIMPLE:
                        # Simple mode: always return simple confirmation
                        response_text = "完成"
                        LOGGER.debug("Layer 1: Using simple mode - '完成'")

                    elif response_mode == RESPONSE_MODE_FRIENDLY:
                        # Friendly mode: use friendly_name if available, otherwise silent
                        entity_id = service_info["data"].get("entity_id", "")
                        entity_state = self.hass.states.get(entity_id)

                        if entity_state:
                            friendly_name = entity_state.attributes.get("friendly_name")
                            if friendly_name:
                                action_text = "已打开" if service_info["service"] == "turn_on" else "已关闭"
                                response_text = f"{action_text}{friendly_name}"
                                LOGGER.debug("Layer 1: Using friendly mode with name - '%s'", response_text)
                            else:
                                response_text = ""
                                LOGGER.debug("Layer 1: Using friendly mode - no friendly_name, silent")
                        else:
                            response_text = ""
                            LOGGER.debug("Layer 1: Using friendly mode - entity not found, silent")

                    # Set speech only if we have response text
                    if response_text:
                        intent_response.async_set_speech(response_text)

                    LOGGER.debug("Layer 1: Executed successfully in <200ms")
                    return conversation.ConversationResult(
                        response=intent_response,
                        conversation_id=user_input.conversation_id,
                    )

                except Exception as err:
                    LOGGER.warning("Layer 1: Service call failed: %s, falling back to LLM", err)
                    # Fall through to LLM processing
            else:
                LOGGER.debug("⚠️ Layer 1: Could not extract service info, falling back to Layer 2/3")
        else:
            LOGGER.debug("⚠️ Layer 1: Not a service call, proceeding to Layer 2/3 (AI processing)")

        # Layer 2/3: AI processing with LLM
        try:
            await chat_log.async_provide_llm_data(
                user_input.as_llm_context(DOMAIN),
                options.get(CONF_LLM_HASS_API),
                options.get(CONF_PROMPT),
                user_input.extra_system_prompt,
            )
        except conversation.ConverseError as err:
            return err.as_conversation_result()

        await self._async_handle_chat_log(chat_log)

        return conversation.async_get_result_from_chat_log(user_input, chat_log)
