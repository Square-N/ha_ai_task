"""Text-to-speech platform for AI Task (DashScope)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from homeassistant.components import tts
from homeassistant.config_entries import ConfigEntry, ConfigSubentry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import (
    CONF_TTS_MODEL,
    CONF_TTS_VOICE,
)
from .entity import AITaskBaseEntity

PARALLEL_UPDATES = 0

SUPPORTED_LANGUAGES = ["zh-CN", "en-US", "ja-JP", "ko-KR"]


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up text-to-speech entities for configured speech models."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != "ai_task_data":
            continue
        if not str(subentry.data.get(CONF_TTS_MODEL) or "").strip():
            continue
        async_add_entities(
            [AITaskTextToSpeechEntity(config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class AITaskTextToSpeechEntity(tts.TextToSpeechEntity, AITaskBaseEntity):
    """Text-to-speech entity backed by Bailian."""

    _attr_has_entity_name = True
    _attr_supported_languages = SUPPORTED_LANGUAGES
    _attr_default_language = "zh-CN"
    _attr_supported_options = [tts.ATTR_VOICE]

    def __init__(self, entry: ConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the entity."""
        AITaskBaseEntity.__init__(self, entry, subentry)
        self._attr_name = "Text to Speech"
        self._attr_unique_id = f"{subentry.subentry_id}_tts"
        self._model = str(subentry.data.get(CONF_TTS_MODEL) or "").strip()
        self._voice = str(subentry.data.get(CONF_TTS_VOICE) or "").strip()

    @property
    def default_options(self) -> Mapping[str, Any]:
        """Return the default options."""
        if self._voice:
            return {tts.ATTR_VOICE: self._voice}
        return {}

    @callback
    def async_get_supported_voices(self, language: str) -> list[tts.Voice] | None:
        """Return the configured voice."""
        if not self._voice:
            return None
        return [tts.Voice(self._voice, self._voice)]

    async def async_get_tts_audio(
        self, message: str, language: str, options: dict[str, Any]
    ) -> tts.TtsAudioType:
        """Generate speech with Bailian."""
        voice = options.get(tts.ATTR_VOICE) or self._voice or None
        return await self.client.synthesize_speech(
            model=self._model,
            text=message,
            voice=voice,
            language=language,
        )
