"""Speech-to-text platform for AI Task (DashScope)."""

from __future__ import annotations

import io
import wave
from collections.abc import AsyncIterable

from homeassistant.components import stt
from homeassistant.config_entries import ConfigEntry, ConfigSubentry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import (
    CONF_STT_MODEL,
    LOGGER,
)
from .entity import AITaskBaseEntity

PARALLEL_UPDATES = 0

SUPPORTED_LANGUAGES = ["zh-CN", "en-US", "ja-JP", "ko-KR"]


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up speech-to-text entities for configured speech models."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != "ai_task_data":
            continue
        if not str(subentry.data.get(CONF_STT_MODEL) or "").strip():
            continue
        async_add_entities(
            [AITaskSpeechToTextEntity(config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class AITaskSpeechToTextEntity(stt.SpeechToTextEntity, AITaskBaseEntity):
    """Speech-to-text entity backed by Bailian's compatible endpoint."""

    _attr_has_entity_name = True

    def __init__(self, entry: ConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the entity."""
        AITaskBaseEntity.__init__(self, entry, subentry)
        self._attr_name = "Speech to Text"
        self._attr_unique_id = f"{subentry.subentry_id}_stt"
        self._model = str(subentry.data.get(CONF_STT_MODEL) or "").strip()

    @property
    def supported_languages(self) -> list[str]:
        """Return a list of supported languages."""
        return SUPPORTED_LANGUAGES

    @property
    def supported_formats(self) -> list[stt.AudioFormats]:
        """Return a list of supported formats."""
        return [stt.AudioFormats.WAV, stt.AudioFormats.OGG]

    @property
    def supported_codecs(self) -> list[stt.AudioCodecs]:
        """Return a list of supported codecs."""
        return [stt.AudioCodecs.PCM, stt.AudioCodecs.OPUS]

    @property
    def supported_bit_rates(self) -> list[stt.AudioBitRates]:
        """Return a list of supported bit rates."""
        return [
            stt.AudioBitRates.BITRATE_8,
            stt.AudioBitRates.BITRATE_16,
            stt.AudioBitRates.BITRATE_24,
            stt.AudioBitRates.BITRATE_32,
        ]

    @property
    def supported_sample_rates(self) -> list[stt.AudioSampleRates]:
        """Return a list of supported sample rates."""
        return [
            stt.AudioSampleRates.SAMPLERATE_8000,
            stt.AudioSampleRates.SAMPLERATE_11000,
            stt.AudioSampleRates.SAMPLERATE_16000,
            stt.AudioSampleRates.SAMPLERATE_18900,
            stt.AudioSampleRates.SAMPLERATE_22000,
            stt.AudioSampleRates.SAMPLERATE_32000,
            stt.AudioSampleRates.SAMPLERATE_37800,
            stt.AudioSampleRates.SAMPLERATE_44100,
            stt.AudioSampleRates.SAMPLERATE_48000,
        ]

    @property
    def supported_channels(self) -> list[stt.AudioChannels]:
        """Return a list of supported channels."""
        return [stt.AudioChannels.CHANNEL_MONO, stt.AudioChannels.CHANNEL_STEREO]

    async def async_process_audio_stream(
        self, metadata: stt.SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> stt.SpeechResult:
        """Send recorded audio to Bailian and return the transcript."""
        audio_bytes = bytearray()
        async for chunk in stream:
            audio_bytes.extend(chunk)
        audio_data = bytes(audio_bytes)
        if not audio_data:
            LOGGER.warning("Speech-to-text received an empty audio stream")
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)

        try:
            if metadata.format == stt.AudioFormats.WAV:
                has_wav_header = (
                    len(audio_data) >= 12
                    and audio_data[:4] == b"RIFF"
                    and audio_data[8:12] == b"WAVE"
                )
                if not has_wav_header:
                    # Voice satellites stream raw PCM frames without a header.
                    wav_buffer = io.BytesIO()
                    with wave.open(wav_buffer, "wb") as wav_file:
                        wav_file.setnchannels(metadata.channel.value)
                        wav_file.setsampwidth(metadata.bit_rate.value // 8)
                        wav_file.setframerate(metadata.sample_rate.value)
                        wav_file.writeframes(audio_data)
                    audio_data = wav_buffer.getvalue()

            text = await self.client.transcribe_audio(
                model=self._model,
                audio_data=audio_data,
                content_type=f"audio/{metadata.format.value}",
                language=getattr(metadata, "language", None),
            )
        except HomeAssistantError as err:
            LOGGER.error("Speech-to-text failed: %s", err)
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        except Exception as err:  # noqa: BLE001 - never break the voice pipeline
            LOGGER.exception("Unexpected speech-to-text error: %s", err)
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)

        return stt.SpeechResult(text, stt.SpeechResultState.SUCCESS)
