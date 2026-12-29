"""The AI Task integration."""

from __future__ import annotations

from types import MappingProxyType

import aiohttp

from homeassistant.config_entries import ConfigEntry, ConfigSubentry
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API, Platform
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import (
    ConfigEntryAuthFailed,
    ConfigEntryNotReady,
)
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers.typing import ConfigType

from .const import (
    CONF_CHAT_MODEL,
    CONF_CUSTOM_CHAT_MODEL,
    CONF_CUSTOM_IMAGE_MODEL,
    CONF_IMAGE_MODEL,
    CONF_MAX_TOKENS,
    CONF_PROMPT,
    CONF_RESPONSE_MODE,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    DEFAULT_AI_TASK_NAME,
    DEFAULT_CONVERSATION_NAME,
    DOMAIN,
    LOGGER,
    RECOMMENDED_AI_TASK_OPTIONS,
    RECOMMENDED_CONVERSATION_OPTIONS,
    TIMEOUT_SECONDS,
    resolve_chat_model,
)

CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)
PLATFORMS = (
    Platform.AI_TASK,
    Platform.CONVERSATION,
)

# Type alias for config entry with runtime data
AITaskConfigEntry = ConfigEntry[aiohttp.ClientSession]


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Set up AI Task."""
    return True


async def async_setup_entry(hass: HomeAssistant, entry: AITaskConfigEntry) -> bool:
    """Set up AI Task from a config entry."""

    # Create HTTP session
    session = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=TIMEOUT_SECONDS)
    )

    # Test API connection. Auth failures must not be retried forever.
    try:
        await _test_api_connection(
            session,
            entry.data[CONF_API_KEY],
            _configured_chat_model(entry),
        )
    except Exception:
        await session.close()
        raise

    LOGGER.info("API connection test successful")

    entry.runtime_data = session

    # Set up platforms
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

    # Add update listener to reload when config changes
    entry.async_on_unload(entry.add_update_listener(async_update_options))

    return True


async def async_migrate_entry(hass: HomeAssistant, entry: AITaskConfigEntry) -> bool:
    """Migrate old config entries to the subentry-based schema."""
    if entry.version > 2:
        LOGGER.error(
            "Cannot migrate config entry from future version %s", entry.version
        )
        return False

    if entry.version < 2:
        legacy = {**entry.data, **entry.options}
        subentries = dict(entry.subentries)

        if not any(
            subentry.subentry_type == "conversation"
            for subentry in subentries.values()
        ):
            conversation_data = dict(RECOMMENDED_CONVERSATION_OPTIONS)
            for key in (
                CONF_PROMPT,
                CONF_LLM_HASS_API,
                CONF_RESPONSE_MODE,
                CONF_CHAT_MODEL,
                CONF_CUSTOM_CHAT_MODEL,
                CONF_TEMPERATURE,
                CONF_TOP_P,
                CONF_MAX_TOKENS,
            ):
                if key in legacy:
                    conversation_data[key] = legacy[key]
            subentry = ConfigSubentry(
                data=MappingProxyType(conversation_data),
                subentry_type="conversation",
                title=DEFAULT_CONVERSATION_NAME,
                unique_id=None,
            )
            subentries[subentry.subentry_id] = subentry

        if not any(
            subentry.subentry_type == "ai_task_data"
            for subentry in subentries.values()
        ):
            ai_task_data = dict(RECOMMENDED_AI_TASK_OPTIONS)
            for key in (
                CONF_CHAT_MODEL,
                CONF_CUSTOM_CHAT_MODEL,
                CONF_IMAGE_MODEL,
                CONF_CUSTOM_IMAGE_MODEL,
                CONF_TEMPERATURE,
                CONF_TOP_P,
                CONF_MAX_TOKENS,
            ):
                if key in legacy:
                    ai_task_data[key] = legacy[key]
            subentry = ConfigSubentry(
                data=MappingProxyType(ai_task_data),
                subentry_type="ai_task_data",
                title=DEFAULT_AI_TASK_NAME,
                unique_id=None,
            )
            subentries[subentry.subentry_id] = subentry

        hass.config_entries.async_update_entry(
            entry,
            subentries=subentries,
            version=2,
            minor_version=1,
        )
        LOGGER.info("Migrated %s config entry to version 2.1", entry.entry_id)
    elif entry.minor_version < 1:
        hass.config_entries.async_update_entry(entry, minor_version=1)

    return True


async def async_update_options(
    hass: HomeAssistant, entry: AITaskConfigEntry
) -> None:
    """Update options."""
    await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(hass: HomeAssistant, entry: AITaskConfigEntry) -> bool:
    """Unload a config entry."""
    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)

    if unload_ok:
        session = entry.runtime_data
        await session.close()

    return unload_ok


def _configured_chat_model(entry: AITaskConfigEntry) -> str:
    """Return the configured chat model, preferring custom models."""
    for subentry in entry.subentries.values():
        if subentry.subentry_type not in ("conversation", "ai_task_data"):
            continue
        custom_model = str(subentry.data.get(CONF_CUSTOM_CHAT_MODEL) or "").strip()
        if custom_model:
            return custom_model

    custom_model = str(entry.data.get(CONF_CUSTOM_CHAT_MODEL) or "").strip()
    if custom_model:
        return custom_model

    for subentry in entry.subentries.values():
        if subentry.subentry_type not in ("conversation", "ai_task_data"):
            continue
        model = subentry.data.get(CONF_CHAT_MODEL)
        if model:
            return resolve_chat_model(model)

    return resolve_chat_model(entry.data.get(CONF_CHAT_MODEL))


async def _test_api_connection(
    session: aiohttp.ClientSession, api_key: str, model: str
) -> None:
    """Test the DashScope API connection, classifying auth failures."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 10,
        "enable_thinking": False,
    }

    try:
        async with session.post(
            "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            headers=headers,
            json=payload,
        ) as response:
            if response.status == 200:
                LOGGER.info("DashScope API connection successful")
                return

            detail = (await response.text())[:200]
            if response.status in (401, 403):
                LOGGER.error(
                    "DashScope authentication failed with status %s: %s",
                    response.status,
                    detail,
                )
                raise ConfigEntryAuthFailed(
                    f"DashScope authentication failed (HTTP {response.status})"
                )
            LOGGER.error(
                "DashScope API test failed with status %s: %s",
                response.status,
                detail,
            )
            raise ConfigEntryNotReady(
                f"DashScope API returned HTTP {response.status}"
            )
    except (ConfigEntryAuthFailed, ConfigEntryNotReady):
        raise
    except aiohttp.ClientError as err:
        LOGGER.error("Failed to connect to DashScope API: %s", err)
        raise ConfigEntryNotReady("Failed to connect to AI API") from err
    except Exception as err:
        LOGGER.error("Failed to test DashScope API connection: %s", err)
        raise ConfigEntryNotReady("Failed to connect to AI API") from err
