"""Config flow for AI Task integration."""

from __future__ import annotations

from typing import Any

import aiohttp
import voluptuous as vol

from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.selector import (
    SelectSelector,
    SelectSelectorConfig,
    SelectOptionDict,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)

from .const import (
    CONF_CHAT_MODEL,
    CONF_CUSTOM_CHAT_MODEL,
    CONF_CUSTOM_IMAGE_MODEL,
    CONF_DECISION_REGION,
    CONF_IMAGE_MODEL,
    CONF_MAX_TOKENS,
    CONF_PROMPT,
    CONF_STT_MODEL,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    CONF_TTS_MODEL,
    CONF_TTS_VOICE,
    CONF_WORKSPACE_ID,
    DECISION_MODEL,
    DECISION_REGION_OPTIONS,
    DECISION_REGIONS,
    DEFAULT_AI_TASK_NAME,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_DECISION_REGION,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PROMPT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TITLE,
    DEFAULT_TOP_P,
    DOMAIN,
    LOGGER,
    RECOMMENDED_AI_TASK_OPTIONS,
    RECOMMENDED_CHAT_MODEL,
    RECOMMENDED_CONVERSATION_OPTIONS,
    RECOMMENDED_IMAGE_MODEL,
    SUPPORTED_CHAT_MODELS,
    SUPPORTED_IMAGE_MODELS,
    SUPPORTED_STT_MODELS,
    SUPPORTED_TTS_MODELS,
    TIMEOUT_SECONDS,
    configured_chat_model,
    resolve_chat_model,
)
from .helpers import DashScopeAPIClient

NO_MODEL_SENTINEL = "__none__"


async def validate_input(
    hass: HomeAssistant,
    data: dict[str, Any],
    test_model: str | None = None,
) -> dict[str, Any]:
    """Validate the user input allows us to connect."""
    workspace_id = str(data.get(CONF_WORKSPACE_ID) or "").strip()
    if workspace_id:
        data[CONF_WORKSPACE_ID] = workspace_id
    else:
        data.pop(CONF_WORKSPACE_ID, None)
    data[CONF_DECISION_REGION] = str(
        data.get(CONF_DECISION_REGION) or DEFAULT_DECISION_REGION
    )

    session = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=TIMEOUT_SECONDS)
    )

    try:
        try:
            # Test API connection with the selected model. resolve_chat_model()
            # falls back to the recommended model when a stale/retired model was
            # stored, so the connectivity test can never probe a dead model.
            if not test_model:
                custom_chat_model = str(
                    data.get(CONF_CUSTOM_CHAT_MODEL) or ""
                ).strip()
                test_model = custom_chat_model or resolve_chat_model(
                    data.get(CONF_CHAT_MODEL)
                )
            client = DashScopeAPIClient(session, data[CONF_API_KEY])

            await client.generate_text(
                model=test_model,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=10
            )

        except Exception as err:
            LOGGER.error(
                "Failed to validate API key with model %s: %s", test_model, err
            )
            raise InvalidAuth from err

        await validate_decision_input(hass, data, session=session)
    finally:
        await session.close()

    return {"title": DEFAULT_TITLE}


class InvalidAuth(HomeAssistantError):
    """Error to indicate there is invalid auth."""


class InvalidWorkspace(HomeAssistantError):
    """Error to indicate the decision workspace is invalid."""


async def validate_decision_input(
    hass: HomeAssistant,
    data: dict[str, Any],
    session: aiohttp.ClientSession | None = None,
) -> None:
    """Validate the optional Bailian decision endpoint configuration."""
    workspace_id = str(data.get(CONF_WORKSPACE_ID) or "").strip()
    if not workspace_id:
        return

    region = str(data.get(CONF_DECISION_REGION) or DEFAULT_DECISION_REGION)
    owns_session = session is None
    if session is None:
        session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=TIMEOUT_SECONDS)
        )
    try:
        client = DashScopeAPIClient(session, data[CONF_API_KEY])
        await client.evaluate_decision(
            workspace_id=workspace_id,
            region=region,
            model=DECISION_MODEL,
            state="connectivity test",
            questions={
                "ok": {
                    "type": "noul",
                    "instructions": "Is this a connectivity test?",
                }
            },
        )
    except Exception as err:
        LOGGER.error(
            "Failed to validate Bailian decision endpoint (workspace=%s, region=%s): %s",
            workspace_id,
            region,
            err,
        )
        raise InvalidWorkspace from err
    finally:
        if owns_session:
            await session.close()


def _none_model_label(hass: HomeAssistant) -> str:
    if str(hass.config.language or "").lower().startswith("zh"):
        return "不使用（不创建实体）"
    return "None (no entity)"


def _model_selector(
    options: list[str],
    current: str | None = None,
    *,
    include_none: bool = False,
    none_label: str = "None",
) -> SelectSelector:
    """Build an editable dropdown so long model lists stay manageable."""
    entries: list[SelectOptionDict] = []
    if include_none:
        entries.append(SelectOptionDict(value=NO_MODEL_SENTINEL, label=none_label))

    values = list(dict.fromkeys(str(option) for option in options if option))
    current_value = str(current or "").strip()
    if (
        current_value
        and current_value != NO_MODEL_SENTINEL
        and current_value not in values
    ):
        values.insert(0, current_value)
    entries.extend(SelectOptionDict(value=value, label=value) for value in values)

    return SelectSelector(
        SelectSelectorConfig(
            options=entries,
            mode=SelectSelectorMode.DROPDOWN,
            custom_value=True,
            sort=False,
        )
    )


def _clean_model_values(data: dict[str, Any]) -> dict[str, Any]:
    """Strip whitespace and turn the optional-model sentinel into an empty string."""
    cleaned = dict(data)
    for key in (
        CONF_CHAT_MODEL,
        CONF_CUSTOM_CHAT_MODEL,
        CONF_IMAGE_MODEL,
        CONF_CUSTOM_IMAGE_MODEL,
        CONF_STT_MODEL,
        CONF_TTS_MODEL,
        CONF_TTS_VOICE,
    ):
        if key not in cleaned:
            continue
        value = str(cleaned.get(key) or "").strip()
        cleaned[key] = "" if value == NO_MODEL_SENTINEL else value
    if CONF_CHAT_MODEL in cleaned and not cleaned[CONF_CHAT_MODEL]:
        cleaned[CONF_CHAT_MODEL] = RECOMMENDED_CHAT_MODEL
    if CONF_IMAGE_MODEL in cleaned and not cleaned[CONF_IMAGE_MODEL]:
        cleaned[CONF_IMAGE_MODEL] = RECOMMENDED_IMAGE_MODEL
    return cleaned


def _current_model(
    options: dict[str, Any],
    custom_key: str,
    model_key: str,
    default: str,
) -> str:
    """Return the effective model, honoring legacy custom_* overrides."""
    custom = str(options.get(custom_key) or "").strip()
    if custom:
        return custom
    return str(options.get(model_key) or "").strip() or default


def _subentry_schema(
    hass: HomeAssistant,
    subentry_type: str,
    options: dict[str, Any],
) -> dict[Any, Any]:
    """Build the model/settings form for a subentry."""
    schema: dict[Any, Any] = {}

    if subentry_type == "conversation":
        suggested_llm_apis = options.get(CONF_LLM_HASS_API)
        if isinstance(suggested_llm_apis, str):
            suggested_llm_apis = [suggested_llm_apis]
        hass_apis = [
            {"label": api.name, "value": api.id}
            for api in llm.async_get_apis(hass)
        ]
        schema.update(
            {
                vol.Optional(
                    CONF_PROMPT,
                    description={
                        "suggested_value": options.get(
                            CONF_PROMPT, DEFAULT_PROMPT
                        )
                    },
                ): TemplateSelector(),
                vol.Optional(
                    CONF_LLM_HASS_API,
                    description={"suggested_value": suggested_llm_apis},
                ): SelectSelector(
                    SelectSelectorConfig(options=hass_apis, multiple=True)
                ),
            }
        )

    chat_current = _current_model(
        options,
        CONF_CUSTOM_CHAT_MODEL,
        CONF_CHAT_MODEL,
        RECOMMENDED_CHAT_MODEL,
    )
    schema[
        vol.Optional(CONF_CHAT_MODEL, default=chat_current)
    ] = _model_selector(
        SUPPORTED_CHAT_MODELS,
        chat_current,
    )

    if subentry_type == "ai_task_data":
        image_current = _current_model(
            options,
            CONF_CUSTOM_IMAGE_MODEL,
            CONF_IMAGE_MODEL,
            RECOMMENDED_IMAGE_MODEL,
        )
        schema[
            vol.Optional(CONF_IMAGE_MODEL, default=image_current)
        ] = _model_selector(
            SUPPORTED_IMAGE_MODELS,
            image_current,
        )

        stt_current = str(options.get(CONF_STT_MODEL) or "").strip()
        schema[
            vol.Optional(
                CONF_STT_MODEL, default=stt_current or NO_MODEL_SENTINEL
            )
        ] = _model_selector(
            SUPPORTED_STT_MODELS,
            stt_current,
            include_none=True,
            none_label=_none_model_label(hass),
        )

        tts_current = str(options.get(CONF_TTS_MODEL) or "").strip()
        schema[
            vol.Optional(
                CONF_TTS_MODEL, default=tts_current or NO_MODEL_SENTINEL
            )
        ] = _model_selector(
            SUPPORTED_TTS_MODELS,
            tts_current,
            include_none=True,
            none_label=_none_model_label(hass),
        )
        schema[
            vol.Optional(
                CONF_TTS_VOICE,
                description={
                    "suggested_value": str(
                        options.get(CONF_TTS_VOICE) or ""
                    )
                },
            )
        ] = TextSelector(TextSelectorConfig(type=TextSelectorType.TEXT))

    schema.update(
        {
            vol.Optional(
                CONF_TEMPERATURE,
                default=options.get(CONF_TEMPERATURE, DEFAULT_TEMPERATURE),
            ): vol.All(vol.Coerce(float), vol.Range(min=0, max=2)),
            vol.Optional(
                CONF_TOP_P,
                default=options.get(CONF_TOP_P, DEFAULT_TOP_P),
            ): vol.All(vol.Coerce(float), vol.Range(min=0, max=1)),
            vol.Optional(
                CONF_MAX_TOKENS,
                default=options.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS),
            ): vol.All(vol.Coerce(int), vol.Range(min=1, max=8192)),
        }
    )
    return schema


class AITaskConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for AI Task."""

    VERSION = 2
    MINOR_VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step."""
        errors: dict[str, str] = {}
        
        if user_input is not None:
            cleaned = _clean_model_values(user_input)
            try:
                info = await validate_input(self.hass, cleaned)
            except InvalidAuth:
                errors["base"] = "invalid_auth"
            except InvalidWorkspace:
                errors["base"] = "invalid_workspace"
            except Exception:
                LOGGER.exception("Unexpected exception")
                errors["base"] = "unknown"
            else:
                conversation_data = dict(RECOMMENDED_CONVERSATION_OPTIONS)
                ai_task_data = dict(RECOMMENDED_AI_TASK_OPTIONS)

                # Carry the model/parameter choices from the initial form into
                # the subentries; entities read their options only from there.
                for key in (
                    CONF_CHAT_MODEL,
                    CONF_CUSTOM_CHAT_MODEL,
                    CONF_TEMPERATURE,
                    CONF_MAX_TOKENS,
                ):
                    value = cleaned.get(key)
                    if value not in (None, ""):
                        conversation_data[key] = value
                        ai_task_data[key] = value
                for key in (
                    CONF_IMAGE_MODEL,
                    CONF_CUSTOM_IMAGE_MODEL,
                    CONF_STT_MODEL,
                    CONF_TTS_MODEL,
                    CONF_TTS_VOICE,
                ):
                    value = cleaned.get(key)
                    if value not in (None, ""):
                        ai_task_data[key] = value

                # Create entry with subentries for both conversation and ai_task
                entry_data = {
                    key: value
                    for key, value in cleaned.items()
                    if key
                    not in (
                        CONF_STT_MODEL,
                        CONF_TTS_MODEL,
                        CONF_TTS_VOICE,
                    )
                }
                return self.async_create_entry(
                    title=info["title"],
                    data=entry_data,
                    subentries=[
                        {
                            "subentry_type": "conversation",
                            "data": conversation_data,
                            "title": DEFAULT_CONVERSATION_NAME,
                            "unique_id": None,
                        },
                        {
                            "subentry_type": "ai_task_data",
                            "data": ai_task_data,
                            "title": DEFAULT_AI_TASK_NAME,
                            "unique_id": None,
                        },
                    ],
                )

        return self.async_show_form(
            step_id="user",
            data_schema=vol.Schema(
                {
                    vol.Required(CONF_API_KEY): TextSelector(
                        TextSelectorConfig(type=TextSelectorType.PASSWORD)
                    ),
                    vol.Optional(
                        CONF_CHAT_MODEL,
                        default=RECOMMENDED_CHAT_MODEL,
                    ): _model_selector(
                        SUPPORTED_CHAT_MODELS,
                        RECOMMENDED_CHAT_MODEL,
                    ),
                    vol.Optional(
                        CONF_IMAGE_MODEL,
                        default=RECOMMENDED_IMAGE_MODEL,
                    ): _model_selector(
                        SUPPORTED_IMAGE_MODELS,
                        RECOMMENDED_IMAGE_MODEL,
                    ),
                    vol.Optional(
                        CONF_STT_MODEL,
                        default=NO_MODEL_SENTINEL,
                    ): _model_selector(
                        SUPPORTED_STT_MODELS,
                        include_none=True,
                        none_label=_none_model_label(self.hass),
                    ),
                    vol.Optional(
                        CONF_TTS_MODEL,
                        default=NO_MODEL_SENTINEL,
                    ): _model_selector(
                        SUPPORTED_TTS_MODELS,
                        include_none=True,
                        none_label=_none_model_label(self.hass),
                    ),
                    vol.Optional(
                        CONF_TTS_VOICE,
                        description={"suggested_value": ""},
                    ): TextSelector(
                        TextSelectorConfig(type=TextSelectorType.TEXT)
                    ),
                    vol.Optional(
                        CONF_TEMPERATURE,
                        default=DEFAULT_TEMPERATURE,
                    ): vol.All(vol.Coerce(float), vol.Range(min=0, max=2)),
                    vol.Optional(
                        CONF_MAX_TOKENS,
                        default=DEFAULT_MAX_TOKENS,
                    ): vol.All(vol.Coerce(int), vol.Range(min=1, max=8192)),
                    vol.Optional(
                        CONF_WORKSPACE_ID,
                        description={"suggested_value": ""},
                    ): TextSelector(
                        TextSelectorConfig(type=TextSelectorType.TEXT)
                    ),
                    vol.Optional(
                        CONF_DECISION_REGION,
                        default=DEFAULT_DECISION_REGION,
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=DECISION_REGION_OPTIONS,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                }
            ),
            errors=errors,
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle reconfiguration of the integration entry."""
        entry = self._get_reconfigure_entry()
        errors: dict[str, str] = {}

        if user_input is not None:
            new_data = dict(entry.data)
            new_api_key = str(user_input.get(CONF_API_KEY) or "").strip()
            if new_api_key:
                new_data[CONF_API_KEY] = new_api_key
            workspace_id = str(user_input.get(CONF_WORKSPACE_ID) or "").strip()
            if workspace_id:
                new_data[CONF_WORKSPACE_ID] = workspace_id
            else:
                new_data.pop(CONF_WORKSPACE_ID, None)
            new_data[CONF_DECISION_REGION] = str(
                user_input.get(CONF_DECISION_REGION) or DEFAULT_DECISION_REGION
            )

            try:
                await validate_input(
                    self.hass,
                    new_data,
                    test_model=configured_chat_model(entry),
                )
            except InvalidAuth:
                errors["base"] = "invalid_auth"
            except InvalidWorkspace:
                errors["base"] = "invalid_workspace"
            except Exception:
                LOGGER.exception("Unexpected exception")
                errors["base"] = "unknown"
            else:
                if entry.update_listeners:
                    return self.async_update_and_abort(entry, data=new_data)
                return self.async_update_reload_and_abort(entry, data=new_data)

        workspace_default = (
            user_input.get(CONF_WORKSPACE_ID)
            if user_input is not None
            else entry.data.get(CONF_WORKSPACE_ID)
        ) or ""
        region_default = (
            user_input.get(CONF_DECISION_REGION)
            if user_input is not None
            else entry.data.get(CONF_DECISION_REGION)
        ) or DEFAULT_DECISION_REGION
        if region_default not in DECISION_REGIONS:
            region_default = DEFAULT_DECISION_REGION

        return self.async_show_form(
            step_id="reconfigure",
            data_schema=vol.Schema(
                {
                    vol.Optional(
                        CONF_API_KEY,
                        description={"suggested_value": ""},
                    ): TextSelector(
                        TextSelectorConfig(type=TextSelectorType.PASSWORD)
                    ),
                    vol.Optional(
                        CONF_WORKSPACE_ID,
                        description={"suggested_value": str(workspace_default)},
                    ): TextSelector(
                        TextSelectorConfig(type=TextSelectorType.TEXT)
                    ),
                    vol.Optional(
                        CONF_DECISION_REGION,
                        default=str(region_default),
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=DECISION_REGION_OPTIONS,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                }
            ),
            errors=errors,
        )

    async def async_step_reauth(
        self, entry_data: dict[str, Any]
    ) -> ConfigFlowResult:
        """Handle re-authentication when the API key is rejected."""
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Ask for a new API key and validate it."""
        entry = self._get_reauth_entry()
        errors: dict[str, str] = {}

        if user_input is not None:
            new_api_key = str(user_input.get(CONF_API_KEY) or "").strip()
            if not new_api_key:
                errors["base"] = "invalid_auth"
            else:
                new_data = {**entry.data, CONF_API_KEY: new_api_key}
                try:
                    await validate_input(
                        self.hass,
                        new_data,
                        test_model=configured_chat_model(entry),
                    )
                except InvalidAuth:
                    errors["base"] = "invalid_auth"
                except InvalidWorkspace:
                    errors["base"] = "invalid_workspace"
                except Exception:
                    LOGGER.exception("Unexpected exception")
                    errors["base"] = "unknown"
                else:
                    return self.async_update_reload_and_abort(
                        entry,
                        data=new_data,
                    )

        return self.async_show_form(
            step_id="reauth_confirm",
            data_schema=vol.Schema(
                {
                    vol.Required(CONF_API_KEY): TextSelector(
                        TextSelectorConfig(type=TextSelectorType.PASSWORD)
                    ),
                }
            ),
            errors=errors,
            description_placeholders={"title": entry.title},
        )

    @classmethod
    @callback
    def async_get_supported_subentry_types(
        cls, config_entry: ConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Return subentries supported by this integration."""
        return {
            "conversation": AITaskSubentryFlowHandler,
            "ai_task_data": AITaskSubentryFlowHandler,
        }


class AITaskSubentryFlowHandler(ConfigSubentryFlow):
    """Flow for managing subentries."""

    async def async_step_set_options(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Set options."""
        if user_input is not None:
            cleaned = _clean_model_values(user_input)
            if not cleaned.get(CONF_LLM_HASS_API):
                cleaned.pop(CONF_LLM_HASS_API, None)

            return self._async_save_subentry(cleaned)

        if self.source == "user":
            if self._subentry_type == "ai_task_data":
                options = RECOMMENDED_AI_TASK_OPTIONS.copy()
            elif self._subentry_type == "conversation":
                options = RECOMMENDED_CONVERSATION_OPTIONS.copy()
            else:
                options = {}
        else:
            options = dict(self._get_reconfigure_subentry().data)

        return self.async_show_form(
            step_id="set_options",
            data_schema=vol.Schema(
                _subentry_schema(self.hass, self._subentry_type, options)
            ),
        )

    def _async_save_subentry(self, data: dict[str, Any]) -> SubentryFlowResult:
        """Create or update the subentry with cleaned model values."""
        try:
            if self.source == "user":
                title = (
                    DEFAULT_CONVERSATION_NAME
                    if self._subentry_type == "conversation"
                    else DEFAULT_AI_TASK_NAME
                )
                return self.async_create_entry(title=title, data=data)

            return self.async_update_and_abort(
                self._get_entry(),
                self._get_reconfigure_subentry(),
                data=data,
            )
        except Exception as err:
            LOGGER.error(
                "Error saving subentry options: %s", err, exc_info=True
            )
            raise

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Handle user step."""
        return await self.async_step_set_options(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Handle reconfigure step."""
        return await self.async_step_set_options(user_input)
