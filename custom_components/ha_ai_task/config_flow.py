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
    OptionsFlow,
    SubentryFlowResult,
)
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.selector import (
    SelectSelector,
    SelectSelectorConfig,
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
    CONF_RESPONSE_MODE,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    CONF_WORKSPACE_ID,
    DECISION_MODEL,
    DECISION_REGION_OPTIONS,
    DECISION_REGIONS,
    DEFAULT_AI_TASK_NAME,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_DECISION_REGION,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PROMPT,
    DEFAULT_RESPONSE_MODE,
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
    TIMEOUT_SECONDS,
    resolve_chat_model,
)
from .helpers import DashScopeAPIClient


async def validate_input(hass: HomeAssistant, data: dict[str, Any]) -> dict[str, Any]:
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
            test_model = resolve_chat_model(data.get(CONF_CHAT_MODEL))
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
            try:
                info = await validate_input(self.hass, user_input)
            except InvalidAuth:
                errors["base"] = "invalid_auth"
            except InvalidWorkspace:
                errors["base"] = "invalid_workspace"
            except Exception:
                LOGGER.exception("Unexpected exception")
                errors["base"] = "unknown"
            else:
                # Create entry with subentries for both conversation and ai_task
                return self.async_create_entry(
                    title=info["title"],
                    data=user_input,
                    subentries=[
                        {
                            "subentry_type": "conversation",
                            "data": RECOMMENDED_CONVERSATION_OPTIONS,
                            "title": DEFAULT_CONVERSATION_NAME,
                            "unique_id": None,
                        },
                        {
                            "subentry_type": "ai_task_data",
                            "data": RECOMMENDED_AI_TASK_OPTIONS,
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
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=SUPPORTED_CHAT_MODELS,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional(
                        CONF_CUSTOM_CHAT_MODEL,
                        description={"suggested_value": ""},
                    ): TextSelector(
                        TextSelectorConfig(type=TextSelectorType.TEXT)
                    ),
                    vol.Optional(
                        CONF_IMAGE_MODEL,
                        default=RECOMMENDED_IMAGE_MODEL,
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=SUPPORTED_IMAGE_MODELS,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional(
                        CONF_CUSTOM_IMAGE_MODEL,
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
            workspace_id = str(user_input.get(CONF_WORKSPACE_ID) or "").strip()
            if workspace_id:
                new_data[CONF_WORKSPACE_ID] = workspace_id
            else:
                new_data.pop(CONF_WORKSPACE_ID, None)
            new_data[CONF_DECISION_REGION] = str(
                user_input.get(CONF_DECISION_REGION) or DEFAULT_DECISION_REGION
            )

            try:
                await validate_decision_input(self.hass, new_data)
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
            # Handle LLM_HASS_API - remove if empty
            if not user_input.get(CONF_LLM_HASS_API):
                user_input.pop(CONF_LLM_HASS_API, None)

            try:
                # Check if this is a new subentry or reconfiguration
                if self.source == "user":
                    # Creating new subentry
                    LOGGER.debug("Creating new subentry with data: %s", user_input)
                    return self.async_create_entry(
                        title=f"{DEFAULT_AI_TASK_NAME}",
                        data=user_input,
                    )
                else:
                    # Reconfiguring existing subentry
                    LOGGER.debug("Updating subentry with data: %s", user_input)
                    return self.async_update_and_abort(
                        self._get_entry(),
                        self._get_reconfigure_subentry(),
                        data=user_input,
                    )
            except Exception as err:
                LOGGER.error("Error in async_step_set_options: %s", err, exc_info=True)
                raise

        # Get current subentry data
        if self.source == "user":
            # New subentry
            if self._subentry_type == "ai_task_data":
                options = RECOMMENDED_AI_TASK_OPTIONS.copy()
            elif self._subentry_type == "conversation":
                options = RECOMMENDED_CONVERSATION_OPTIONS.copy()
            else:
                options = {}
        else:
            # Reconfiguring existing subentry
            options = self._get_reconfigure_subentry().data.copy()

        # Get available LLM APIs
        hass_apis = [
            {"label": api.name, "value": api.id}
            for api in llm.async_get_apis(self.hass)
        ]

        # Get suggested values for LLM_HASS_API
        suggested_llm_apis = options.get(CONF_LLM_HASS_API)
        if isinstance(suggested_llm_apis, str):
            suggested_llm_apis = [suggested_llm_apis]

        return self.async_show_form(
            step_id="set_options",
            data_schema=vol.Schema(
                {
                    vol.Optional(
                        CONF_PROMPT,
                        description={
                            "suggested_value": options.get(CONF_PROMPT, DEFAULT_PROMPT)
                        },
                    ): TemplateSelector(),
                    vol.Optional(
                        CONF_LLM_HASS_API,
                        description={"suggested_value": suggested_llm_apis},
                    ): SelectSelector(
                        SelectSelectorConfig(options=hass_apis, multiple=True)
                    ),
                    vol.Optional(
                        CONF_RESPONSE_MODE,
                        default=options.get(CONF_RESPONSE_MODE, DEFAULT_RESPONSE_MODE),
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=[
                                {"label": "友好模式（推荐）", "value": "friendly"},
                                {"label": "静音模式", "value": "silent"},
                                {"label": "简单确认", "value": "simple"},
                            ],
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional(
                        CONF_CHAT_MODEL,
                        default=resolve_chat_model(options.get(CONF_CHAT_MODEL)),
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=SUPPORTED_CHAT_MODELS,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional(
                        CONF_CUSTOM_CHAT_MODEL,
                        description={"suggested_value": options.get(CONF_CUSTOM_CHAT_MODEL, "")},
                    ): TextSelector(
                        TextSelectorConfig(type=TextSelectorType.TEXT)
                    ),
                    vol.Optional(
                        CONF_IMAGE_MODEL,
                        default=options.get(CONF_IMAGE_MODEL, RECOMMENDED_IMAGE_MODEL),
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=SUPPORTED_IMAGE_MODELS,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional(
                        CONF_CUSTOM_IMAGE_MODEL,
                        description={"suggested_value": options.get(CONF_CUSTOM_IMAGE_MODEL, "")},
                    ): TextSelector(
                        TextSelectorConfig(type=TextSelectorType.TEXT)
                    ),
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
            ),
        )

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

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: ConfigEntry,
    ) -> AITaskOptionsFlow:
        """Create the options flow."""
        return AITaskOptionsFlow(config_entry)


class AITaskOptionsFlow(OptionsFlow):
    """AI Task config flow options handler."""

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage the options."""
        if user_input is not None:
            # Handle LLM_HASS_API - remove if empty
            if not user_input.get(CONF_LLM_HASS_API):
                user_input.pop(CONF_LLM_HASS_API, None)
            return self.async_create_entry(title="", data=user_input)

        # Use self._get_entry() to access config_entry (new method)
        options = self._get_entry().options

        # Get available LLM APIs
        hass_apis = [
            {"label": api.name, "value": api.id}
            for api in llm.async_get_apis(self.hass)
        ]

        # Get suggested values for LLM_HASS_API
        suggested_llm_apis = options.get(CONF_LLM_HASS_API)
        if isinstance(suggested_llm_apis, str):
            suggested_llm_apis = [suggested_llm_apis]

        return self.async_show_form(
            step_id="init",
            data_schema=vol.Schema(
                {
                    vol.Optional(
                        CONF_PROMPT,
                        description={
                            "suggested_value": options.get(CONF_PROMPT, DEFAULT_PROMPT)
                        },
                    ): TemplateSelector(),
                    vol.Optional(
                        CONF_LLM_HASS_API,
                        description={"suggested_value": suggested_llm_apis},
                    ): SelectSelector(
                        SelectSelectorConfig(options=hass_apis, multiple=True)
                    ),
                    vol.Optional(
                        CONF_RESPONSE_MODE,
                        default=options.get(CONF_RESPONSE_MODE, DEFAULT_RESPONSE_MODE),
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=[
                                {"label": "友好模式（推荐）", "value": "friendly"},
                                {"label": "静音模式", "value": "silent"},
                                {"label": "简单确认", "value": "simple"},
                            ],
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional(
                        CONF_CHAT_MODEL,
                        default=resolve_chat_model(options.get(CONF_CHAT_MODEL)),
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=SUPPORTED_CHAT_MODELS,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional(
                        CONF_CUSTOM_CHAT_MODEL,
                        description={"suggested_value": options.get(CONF_CUSTOM_CHAT_MODEL, "")},
                    ): TextSelector(
                        TextSelectorConfig(type=TextSelectorType.TEXT)
                    ),
                    vol.Optional(
                        CONF_IMAGE_MODEL,
                        default=options.get(CONF_IMAGE_MODEL, RECOMMENDED_IMAGE_MODEL),
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=SUPPORTED_IMAGE_MODELS,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional(
                        CONF_CUSTOM_IMAGE_MODEL,
                        description={"suggested_value": options.get(CONF_CUSTOM_IMAGE_MODEL, "")},
                    ): TextSelector(
                        TextSelectorConfig(type=TextSelectorType.TEXT)
                    ),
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
            ),
        )
