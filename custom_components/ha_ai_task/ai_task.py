"""AI Task integration."""

from __future__ import annotations

import math
import mimetypes
from json import JSONDecodeError
from typing import TYPE_CHECKING

from homeassistant.components import ai_task, conversation
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util.json import json_loads

from .const import (
    CONF_CUSTOM_IMAGE_MODEL,
    CONF_DECISION_REGION,
    CONF_IMAGE_MODEL,
    CONF_WORKSPACE_ID,
    DECISION_MODEL,
    DEFAULT_DECISION_REGION,
    LOGGER,
    MAX_DECISION_IMAGES,
    MAX_DECISION_QUESTIONS,
    RECOMMENDED_IMAGE_MODEL,
    SUPPORTED_DECISION_IMAGE_TYPES,
)
from .entity import (
    ERROR_GETTING_RESPONSE,
    AITaskLLMBaseEntity,
)
from .helpers import file_to_data_uri

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigSubentry
    from . import AITaskConfigEntry


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up AI Task entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != "ai_task_data":
            continue
        async_add_entities(
            [AITaskEntity(hass, config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class AITaskEntity(
    ai_task.AITaskEntity,
    AITaskLLMBaseEntity,
):
    """AI Task entity."""

    def __init__(
        self,
        hass: HomeAssistant,
        entry: AITaskConfigEntry,
        subentry: ConfigSubentry,
    ) -> None:
        """Initialize the entity."""
        super().__init__(entry, subentry)
        self.hass = hass
        features = (
            ai_task.AITaskEntityFeature.GENERATE_DATA
            | ai_task.AITaskEntityFeature.GENERATE_IMAGE
            | ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
        )
        if self.entry.data.get(CONF_WORKSPACE_ID):
            features |= ai_task.AITaskEntityFeature.EVALUATE
        self._attr_supported_features = features

    async def _async_evaluate(
        self, task: ai_task.EvaluationTask
    ) -> ai_task.EvaluationTaskResult:
        """Evaluate typed questions with the Bailian decision model."""
        workspace_id = str(self.entry.data.get(CONF_WORKSPACE_ID) or "").strip()
        if not workspace_id:
            raise HomeAssistantError(
                "Bailian workspace ID is not configured; add it in the integration configuration"
            )
        if not task.questions:
            raise HomeAssistantError("No questions provided for decision evaluation")
        if len(task.questions) > MAX_DECISION_QUESTIONS:
            raise HomeAssistantError(
                "Bailian decision model supports at most "
                f"{MAX_DECISION_QUESTIONS} questions per request"
            )

        images = await self._async_prepare_decision_images(task.attachments)
        region = str(
            self.entry.data.get(CONF_DECISION_REGION) or DEFAULT_DECISION_REGION
        )
        questions = {
            question_id: dict(question)
            for question_id, question in task.questions.items()
        }
        response = await self.client.evaluate_decision(
            workspace_id=workspace_id,
            region=region,
            model=DECISION_MODEL,
            state=task.state,
            questions=questions,
            images=images or None,
        )
        return ai_task.EvaluationTaskResult(
            answers=self._parse_decision_answers(
                task.questions, response.get("answers")
            )
        )

    async def _async_prepare_decision_images(
        self, attachments: list[conversation.Attachment] | None
    ) -> list[str]:
        """Convert image attachments to data URLs for the decision API."""
        if not attachments:
            return []
        if len(attachments) > MAX_DECISION_IMAGES:
            raise HomeAssistantError(
                "Bailian decision model supports at most "
                f"{MAX_DECISION_IMAGES} images per request"
            )

        images: list[str] = []
        for attachment in attachments:
            mime_type = (attachment.mime_type or "").strip().lower()
            if not mime_type:
                mime_type = (
                    mimetypes.guess_type(str(attachment.path))[0] or ""
                )
            mime_type = mime_type.split(";", 1)[0].strip().lower()
            if mime_type == "image/jpg":
                mime_type = "image/jpeg"
            if not mime_type.startswith("image/"):
                raise HomeAssistantError(
                    "Bailian decision model only supports image attachments"
                )
            if mime_type not in SUPPORTED_DECISION_IMAGE_TYPES:
                raise HomeAssistantError(
                    f"Bailian decision model does not support {mime_type}; "
                    "use JPEG, PNG or WebP"
                )
            images.append(
                await file_to_data_uri(str(attachment.path), mime_type)
            )
        return images

    @staticmethod
    def _as_probability(value: object, question_id: str, field: str) -> float:
        """Validate and convert a probability value."""
        if isinstance(value, bool):
            raise HomeAssistantError(
                f"Decision model returned an invalid {field} for question {question_id}"
            )
        try:
            probability = float(value)
        except (TypeError, ValueError) as err:
            raise HomeAssistantError(
                f"Decision model returned an invalid {field} for question {question_id}"
            ) from err
        if not math.isfinite(probability) or probability < 0 or probability > 1:
            raise HomeAssistantError(
                f"Decision model returned an invalid {field} for question {question_id}"
            )
        return probability

    def _parse_decision_answers(
        self,
        questions: dict[str, object],
        raw_answers: object,
    ) -> dict[str, ai_task.EvaluationAnswer]:
        """Validate and convert Bailian answers to HA AI Task answers."""
        if not isinstance(raw_answers, dict) or set(raw_answers) != set(questions):
            raise HomeAssistantError(
                "Decision model returned answers that do not match the questions"
            )

        answers: dict[str, ai_task.EvaluationAnswer] = {}
        for question_id, question in questions.items():
            answer = raw_answers[question_id]
            question_type = (
                question.get("type") if isinstance(question, dict) else None
            )
            if (
                not isinstance(answer, dict)
                or answer.get("type") != question_type
            ):
                raise HomeAssistantError(
                    f"Decision model returned an unexpected answer type for question {question_id}"
                )

            if question_type == "noul":
                answers[question_id] = ai_task.NoulAnswer(
                    noul=self._as_probability(
                        answer.get("noul"), question_id, "noul"
                    )
                )
            elif question_type == "choice":
                criteria = question.get("criteria") if isinstance(question, dict) else None
                raw_probabilities = answer.get("probabilities")
                if (
                    not isinstance(criteria, dict)
                    or not isinstance(raw_probabilities, dict)
                    or set(raw_probabilities) != set(criteria)
                ):
                    raise HomeAssistantError(
                        f"Decision model returned invalid choices for question {question_id}"
                    )
                choice = answer.get("choice")
                if choice not in criteria:
                    raise HomeAssistantError(
                        f"Decision model returned an invalid choice for question {question_id}"
                    )
                answers[question_id] = ai_task.ChoiceAnswer(
                    choice=choice,
                    probabilities={
                        str(key): self._as_probability(
                            value, question_id, "probability"
                        )
                        for key, value in raw_probabilities.items()
                    },
                )
            elif question_type == "score":
                criteria = question.get("criteria") if isinstance(question, dict) else None
                raw_probabilities = answer.get("probabilities")
                if (
                    not isinstance(criteria, list)
                    or len(criteria) < 2
                    or not isinstance(raw_probabilities, dict)
                ):
                    raise HomeAssistantError(
                        f"Decision model returned invalid score data for question {question_id}"
                    )
                levels = [str(index) for index in range(len(criteria))]
                if set(raw_probabilities) != set(levels):
                    raise HomeAssistantError(
                        f"Decision model returned invalid score levels for question {question_id}"
                    )
                raw_score = answer.get("score")
                if isinstance(raw_score, bool):
                    raise HomeAssistantError(
                        f"Decision model returned an invalid score for question {question_id}"
                    )
                try:
                    score = float(raw_score)
                except (TypeError, ValueError) as err:
                    raise HomeAssistantError(
                        f"Decision model returned an invalid score for question {question_id}"
                    ) from err
                if (
                    not math.isfinite(score)
                    or score < -1e-6
                    or score > len(criteria) - 1 + 1e-6
                ):
                    raise HomeAssistantError(
                        f"Decision model returned an out-of-range score for question {question_id}"
                    )
                score = min(max(score, 0.0), float(len(criteria) - 1))
                answers[question_id] = ai_task.ScoreAnswer(
                    score=score,
                    probabilities=[
                        self._as_probability(
                            raw_probabilities[level], question_id, "probability"
                        )
                        for level in levels
                    ],
                )
            else:
                raise HomeAssistantError(
                    f"Unsupported decision question type for question {question_id}"
                )

        return answers

    async def _async_generate_data(
        self,
        task: ai_task.GenDataTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenDataTaskResult:
        """Handle a generate data task."""
        LOGGER.debug("Starting generate_data task. Chat log has %d items before processing",
                     len(chat_log.content))

        try:
            await self._async_handle_chat_log(chat_log, task.structure)
        except Exception as err:
            LOGGER.error("Error in _async_handle_chat_log: %s", err, exc_info=True)
            raise HomeAssistantError(f"Error processing chat: {err}") from err

        if not chat_log.content:
            LOGGER.error("Chat log is empty after processing")
            raise HomeAssistantError("No response generated - empty chat log")

        if not isinstance(chat_log.content[-1], conversation.AssistantContent):
            LOGGER.error(
                "Last content in chat log is not an AssistantContent: %s. "
                "This could be due to the model not returning a valid response. "
                "Chat log contents: %s",
                chat_log.content[-1],
                [type(c).__name__ for c in chat_log.content],
            )
            raise HomeAssistantError(ERROR_GETTING_RESPONSE)

        text = chat_log.content[-1].content or ""
        LOGGER.debug("Extracted text from AssistantContent: %s", text[:100])

        if not task.structure:
            return ai_task.GenDataTaskResult(
                conversation_id=chat_log.conversation_id,
                data=text,
            )

        # Be tolerant of models that wrap JSON in a markdown code fence.
        text = text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()

        try:
            data = json_loads(text)
        except JSONDecodeError as err:
            LOGGER.error("Failed to parse JSON response: %s. Response: %s", err, text)
            raise HomeAssistantError(f"Failed to parse JSON response: {err}") from err

        return ai_task.GenDataTaskResult(
            conversation_id=chat_log.conversation_id,
            data=data,
        )

    async def _async_generate_image(
        self,
        task: ai_task.GenImageTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenImageTaskResult:
        """Handle a generate image task."""

        # Extract prompt from the last user message
        prompt = ""
        image_attachment_path = None
        image_attachment_mime_type = None

        for content in reversed(chat_log.content):
            if isinstance(content, conversation.UserContent):
                prompt = content.content

                # Check for image attachments (for image editing)
                if content.attachments:
                    for attachment in content.attachments:
                        if attachment.mime_type and attachment.mime_type.startswith("image/"):
                            image_attachment_path = attachment.path
                            image_attachment_mime_type = attachment.mime_type
                            LOGGER.debug("Found image attachment for editing: %s (mime_type: %s)",
                                         attachment.path, attachment.mime_type)
                            break
                break

        if not prompt:
            raise HomeAssistantError("No prompt found for image generation")

        # Get configured image model
        custom_image_model = self._get_option(CONF_CUSTOM_IMAGE_MODEL)
        if custom_image_model and custom_image_model.strip():
            image_model = custom_image_model.strip()
            LOGGER.debug("Using custom image model: %s", image_model)
        else:
            image_model = (
                str(self._get_option(CONF_IMAGE_MODEL) or "").strip()
                or RECOMMENDED_IMAGE_MODEL
            )
            LOGGER.debug("Using predefined image model: %s", image_model)

        # Handle image source for editing models
        # Priority: local attachment > public URL in prompt text
        import re
        image_url = None

        # 1. Local attachment takes priority (user explicitly attached it)
        if image_attachment_path:
            try:
                image_url = await file_to_data_uri(
                    image_attachment_path, image_attachment_mime_type
                )
                LOGGER.debug("Converted local image to data URI (%d chars)", len(image_url))
            except Exception as err:
                LOGGER.warning("Failed to convert local image: %s, will try without it", err)

        # 2. Fallback: extract URL from prompt text (for pasted public URLs)
        if image_url is None:
            url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+'
            url_matches = re.findall(url_pattern, prompt)
            if url_matches:
                image_url = url_matches[0]
                prompt = re.sub(url_pattern, '', prompt).strip()
                LOGGER.info("Extracted image URL from prompt: %s", image_url)

        LOGGER.debug("Using image model: %s for prompt: %s (image_url: %s)",
                     image_model, prompt[:100], "yes" if image_url else "none")

        try:
            # Don't force size when editing — let API auto-match input image aspect ratio
            kwargs = {
                "model": image_model,
                "prompt": prompt,
                "image_url": image_url,
                "n": 1,
            }

            # Only pass size for text-to-image (no reference image)
            if image_url is None:
                kwargs["size"] = "2048*2048"

            response = await self.client.generate_image(**kwargs)

            # Extract image URLs from response (OpenAI-compatible format)
            image_urls = []
            if "data" in response:
                for item in response["data"]:
                    if "url" in item:
                        image_urls.append(item["url"])

            if not image_urls:
                LOGGER.error("No image URLs found in response: %s", response)
                raise HomeAssistantError("Failed to generate image")

            # Download the first image
            image_url_result = image_urls[0]
            async with self.session.get(image_url_result) as img_response:
                if img_response.status != 200:
                    raise HomeAssistantError(
                        f"Failed to download image: HTTP {img_response.status}"
                    )

                image_data = await img_response.read()
                content_type = img_response.headers.get("content-type", "image/png")

            return ai_task.GenImageTaskResult(
                conversation_id=chat_log.conversation_id,
                image_data=image_data,
                mime_type=content_type,
                model=image_model,
                revised_prompt=prompt,
            )

        except HomeAssistantError:
            raise
        except Exception as err:
            LOGGER.error("Error generating image: %s", err)
            raise HomeAssistantError(f"Error generating image: {err}") from err
