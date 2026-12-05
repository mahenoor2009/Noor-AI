import logging
from typing import List, Optional, Tuple
from google import genai
from google.genai import types
from google.genai.errors import APIError

from app.config import settings
from app.models import ChatMessage

logger = logging.getLogger("noor_ai.service")


class AIServiceError(Exception):
    def __init__(self, message: str, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


class GeminiService:
    def __init__(self) -> None:
        self._client: Optional[genai.Client] = None
        if settings.GEMINI_API_KEY:
            self._client = genai.Client(api_key=settings.GEMINI_API_KEY)

    @property
    def is_configured(self) -> bool:
        return self._client is not None

    def _build_contents(
        self, history: List[ChatMessage], current_message: str
    ) -> List[types.Content]:
        trimmed = history[-settings.MAX_HISTORY_MESSAGES :]
        contents: List[types.Content] = [
            types.Content(
                role=item.role,
                parts=[types.Part.from_text(text=item.content)],
            )
            for item in trimmed
        ]
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=current_message)],
            )
        )
        return contents

    async def generate_reply(
        self,
        message: str,
        history: List[ChatMessage],
        custom_system_prompt: Optional[str] = None,
        temperature: float = 0.7,
    ) -> Tuple[str, str]:
        if not self._client:
            raise AIServiceError(
                "সার্ভারে GEMINI_API_KEY সেট করা নেই। Render Environment Variables-এ Key যোগ করুন।",
                status_code=503,
            )

        instruction = settings.SYSTEM_INSTRUCTION
        if custom_system_prompt and custom_system_prompt.strip():
            instruction = f"{instruction}\n\nUser Instruction:\n{custom_system_prompt.strip()}"

        contents = self._build_contents(history, message)
        config = types.GenerateContentConfig(
            system_instruction=instruction,
            temperature=temperature,
            max_output_tokens=2048,
        )

        models_to_try: List[str] = [settings.GEMINI_MODEL]
        if settings.FALLBACK_MODEL and settings.FALLBACK_MODEL not in models_to_try:
            models_to_try.append(settings.FALLBACK_MODEL)

        last_error: Optional[Exception] = None

        for model_name in models_to_try:
            try:
                response = await self._client.aio.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                if response and response.text and response.text.strip():
                    return response.text.strip(), model_name
                raise AIServiceError("AI মডেল থেকে কোনো উত্তর পাওয়া যায়নি।", status_code=502)

            except APIError as exc:
                last_error = exc
                logger.warning("Gemini APIError on %s (%s): %s", model_name, exc.code, exc.message)
                if exc.code == 429:
                    raise AIServiceError(
                        "ফ্রি-টিয়ার রিকোয়েস্ট সীমা সাময়িকভাবে পূর্ণ হয়েছে। কয়েক সেকেন্ড অপেক্ষা করে আবার চেষ্টা করুন।",
                        status_code=429,
                    ) from exc
                if exc.code in (401, 403):
                    raise AIServiceError(
                        "GEMINI_API_KEY সঠিক নয় বা সক্রিয় নয়। অনুগ্রহ করে API Key যাচাই করুন।",
                        status_code=502,
                    ) from exc
                continue

            except AIServiceError:
                raise
            except Exception as exc:
                last_error = exc
                logger.exception("Unexpected error on model %s", model_name)
                continue

        raise AIServiceError(
            f"AI সার্ভিসে সাময়িক সমস্যা হয়েছে ({type(last_error).__name__})। একটু পর আবার চেষ্টা করুন।",
            status_code=502,
        )


gemini_service = GeminiService()
          
