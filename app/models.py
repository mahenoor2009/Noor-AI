from typing import List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class ChatMessage(BaseModel):
    role: Literal["user", "model"]
    content: str = Field(..., min_length=1, max_length=12000)

    @field_validator("content")
    @classmethod
    def content_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Message content cannot be empty.")
        return v


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    history: List[ChatMessage] = Field(default_factory=list)
    system_prompt: Optional[str] = Field(default=None, max_length=1500)
    temperature: float = Field(default=0.7, ge=0.0, le=1.4)

    @field_validator("message")
    @classmethod
    def message_not_blank(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Message cannot be blank.")
        return cleaned


class ChatResponse(BaseModel):
    reply: str
    model_used: str


class PublicConfigResponse(BaseModel):
    app_name: str
    short_name: str
    model: str
    google_client_id: str
    api_configured: bool
      
