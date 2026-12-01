"""Hybrid AI package initialization."""

from backend.app.hybrid_ai.model_registry import (
    CentralLLMRegistry,
    LLMCapability,
    RegisteredLLM,
    VerificationState,
    central_registry,
    recommend_ollama_model,
)
from backend.app.hybrid_ai.providers import (
    AnthropicProvider,
    BaseModelProvider,
    ChatMessage,
    GeminiProvider,
    InferenceResponse,
    OllamaProvider,
    OpenAIProvider,
    ProviderAvailability,
    StreamChunk,
    TokenUsage,
)
from backend.app.hybrid_ai.router import (
    HybridModelRouter,
    ModelProvider,
    ModelRouteDecision,
    RoutedExecutionResult,
    TaskComplexity,
    TaskKind,
    classify_task,
    router,
)
from backend.app.hybrid_ai.settings_store import AISettingsStore, settings_store
from backend.app.hybrid_ai.workflow import (
    TaskWorkflowEngine,
    WorkflowContext,
    WorkflowState,
    engine,
)

__all__ = [
    "AISettingsStore",
    "AnthropicProvider",
    "BaseModelProvider",
    "CentralLLMRegistry",
    "ChatMessage",
    "GeminiProvider",
    "HybridModelRouter",
    "InferenceResponse",
    "LLMCapability",
    "ModelProvider",
    "ModelRouteDecision",
    "OllamaProvider",
    "OpenAIProvider",
    "ProviderAvailability",
    "RegisteredLLM",
    "RoutedExecutionResult",
    "StreamChunk",
    "TaskComplexity",
    "TaskKind",
    "TaskWorkflowEngine",
    "TokenUsage",
    "VerificationState",
    "WorkflowContext",
    "WorkflowState",
    "central_registry",
    "classify_task",
    "engine",
    "recommend_ollama_model",
    "router",
    "settings_store",
]
