"""Centralized exception hierarchy for CausalGate."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Optional


class ErrorCode(str, Enum):
    DATASET_ERROR = "DATASET_ERROR"
    PARSER_ERROR = "PARSER_ERROR"
    GRAPH_BUILD_ERROR = "GRAPH_BUILD_ERROR"
    TOKENIZER_ERROR = "TOKENIZER_ERROR"
    MODEL_LOAD_ERROR = "MODEL_LOAD_ERROR"
    MODEL_INFERENCE_ERROR = "MODEL_INFERENCE_ERROR"
    EXPLANATION_ERROR = "EXPLANATION_ERROR"
    CALIBRATION_ERROR = "CALIBRATION_ERROR"
    BENCHMARK_ERROR = "BENCHMARK_ERROR"
    DATABASE_ERROR = "DATABASE_ERROR"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    RESOURCE_LIMIT_ERROR = "RESOURCE_LIMIT_ERROR"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class CausalGateError(Exception):
    """Structured exception carrying error metadata for API and CLI."""

    def __init__(
        self,
        error_code: ErrorCode,
        message: str,
        *,
        stage: str,
        recoverable: bool = True,
        status_code: int = 400,
        request_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.stage = stage
        self.recoverable = recoverable
        self.status_code = status_code
        self.request_id = request_id
        self.details = details or {}

    def to_dict(self, request_id: Optional[str] = None) -> Dict[str, Any]:
        return {
            "error_code": self.error_code.value,
            "message": self.message,
            "request_id": request_id or self.request_id,
            "recoverable": self.recoverable,
            "stage": self.stage,
            "details": self.details,
        }
