"""CausalGate Adaptive Engineer: Accuracy-First Code Verification and Repair Platform."""

from __future__ import annotations

from enum import Enum


class GateStatus(str, Enum):
    VERIFIED = "VERIFIED"
    PARTIALLY_VERIFIED = "PARTIALLY VERIFIED"
    UNVERIFIED = "UNVERIFIED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"
