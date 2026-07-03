"""
Shared Gemini API helper utilities used across chat services.
"""
import re
from typing import Any, Dict, List


def get_safety_settings(model: str) -> List[Dict[str, str]]:
    """Build safety settings for a Gemini API request."""
    if model == "gemini-2.0-flash-exp":
        threshold = "OFF"
    else:
        threshold = "BLOCK_NONE"
    return [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": threshold},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": threshold},
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": threshold},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": threshold},
        {"category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": threshold},
    ]


def has_media_parts(contents: List[Dict[str, Any]]) -> bool:
    """Check whether any content entry contains inline_data (images, audio, video)."""
    for content in contents:
        if not content or "parts" not in content:
            continue
        parts = content["parts"]
        if not isinstance(parts, list):
            continue
        for part in parts:
            if isinstance(part, dict) and ("inline_data" in part or "image_url" in part):
                return True
    return False


def extract_status_code_from_error(error_msg: str, default: int = 500) -> int:
    """Extract an HTTP status code from an error message string."""
    match = re.search(r"status code (\d+)", error_msg)
    if match:
        return int(match.group(1))
    return default
