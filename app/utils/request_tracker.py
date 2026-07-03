"""
Shared request-tracking context manager used across chat services to
deduplicate the try/except/finally timing + logging boilerplate.
"""

import datetime
import logging
import time

from app.database.services import add_error_log, add_request_log
from app.utils.gemini_helpers import extract_status_code_from_error


class RequestTracker:
    """Tracks timing, success/failure, and persists request + error logs."""

    def __init__(self, model: str, api_key: str, error_type: str,
                 logger: logging.Logger):
        self.model = model
        self.api_key = api_key
        self.error_type = error_type
        self.logger = logger

        self.is_success = False
        self.status_code: int | None = None
        self.start_time: float = 0
        self.request_datetime: datetime.datetime | None = None

    def start(self) -> "RequestTracker":
        self.start_time = time.perf_counter()
        self.request_datetime = datetime.datetime.now()
        self.is_success = False
        self.status_code = None
        return self

    def mark_success(self) -> None:
        self.is_success = True
        self.status_code = 200

    async def record_error(self, error: Exception,
                           payload: dict | None = None) -> None:
        error_msg = str(error)
        self.is_success = False
        self.status_code = extract_status_code_from_error(error_msg)
        await add_error_log(
            gemini_key=self.api_key,
            model_name=self.model,
            error_type=self.error_type,
            error_log=error_msg,
            error_code=self.status_code,
            request_msg=payload,
        )

    async def finalize(self) -> None:
        end_time = time.perf_counter()
        latency_ms = int((end_time - self.start_time) * 1000)
        await add_request_log(
            model_name=self.model,
            api_key=self.api_key,
            is_success=self.is_success,
            status_code=self.status_code,
            latency_ms=latency_ms,
            request_time=self.request_datetime,
        )
