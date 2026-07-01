"""SibFly ground-motion tool for LangChain."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import httpx
from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

DEFAULT_BASE_URL = "https://sibfly.com"
_MOTION_PATH = "/api/v1/motion"
_DEFAULT_TIMEOUT = 60.0

# Fields kept from the raw SibFly response. Every non-"ok" status is free (cost_usd 0).
_KEEP = (
    "status",
    "velocity_vertical_mm_yr",
    "velocity_vertical_in_yr",
    "velocity_uncertainty_mm_yr",
    "seasonal_amplitude_mm",
    "total_motion_mm",
    "trend",
    "assessment",
    "assessment_code",
    "confidence",
    "near_threshold",
    "neighbor_consistent",
    "data_age_days",
    "data_freshness",
    "frame",
    "pixel_id",
    "n_measurements",
    "last_observation",
    "data_coverage",
    "cost_usd",
    "credits_remaining_usd",
    "would_cost_usd",
    "message",
    "request_id",
)


class SibflyMotionInput(BaseModel):
    """Input schema for :class:`SibflyGroundMotion`."""

    address: Optional[str] = Field(
        default=None,
        description="A US street address, e.g. '1100 Congress Ave, Austin, TX'. "
        "Provide this OR lat+lon.",
    )
    lat: Optional[float] = Field(
        default=None, description="Latitude (use with lon instead of address)."
    )
    lon: Optional[float] = Field(
        default=None, description="Longitude (use with lat instead of address)."
    )
    dry_run: bool = Field(
        default=False,
        description="If true, return a FREE preview (coverage, confidence, and "
        "would_cost_usd) without buying the report or being charged.",
    )
    max_age_days: Optional[int] = Field(
        default=None,
        description="If the newest data is older than this many days, return a "
        "free 'stale_data' result instead of billing a stale reading.",
    )
    min_confidence: Optional[float] = Field(
        default=None,
        description="0-1. If pixel confidence is below this, return a free "
        "'low_confidence' result instead of billing.",
    )


class SibflyGroundMotion(BaseTool):
    """Measure ground motion (subsidence/uplift) for a US address with SibFly.

    Given a US street address (or lat/lon), this tool calls the SibFly API
    (``GET /api/v1/motion``) and returns how fast the ground is sinking or
    rising, in **mm/year** (negative = sinking), measured from NASA OPERA
    Sentinel-1 satellite radar (InSAR) — measured, not modeled.

    Pricing is agent-friendly: **$0.40 per covered report, and misses are
    free** (out-of-coverage, no-data, too-stale, or low-confidence all return
    ``cost_usd: 0``). Use ``dry_run=True`` for a free coverage + price check
    before spending.

    Setup:
        .. code-block:: bash

            pip install -U langchain-sibfly
            export SIBFLY_API_KEY="sf_live_..."

        A key with free starter credits is available at https://sibfly.com
        (agents can self-register: ``POST /api/v1/autonomous/register``).

    Instantiate:
        .. code-block:: python

            from langchain_sibfly import SibflyGroundMotion

            motion = SibflyGroundMotion()          # reads SIBFLY_API_KEY
            motion = SibflyGroundMotion(api_key="sf_live_...")  # or explicit

    Invoke:
        .. code-block:: python

            motion.invoke({"address": "1100 Congress Ave, Austin, TX"})
            motion.invoke({"lat": 30.3244, "lon": -97.8102, "dry_run": True})

    Returns a dict such as::

        {
            "status": "ok",
            "velocity_vertical_mm_yr": -6.0,
            "velocity_uncertainty_mm_yr": 1.5,
            "assessment_code": "notable_subsidence",
            "confidence": 0.86,
            "data_age_days": 73,
            "cost_usd": 0.4,
            "credits_remaining_usd": 0.6,
        }

    Route logic on ``assessment_code`` (one of ``rapid_subsidence``,
    ``notable_subsidence``, ``stable``, ``mild_uplift``, ``strong_uplift``),
    not on the human-readable ``assessment`` string.
    """

    name: str = "sibfly_ground_motion"
    description: str = (
        "Measure how fast the ground is sinking or rising (mm/year) under a US "
        "address, from NASA satellite radar (InSAR). Input a US address OR "
        "lat/lon. Negative mm/year = sinking. Returns velocity, uncertainty, a "
        "stable assessment_code (rapid_subsidence/notable_subsidence/stable/"
        "mild_uplift/strong_uplift), confidence, and data age. Costs $0.40 per "
        "covered report; out-of-coverage and low-quality results are FREE. Pass "
        "dry_run=true for a free coverage + price check first."
    )
    args_schema: type[BaseModel] = SibflyMotionInput

    api_key: Optional[str] = Field(
        default=None,
        description="SibFly API key. Falls back to the SIBFLY_API_KEY "
        "environment variable when not set.",
    )
    base_url: str = Field(
        default=DEFAULT_BASE_URL, description="Base URL of the SibFly API."
    )
    timeout: float = Field(
        default=_DEFAULT_TIMEOUT, description="HTTP request timeout in seconds."
    )

    def _resolve_key(self) -> str:
        key = self.api_key or os.environ.get("SIBFLY_API_KEY")
        if not key:
            raise ValueError(
                "A SibFly API key is required. Pass api_key=... or set the "
                "SIBFLY_API_KEY environment variable. Get a free key at "
                "https://sibfly.com."
            )
        return key

    @staticmethod
    def _shape(payload: Dict[str, Any]) -> Dict[str, Any]:
        """Reduce the raw API response to the relevant fields (drop nulls)."""
        if not isinstance(payload, dict):
            return {"raw": payload}
        out = {k: payload[k] for k in _KEEP if payload.get(k) is not None}
        # Structured error bodies (402 out-of-credits, 429 rate-limited, etc.)
        # are actionable data for an agent, so surface their fields too.
        for k in ("error", "code", "top_up_url", "buy_credits_url", "retryable", "retry_after"):
            if payload.get(k) is not None:
                out[k] = payload[k]
        q = payload.get("query")
        if isinstance(q, dict):
            out["query"] = {
                k: q[k]
                for k in ("address", "geocoded_address", "lat", "lon")
                if q.get(k) is not None
            }
        return out

    def _handle(self, response: "httpx.Response") -> Dict[str, Any]:
        """Return shaped JSON. SibFly errors are structured JSON with a stable
        ``error`` code — return those (e.g. 402 insufficient_credits carries a
        top_up_url) as data instead of raising, so agents can act on them.
        Only unexpected non-JSON / server errors raise."""
        try:
            body = response.json()
        except ValueError:
            body = None
        if response.status_code >= 400:
            if isinstance(body, dict) and (body.get("error") or body.get("code")):
                return self._shape(body)
            response.raise_for_status()
        return self._shape(body)

    def _request_args(
        self,
        address: Optional[str],
        lat: Optional[float],
        lon: Optional[float],
        dry_run: bool,
        max_age_days: Optional[int],
        min_confidence: Optional[float],
    ) -> Dict[str, Any]:
        if not address and (lat is None or lon is None):
            raise ValueError(
                "Provide an 'address' or both 'lat' and 'lon'."
            )
        params: Dict[str, Any] = {}
        if address:
            params["address"] = address
        else:
            params["lat"] = lat
            params["lon"] = lon
        if dry_run:
            params["dry_run"] = 1
        if max_age_days is not None:
            params["max_age_days"] = max_age_days
        if min_confidence is not None:
            params["min_confidence"] = min_confidence
        return {
            "url": f"{self.base_url.rstrip('/')}{_MOTION_PATH}",
            "params": params,
            "headers": {
                "Authorization": f"Bearer {self._resolve_key()}",
                "Accept": "application/json",
            },
            "timeout": self.timeout,
        }

    def _run(
        self,
        address: Optional[str] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        dry_run: bool = False,
        max_age_days: Optional[int] = None,
        min_confidence: Optional[float] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Dict[str, Any]:
        args = self._request_args(
            address, lat, lon, dry_run, max_age_days, min_confidence
        )
        with httpx.Client() as client:
            return self._handle(client.get(**args))

    async def _arun(
        self,
        address: Optional[str] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        dry_run: bool = False,
        max_age_days: Optional[int] = None,
        min_confidence: Optional[float] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Dict[str, Any]:
        args = self._request_args(
            address, lat, lon, dry_run, max_age_days, min_confidence
        )
        async with httpx.AsyncClient() as client:
            return self._handle(await client.get(**args))
