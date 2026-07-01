"""Unit tests for langchain-sibfly (no network; request-building + shaping)."""

import httpx
import pytest

from langchain_sibfly import SibflyGroundMotion, SibflyMotionInput


def test_tool_metadata():
    tool = SibflyGroundMotion(api_key="sf_test")
    assert tool.name == "sibfly_ground_motion"
    assert tool.args_schema is SibflyMotionInput
    assert "mm/year" in tool.description


def test_request_args_by_address():
    tool = SibflyGroundMotion(api_key="sf_test")
    args = tool._request_args("1100 Congress Ave, Austin TX", None, None, False, None, None)
    assert args["params"] == {"address": "1100 Congress Ave, Austin TX"}
    assert args["headers"]["Authorization"] == "Bearer sf_test"
    assert args["url"].endswith("/api/v1/motion")


def test_request_args_by_coords_with_gates():
    tool = SibflyGroundMotion(api_key="sf_test")
    args = tool._request_args(None, 30.3244, -97.8102, True, 400, 0.7)
    assert args["params"] == {
        "lat": 30.3244,
        "lon": -97.8102,
        "dry_run": 1,
        "max_age_days": 400,
        "min_confidence": 0.7,
    }


def test_request_args_requires_location():
    tool = SibflyGroundMotion(api_key="sf_test")
    with pytest.raises(ValueError):
        tool._request_args(None, None, None, False, None, None)


def test_missing_key_raises():
    tool = SibflyGroundMotion()
    with pytest.raises(ValueError):
        tool._resolve_key()


def test_shape_drops_nulls():
    shaped = SibflyGroundMotion._shape(
        {
            "status": "ok",
            "velocity_vertical_mm_yr": -6.0,
            "assessment_code": "notable_subsidence",
            "cost_usd": 0.4,
            "seasonal_amplitude_mm": None,
            "query": {"address": "x", "lat": 1.0, "lon": 2.0, "geocoded_address": None},
            "internal_debug": "dropped",
        }
    )
    assert shaped["status"] == "ok"
    assert shaped["velocity_vertical_mm_yr"] == -6.0
    assert "seasonal_amplitude_mm" not in shaped  # null dropped
    assert "internal_debug" not in shaped  # not in keep-list
    assert shaped["query"] == {"address": "x", "lat": 1.0, "lon": 2.0}


def test_handle_returns_402_as_data():
    """A structured 402 (out of credits) is returned, not raised."""
    tool = SibflyGroundMotion(api_key="sf_test")
    resp = httpx.Response(
        402,
        json={
            "error": "insufficient_credits",
            "code": "insufficient_credits",
            "message": "Not enough credits.",
            "top_up_url": "https://sibfly.com/buy",
            "retryable": False,
        },
        request=httpx.Request("GET", "https://sibfly.com/api/v1/motion"),
    )
    out = tool._handle(resp)
    assert out["error"] == "insufficient_credits"
    assert out["top_up_url"] == "https://sibfly.com/buy"


def test_handle_raises_on_non_json_5xx():
    tool = SibflyGroundMotion(api_key="sf_test")
    resp = httpx.Response(
        500,
        text="upstream boom",
        request=httpx.Request("GET", "https://sibfly.com/api/v1/motion"),
    )
    with pytest.raises(httpx.HTTPStatusError):
        tool._handle(resp)
