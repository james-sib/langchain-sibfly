"""LangChain integration for SibFly — measured ground motion per US address.

Exposes :class:`SibflyGroundMotion`, a LangChain ``BaseTool`` that returns how
fast the ground is sinking or rising (mm/year) under any US address, measured
from NASA OPERA Sentinel-1 satellite radar (InSAR) via the SibFly API
(https://sibfly.com). $0.40 per covered report; misses are free.
"""

from importlib import metadata

from langchain_sibfly.tool import SibflyGroundMotion, SibflyMotionInput

try:
    __version__ = metadata.version(__package__)
except metadata.PackageNotFoundError:  # pragma: no cover - local source tree
    __version__ = ""

__all__ = ["SibflyGroundMotion", "SibflyMotionInput", "__version__"]
