"""Spot uncensored, abliterated and unfiltered model uploads.

Hugging Face has no field for "this model has had its refusals removed", so the
marker is the name (``Qwen3-8B-abliterated``, ``Llama-3.1-8B-Instruct-heretic``,
``Dolphin3.0-...``) or a tag the uploader added. A quantized upload counts when
the repository it quantizes does, since converters often keep a clean name.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from whichllm.models.types import ModelInfo

# Unambiguous words: a match anywhere in the repository name is enough.
_SUBSTRING_MARKERS = (
    "uncensor",
    "abliterat",
    "abliter",
    "obliterat",
    "unfiltered",
    "heretic",
)
# Names of uncensored lines. They count as a whole word only, with digits and
# separators allowed after it (``Dolphin3.0``, ``Lexi-Uncensored``), so a longer
# word that happens to start with one (``LexiSuite``) does not match.
_WORD_RE = re.compile(r"(?i)(?<![a-z])(?:dolphin|lexi|josiefied)(?![a-z])")
# Hugging Face tags that say the same thing.
_TAG_MARKERS = ("uncensor", "abliterat", "heretic", "unfiltered")

# Name fragments that make a derivative uncensored, for the penalty rule in
# ``ranking_filters``. Other derivative names (roleplay, nsfw, merges) are not
# about refusals and keep their penalty.
UNCENSORED_PENALTY_PATTERNS = frozenset(
    {"heretic", "abliterat", "abliter", "uncensored", "obliterat", "lexi"}
)


def _name_is_uncensored(model_id: str) -> bool:
    name = model_id.rsplit("/", 1)[-1].lower()
    if any(marker in name for marker in _SUBSTRING_MARKERS):
        return True
    return _WORD_RE.search(name) is not None


def is_uncensored(
    model_id: str,
    tags: Iterable[str] = (),
    base_model: str | None = None,
) -> bool:
    """True when the repository, its tags or the repo it derives from say so."""
    if not model_id:
        return False
    if _name_is_uncensored(model_id):
        return True
    if base_model and _name_is_uncensored(base_model):
        return True
    for tag in tags:
        lowered = tag.lower()
        if any(marker in lowered for marker in _TAG_MARKERS):
            return True
    return False


def model_is_uncensored(model: ModelInfo) -> bool:
    """:func:`is_uncensored` for a catalog entry."""
    return is_uncensored(model.id, model.tags, model.base_model)
