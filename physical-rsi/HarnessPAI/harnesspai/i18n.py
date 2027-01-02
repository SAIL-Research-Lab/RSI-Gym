"""Language of human-facing output (terminal progress, --help, generated reports).

Model-facing text (every prompt, and the run artifacts agents read back) is always
English and never goes through this module.

Pick the language with, in order of precedence:
  * ``harnesspai --lang zh|en ...`` (sets ``HARNESSPAI_LANG`` for the stage)
  * the ``HARNESSPAI_LANG`` environment variable
  * ``lang:`` in ``configs/local.yaml``
  * default ``zh``

Both versions stay side by side at the call site — ``t("中文", "English")`` — so a
string is edited in one place and the two cannot drift apart.
"""

from __future__ import annotations

import os

LANGS = ("zh", "en")
DEFAULT = "zh"


def lang() -> str:
    value = os.environ.get("HARNESSPAI_LANG")
    if not value:
        from harnesspai import config
        value = config.local().get("lang") or DEFAULT
    value = str(value).lower()
    return value if value in LANGS else DEFAULT


def t(zh: str, en: str) -> str:
    """Return the string for the current language."""
    return en if lang() == "en" else zh
