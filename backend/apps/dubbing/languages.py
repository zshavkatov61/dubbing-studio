"""Languages of the dubbing pipeline.

Source (speech recognition): Uzbek goes through the Ovoz pipeline; the six UN languages through multilingual STT
(Qwen3-ASR + forced aligner; Arabic: Whisper large-v3). Target (translation + OmniVoice speech): see TARGET_LANGUAGES.
"""

from django.utils.translation import gettext_lazy as _

SOURCE_LANGUAGES = (
    ("uz", _("Uzbek")),
    ("ru", _("Russian")),
    ("en", _("English")),
    ("zh", _("Chinese")),
    ("ar", _("Arabic")),
    ("fr", _("French")),
    ("es", _("Spanish")),
)

TARGET_LANGUAGES = (
    ("ru", _("Russian")),
    ("en", _("English")),
    ("uz", _("Uzbek")),
    ("kk", _("Kazakh")),
    ("tr", _("Turkish")),
    ("zh", _("Chinese")),
    ("ar", _("Arabic")),
    ("es", _("Spanish")),
    ("fr", _("French")),
    ("de", _("German")),
    ("hi", _("Hindi")),
)

# Speech recognition per source language: the word file name the pipeline writes and a label for the UI.
ASR = {
    "uz": ("ovoz", "Ovoz (Uzbek pipeline)"),
    "ar": ("whisper", "Whisper large-v3"),
}
ASR_DEFAULT = ("qwen3", "Qwen3-ASR-1.7B + forced aligner")


def asr_for(src: str) -> tuple[str, str]:
    return ASR.get(src, ASR_DEFAULT)
