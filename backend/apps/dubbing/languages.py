"""Languages of the dubbing pipeline.

Source (speech recognition): Uzbek goes through the Ovoz pipeline; English through Cohere Transcribe 2.0 (+ Whisper
large-v3 marking phrases it missed; 2026-12-09); the other UN languages through Qwen3-ASR + forced aligner (Arabic:
Whisper large-v3). Target (translation + OmniVoice speech): see TARGET_LANGUAGES.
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
    ("ky", _("Kyrgyz")),
    ("tg", _("Tajik")),
    ("tk", _("Turkmen")),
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
    "en": ("cohere", "Cohere Transcribe 2.0"),
    "ar": ("whisper", "Whisper large-v3"),
}
ASR_DEFAULT = ("qwen3", "Qwen3-ASR-1.7B + forced aligner")
# Engines a language used before: a job recognised with one of them keeps its words (no new recognition on resume).
ASR_BEFORE = {"en": ("qwen3",)}


def asr_for(src: str) -> tuple[str, str]:
    return ASR.get(src, ASR_DEFAULT)


def asr_name(src: str, content_dir) -> str:
    """The word file name of a job: the language's engine, unless the job already has words of an earlier one."""
    name = asr_for(src)[0]
    if not (content_dir / f"words_{name}.json").exists():
        for old in ASR_BEFORE.get(src, ()):
            if (content_dir / f"words_{old}.json").exists():
                return old
    return name
