"""The steps of one dubbing job, in order. Shared by the API (to show the plan) and the GPU runner."""

from django.utils.translation import gettext_lazy as _

from .languages import asr_for


def plan(src: str, targets: list[str]) -> list[tuple[str, str]]:
    """[(key, title)] - per target language: translate, voice, mix."""
    steps = [
        ("fetch", _("Fetch the video")),
        ("separate", _("Voice apart from the background (Demucs)")),
        ("stt", _("Speech recognition (%(asr)s)") % {"asr": asr_for(src)[1]}),
        ("diarize", _("Who speaks when (3D-Speaker)")),
        ("lines", _("Lines and emotions")),
        ("cast", _("Who is who (GLM)")),
    ]
    for t in targets:
        steps += [
            (f"translate:{t}", _("Translation to %(lang)s (GLM)") % {"lang": t}),
            (f"tts:{t}", _("Voicing %(lang)s (OmniVoice)") % {"lang": t}),
            (f"mix:{t}", _("Mix and video %(lang)s") % {"lang": t}),
        ]
    steps.append(("report", _("Translation table and files")))
    return steps
