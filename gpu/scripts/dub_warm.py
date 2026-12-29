"""Models kept between runs of a script.

The editor voices a line or two at a time, and loading the voice model took longer than voicing them (2026-12-28, one
line: 5.5 s of the script's 17 on imports and weights, 2 s on the line). So the editor's worker keeps one process
alive, dub_voice_server.py, which runs dub_episode_tts.py again and again; what the script asks to keep() stays in
that process - and in the GPU's memory - until it is stopped. Run by itself the script gets its models as before."""

KEPT = None  # {name: thing} in a process that keeps models (dub_voice_server.py sets it); None anywhere else


def keep(name, make, alive=None):
    """The thing called `name`: made once in a keeping process - and again when alive(thing) says it is gone - and
    every time elsewhere."""
    if KEPT is None:
        return make()
    if name not in KEPT or (alive is not None and not alive(KEPT[name])):
        KEPT[name] = make()
    return KEPT[name]


def has(name):
    """Is `name` kept already (so that a script can say whether it loaded a model or found it loaded)."""
    return KEPT is not None and name in KEPT
