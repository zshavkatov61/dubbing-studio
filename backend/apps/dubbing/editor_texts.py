"""The words of the editor page (templates/dubbing/editor.html): its script gets them as one JSON object, so a
translation with a quote in it cannot break the page."""

from django.utils.translation import gettext_lazy as _

TEXTS = {
    "play": _("Play"),
    "pause": _("Pause"),
    "of": _("of"),
    "conflict": _("The changes were saved in another window; this page now shows them."),
    "loadFailed": _("Could not load"),
    "waiting": _("Waiting for the GPU host"),
    "saving": _("Saving"),
    "saved": _("All changes saved"),
    "aPrepare": _("Preparing the editor"),
    "aVoice": _("Voicing the lines again"),
    "aPlace": _("Putting the lines in the mix"),
    "aTake": _("Changing the take"),
    "aBuild": _("Building the video"),
    "st_hear": _("Recognising the speech"),
    "st_who": _("Finding who speaks"),
    "st_translate": _("Translating"),
    "st_voice": _("Voicing"),
    "rHeard": _("Heard anew: new lines {n}, other words in {words}, as before {same}."),
    "rUnheard": _("Not heard this time and left as they were: {n}."),
    "rHeardNone": _("No speech was heard there: nothing changed."),
    "rWho": _("Lines given to another character: {n} of {all}."),
    "rTranslated": _("Lines translated: {n}."),
    "rUntranslated": _("Not translated: {n}."),
    "rVoiced": _("Lines voiced: {n}."),
    "voiceChanged": _("Voice the changed lines"),
    "building": _("The video is being built"),
    "notInVideo": _("The video does not have your changes yet"),
    "inVideo": _("The video is up to date"),
    "gateHead": _("Preparing the editor"),
    "gateLine": _(
        "The GPU host cuts every dubbed line as it sits in the mix and gathers the voices. A minute or two, once for"
        " a language."
    ),
    "gateFailed": _("The editor could not be prepared"),
    "retry": _("Try again"),
    "toCheck": _("To check"),
    "mBusy": _("in work"),
    "mTodo": _("not voiced yet"),
    "mStale": _("changed, voice it again"),
    "mUnclear": _("unclear"),
    "mAgainFailed": _("the last voicing failed"),
    "mSong": _("a song, the original stays"),
    "mOriginal": _("the original stays"),
    "mMute": _("silent"),
    "mNone": _("no words"),
    "mNoText": _("not translated yet"),
    "mEdited": _("edited"),
    "f_read": _("read by the voice-over"),
    "f_phone": _("on the phone"),
    "f_made": _("a made voice"),
    "f_added": _("added"),
    "noLine": _("No line picked"),
    "noLineSrc": _("Pick a line on the timeline to see its original, the voice it was cloned from and its takes."),
    "noLineProps": _("Select a line to see its properties"),
    "noLineHint": _("Click a line on the timeline or in the list: its words, its character and its place in the mix."),
    "says": _("Who says it"),
    "man": _("a man"),
    "woman": _("a woman"),
    "original": _("Original"),
    "srcBack": _("Back to what was recognised"),
    "translation": _("Translation"),
    "revert": _("Back to the first translation"),
    "split": _("Split at the cursor"),
    "splitHint": _("Put the cursor in the translation where the second line begins."),
    "cutHint": _("Click inside the line, away from its ends."),
    "dropLine": _("Remove the line"),
    "voiceFrom": _("The voice is cloned from"),
    "hearSample": _("Hear the sample"),
    "pickSample": _("Pick on the timeline"),
    "pickHint": _("Click a line to take the voice it is dubbed with, or drag a stretch of the original (Esc to stop)."),
    "sampleLen": _("A voice sample is 0.5 to 30 seconds long."),
    "sampleHint": _(
        "A line is cloned from its character's sample. Pick another clip for this line alone, here or with the Voice"
        " picker tool; for all lines of a character, in Characters."
    ),
    "voicesAll": _("The characters' voices, for this line"),
    "voicesFor": _("The characters' voices, for the {n} picked lines"),
    "useVoice": _("Use"),
    "vTaken": _("The voice taken with the picker"),
    "mnTakeVoice": _("Take this voice for other lines"),
    "heldNote": _(
        "Voice taken: {voice}. Click the lines to dub with it; Alt and a click takes another voice, Esc lets it go."
    ),
    "heldNone": _("This line has no voice to take: it is not voiced and has no sound of its own."),
    "heldMade": _(
        "This voice is made from a description, not cloned from a clip, so another line cannot take it. "
        "Change who says the line instead."
    ),
    "heldSelf": _("The voice was taken from this line itself."),
    "heldNoWords": _("The voice is set. The line has no words to voice yet."),
    "heldDrop": _("Let the voice go"),
    "giveVoice": _("Dub with the taken voice: {voice}"),
    "mnGiveVoice": _("Dub with the taken voice"),
    "vHers": _("The character's own voice"),
    "vAuto": _("as the studio chose"),
    "vThisLine": _("this line itself, as it sounds in the original"),
    "vCalm": _("calm voice, {hz} Hz"),
    "vRaised": _("raised voice, {hz} Hz"),
    "vShout": _("shout or cry, {hz} Hz"),
    "vCalmLine": _("the character's calm line"),
    "vShoutNote": _(
        "This sample is a shout or a cry: a voice cloned from it comes out as high and thin. "
        "A calm sample gives a natural voice."
    ),
    "vShoutAuto": _(
        "The character's sample is a shout or a cry, so the voice comes out high and thin. "
        "If the list has a calm voice, choose it."
    ),
    "vShoutCast": _(
        "This sample is a shout or a cry, so every line of the character comes out high and thin. "
        "The character has a calm line: clone from it for a natural voice."
    ),
    "vShoutOnly": _(
        "This sample is a shout or a cry, so every line of the character comes out high and thin. "
        "No calm line of this character was found: pick a calm clip on the timeline if there is one."
    ),
    "useCalm": _("Clone from the calm line, {at}"),
    "vOthers": _("Voices of the other characters"),
    "vPicked": _("Chosen by hand"),
    "hearChosen": _("Hear this sample"),
    "mnOtherVoice": _("Voice with another voice sample"),
    "mnText": _("Edit the words"),
    "mnCut": _("Cut here"),
    "mnAudio": _("Edit the sound of the dub"),
    "aNone": _("This line has no dubbed take"),
    "aNoneHint": _("Voice the line first: then its sound can be shortened, cut and slowed here."),
    "aLen": _("{now} s in the mix, the take is {take} s"),
    "aDrag": _("Drag over the waveform to select a piece of the take"),
    "aSel": _("Selected: {a} to {b} s of the take, {s} s"),
    "aSelNone": _("Drag over the waveform to select a piece of the take."),
    "aKeep": _("Keep only the selection"),
    "aCut": _("Cut the selection out"),
    "aMute": _("Silence the selection"),
    "aPlay": _("Play the take"),
    "aReset": _("The sound as it was voiced"),
    "aIgnored": _("Nearly all of the take was cut, so it plays whole: cut less."),
    "aHead": _("Cut at the start, s"),
    "aTail": _("Cut at the end, s"),
    "aSpeed": _("Tempo"),
    "aAuto": _("fitted"),
    "aFadeIn": _("Fade in, s"),
    "aFadeOut": _("Fade out, s"),
    "aHint": _(
        "The take itself stays as it was voiced: every cut can be taken back. On the timeline the same is done by"
        " dragging the start or the end of the line's clip, on its character's track or on the Dub track; the clip"
        " in the mix is made again a few seconds after a change."
    ),
    "fromMarked": _("The marked stretch"),
    "ownSample": _("The character's own sample"),
    "kMid": _("the character's main sample"),
    "kSpare": _("the character's spare sample"),
    "kHigh": _("the character's sample for a raised voice"),
    "kLow": _("the character's sample for a low voice"),
    "kPicked": _("a clip chosen by hand"),
    "kDubbed": _("one of the character's dubbed lines"),
    "kMade": _("a voice made from a description"),
    "kOwn": _("the line itself"),
    "kNone": _("not voiced"),
    "fromSpan": _("the original from {a} to {b}"),
    "fromDub": _("the dub at {a}"),
    "marked": _("Marked: from {a} to {b}"),
    "noTakes": _("One take so far"),
    "noTakesHint": _("Every time the line is voiced again its take is kept here: hear them and use the best."),
    "takeN": _("Take {n}"),
    "hear": _("Hear"),
    "useTake": _("Use"),
    "heard": _("The check heard"),
    "inMix": _("In the mix"),
    "modeDub": _("Dub"),
    "modeOriginal": _("Original"),
    "modeMute": _("Silence"),
    "gain": _("Louder or quieter"),
    "db": _("dB"),
    "hz": _("Hz"),
    "sec": _("s"),
    "pitch": _("Higher or lower"),
    "semitones": _("semitones"),
    "startsAt": _("Starts at, s"),
    "endsAt": _("Ends at, s"),
    "voice": _("Voice the line"),
    "voiceAgain": _("Voice it again"),
    "playInPlace": _("Play in place"),
    "playOriginal": _("Play the original"),
    "playDub": _("Play the dub"),
    "stepsLine": _("The studio's steps for this line"),
    "stepsRange": _("The studio's steps for the stretch"),
    "stepsHint": _(
        "Each step is the studio's own, run for this stretch only. The lines keep their places: recognition gives"
        " them the words heard now and adds lines where nobody was recognised; who speaks is decided by the LLM that"
        " reads the script, in a few minutes. What a step changes is one step back with Ctrl+Z."
    ),
    "sHear": _("Recognise the speech again"),
    "sWho": _("Find who speaks"),
    "sTranslate": _("Translate again"),
    "sVoice": _("Voice again"),
    "sPlace": _("Mix again"),
    "sAll": _("Recognise, translate and voice again"),
    "stepsPicked": _("The studio's steps for the picked lines"),
    "stepsHintPicked": _(
        "Each step is the studio's own, run for these lines only. Recognition gives each of them the words heard in"
        " it now and adds nothing next to them; who speaks is decided by the LLM that reads the script, in a few"
        " minutes. What a step changes is one step back with Ctrl+Z."
    ),
    "hearTooLong": _("That is {s} s of sound: speech is recognised again in at most {n} minutes at once."),
    "pickedNote": _("Lines picked: {n}"),
    "pickedN": _("lines picked: {n}"),
    "linesPicked": _("For all {n} picked lines"),
    "clearPicks": _("Back to one line"),
    "markPicked": _("Mark them as a stretch"),
    "pickThese": _("Pick these lines"),
    "askRemovePicked": _("Remove the picked lines ({n})? Ctrl+Z brings them back."),
    "removed": _("Lines removed: {n}. Ctrl+Z brings them back."),
    "addNoRoom": _("No room for a new line here: {name} already speaks at this moment or right next to it."),
    "autoNoWords": _(
        "This line has no words yet. The studio can hear what is said here in the original, translate it and voice"
        " it. Or write the translation yourself and voice the line."
    ),
    "autoNoText": _("This line is not translated yet."),
    "autoHear": _("Hear, translate and voice it"),
    "autoTranslate": _("Translate and voice it"),
    "playHere": _("Play the original here"),
    "dubHere": _("Dub this place"),
    "dubHereAs": _("Dub this place as {name}"),
    "addEmpty": _("Add an empty line here"),
    "markHere": _("Mark this place as a stretch"),
    "gapTitle": _("A voice in the original that nobody dubs. Click to mark it, right-click to dub it."),
    "gapHint": _(
        "A voice sounds here in the original and no line stands: the dub passed it by. The main button below hears"
        " it, finds who speaks, translates and voices it."
    ),
    "askTranslate": _("Translations you wrote yourself ({n}) will be replaced. Go on?"),
    "rangeNone": _("No stretch marked"),
    "rangeNoneHint": _(
        "Drag over the timeline with the Stretch tool, or set the start and the end with I and O. Any step of the"
        " studio can then be run for that part alone."
    ),
    "markLine": _("Mark the picked line"),
    "markAll": _("Mark the whole video"),
    "rangeLen": _("{s} s, lines: {n}"),
    "clearRange": _("Clear"),
    "linesOfRange": _("The lines of the stretch: {n}"),
    "noLinesInRange": _("No line has its middle in the stretch."),
    "asIs": _("as it is"),
    "nudge": _("Move in time"),
    "earlier": _("0.1 s earlier"),
    "later": _("0.1 s later"),
    "resetEdits": _("Back to how the studio made them"),
    "removeLines": _("Remove the lines"),
    "askRemove": _("Remove the lines of the stretch ({n})? Ctrl+Z brings them back."),
    "addHere": _("Add a line over the stretch"),
    "sampleFor": _("The stretch as the voice sample of"),
    "thePickedLine": _("the picked line"),
    "apply": _("Apply"),
    "everyone": _("everyone"),
    "nLines": _("{n} of {all} lines"),
    "linesN": _("lines: {n}"),
    "tracksN": _("characters: {n}"),
    "noRows": _("No line matches. Clear the search or pick another character."),
    "noNotes": _("Nothing to check: every line is voiced as it is written."),
    "castHint": _("Pick a character: the voice it is cloned from and what can be done with all its lines."),
    "speaksAt": _("about {hz} Hz"),
    "showLines": _("Show the lines"),
    "voiceAllOf": _("Voice all lines again"),
    "voiceAllAsk": _("Voice all {n} lines of {name} again?"),
    "muteTrack": _("Mute this track while listening"),
    "soloTrack": _("Only this track while listening"),
    "dLine": _("Line"),
    "dWords": _("Its words in the original"),
    "dDub": _("Its dub on the timeline"),
    "dPitch": _("Pitch of the original"),
    "dTake": _("Take in use"),
    "dHeard": _("The check heard"),
    "dCer": _("Letters heard wrong"),
    "dSim": _("Likeness to the character's voice"),
    "dLength": _("Length in the mix"),
    "dSpeed": _("Sped up in the mix"),
    "dCut": _("Cut at the end"),
    "dGain": _("Loudness set by the mix"),
    "dSample": _("Sample"),
    "hint_select": _(
        "Click a line to pick it; Shift and a click, or a box dragged over the tracks, picks several, and the"
        " studio's steps then run for those lines alone. Double click puts the cursor in a line's words, Enter plays"
        " it, Delete removes what is picked. Drag a line to move it, its start or end to shorten its dubbed sound."
    ),
    "hint_range": _(
        "Drag over the timeline to mark any part of the video; click a line to mark exactly it. Then choose what to"
        " do with it in Stretch."
    ),
    "hint_razor": _("Click a line at the moment where it is to be cut in two."),
    "hint_pick": _(
        "Click a line to take the voice it is dubbed with, then click the lines to dub with it. A click on the"
        " Original voice track takes a line as it sounds there, a drag any stretch of the original."
    ),
    "hint_add": _(
        "Click a free place of a character's track to add a line there, or drag for a line of any length; a dashed"
        " box on the Dub track shows a voice nobody dubs. The Selection tool then comes back, and Properties hears,"
        " translates and voices the line with one button."
    ),
    "hint_hand": _("Drag the timeline."),
    "hint_zoom": _(
        "Click to come closer, Alt and a click to step back, drag over a stretch to fill the timeline with it. Ctrl"
        " and the wheel, or a pinch, change the scale under any tool."
    ),
    "hint_text": _("Click a line to write its words."),
}
