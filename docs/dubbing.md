# Dubbing pipeline: the GPU host

The web part (Django, Postgres, Redis, Celery, nginx) runs in Docker exactly as the template describes. The dubbing
work itself runs **on the GPU host, outside Docker**, in one Celery worker that serves the `gpu` queue: every step is
a subprocess in its own model environment (`~/stt_bench/envs/<name>`), the GPU and the models stay where they are.

```
browser ──▶ nginx ──▶ backend (Docker) ──▶ Postgres / Redis (Docker, also published on 127.0.0.1)
   │                       │ run_job → queue "gpu"
   │ presigned PUT         ▼
   └──────────────▶ MinIO ◀── GPU worker (host, `make gpu-worker`) ──▶ ~/stt_bench/envs/* + GPU
                     ▲            reads the upload, writes mp4 / m4a / srt / translation table
                     └─ video player and downloads (public bucket URLs)
```

## Steps of a job

| Step | What | Environment |
|---|---|---|
| fetch | link → `yt-dlp` (H.264 first, ≤1080p); file → copied from the bucket; checks: audio track, ≤ `DUBBING_MAX_HOURS`, free disk | `tools` |
| separate | voice / background (Demucs htdemucs_ft); only the ~8 s segments being worked on are in RAM and on the GPU: about 2 GB of RAM and 1.6 GB of video memory for any length (until 2026-12-21 the whole track was in RAM, ~20 GB per hour: a 3 h 11 min video was killed by the kernel); same stems. Needs 1.3 GB of temporary disk per hour; stops with a clear error above 3.38 h, where the background WAV would pass 4 GB | `dub` |
| stt | after `separate`: VAD chunks (Silero) on the mix **and on the voice stem**, plus stretches where the voice stem is loud (distorted, shouted or whispered voices under loud music — 5.7 % of an anime episode's words were missed on the mix alone and stayed in English); then words with timestamps: **uz** → Ovoz; **en** → Cohere Transcribe 2.0 (its own word times) + a holes pass: where Whisper large-v3 hears words and Cohere none, the phrase is cut tight (mix and voice stem, 3 paddings) and recognised again (a dragon's distorted roar skipped inside a 22 s chunk was recognised word for word alone); **ru/zh/fr/es** → Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B; **ar** → faster-whisper large-v3. English, 2026-12-09, 2 anime episodes vs the YouTube captions: WER Cohere + holes 4.0 %, Cohere 4.7 %, Parakeet TDT v3 6.4, Whisper 6.6, Qwen3-ASR 7.8 (before), Voxtral Mini 8.5, Granite Speech 4.1 10.5, Canary-Qwen 11.7; chunks of ≤ 8 s were worse (7.3 %). A job recognised before keeps its words | `hf4`, `hf5`, `cohere`, `qwenasr`, `fw` |
| diarize | 3D-Speaker CAM++ (speaker count from the eigengap; when it says one speaker but the speech pieces' mean voice similarity is below 0.25 — one voice measures 0.32–0.50, a cast 0.14–0.21 — the count starts at two: a 28-min sketch show with 14 voices had come out as one speaker and was dubbed in one mixed voice; in such audio the speakers are also counted by average-linkage groups (cosine 0.3, ≥ ~15 s of speech each), and when that count is at least twice the eigengap's it is taken: a 25-min drama had come out as 3 speakers — the villain's cloned voice spoke the hero's calm lines, his father's, the thugs' and the doctor's — now 11), 1 s overlap at speaker changes, word → speaker with CAM++ voice checks; **voice turns** (`diar_voice_turns.py`): inside one speaker's run, where the pitch of neighbouring sentences jumps ≥ 1.6×, a sentence goes to the speaker whose pitch fits and whose voice is closer (a girl's «I bought this for you.» and a boy's «Thank you.» had been one line of the orc chieftain), or to a label of its own when it is no one's voice — a comedian's impressions keep his label; a speaker change in the middle of a sentence with no pause at all («Are you satisfied \| now, Hunter Son?») is a turn-edge error: the sentence goes to one speaker (the voice decides, else whoever began it) — one character was dubbed in two voices | `3dspeaker`, `nemotron` |
| cast | **who says every phrase** (`dub_line_cast.py`), before the lines are built: the words are cut into phrases (voice group change, sentence end, pause ≥ 0.8 s, after a comma ≥ 0.2 s); GLM **looks at one video frame per phrase** (15 a request) and says who is on screen and whether the mouth is open — the script alone does not name everybody; one GLM request names the characters with their looks and tells the story, then blocks of ~70 phrases go in parallel, each with the whole script, the cast and the story — the diarization's voice group and the pitch are only hints. Every block is answered 3 times, the majority decides, and where the answers differ the phrase's own voiceprint chooses among the characters they named. **A frame often shows the listener**, and all three answers then follow it: a phrase of ≥ 1 s that sounds like a main character (voiceprint cosine ≥ 0.55 and ≥ 0.3 above its own character's, pitch within 1.2× of his usual) goes to him — on three other series the frames had given 9 long lines to the listener ("I am thinking of divorcing your son" to the mother-in-law), this took 8 of them back and moved nothing in the drama below. The phrases of bit parts and of "a man in the crowd" are then sorted by person in one request, so a monster does not share a voice with a passer-by. **Songs** are marked too: three answers say which phrases are sung (a song over a scene, a theme, somebody singing), the majority decides, and a sung line is neither translated nor voiced — the mix keeps its original sound. It is asked of phrases, not of characters (one cast had a singer and a woman collecting money as one person). Checked on a 46-min episode against its hand-made dub: 64 of 66 marked phrases are left alone there too; nothing marked in four programmes without songs. **A man with a woman's voice** (every phrase high, 4 phrases or more) is asked about with his frames, three answers: a woman on the phone while the man on screen listens becomes a woman (the translation's grammar too); otherwise his voice stays — a high voice alone can be his own (a youth in an anime at 324–385 Hz, whom the answers call "a man on screen"), and only a man the voice-over reader speaks for gets a made voice. Without a picture (an audio file, a model that takes no images) the script decides alone. The words get the character's label (`CHR_01` speaks most; the diarization's stays in `speaker_diar`). Why: sound alone cannot separate a loud drama — "They Called Him Powerless" had 11 voice groups, nearly all mixed: 156 of 222 hand-checked phrases had the right voice and Chairman Vance (28 phrases) always spoke as Owen. From the script alone 208 of 227 are right, but a nameless monster spoke as the hero and the hostage's son as the crowd; with the frames 215–226 of 227 in seven runs, five of them 225–226 (2026-12-17), for 1–4 minutes more. **A voice-over reader** (2026-12-24): where part of the cast speaks another language, one woman reads the translation for all of them; her phrases are found by the voice (the men's high phrases in one voice, then every phrase in it — 61 phrases of 8 characters in «Rangsiz gullar») and marked `read`; a man she reads all of gets a made voice (`male_voice`), a second such woman too (`female_voice`) — unless the answers see another man of the cast in his frames (shown for comparison): then he was a listener's face, and his phrases go to the women of that conversation by turns (an invented «Rana's husband» was Aziz standing by while the employer spoke). Not taken for a reader: men who shout (their high phrases sound alike too, but at 346–356 Hz and in their own voices) and boys. **A phone call**: the programme cuts the lows of the far side's voice, so a phrase shows its side — one with a full voice among its character's thin ones (or the other way round) goes to the other speaker on its side whose pitch it has (`phone_sides`: the father's «Tinchlikmi? nima gap?» at 125 Hz had been given to the psychologist who phones him). A phrase ends where its last word can end (0.2 s a letter + 0.5 s, 1.5 s at least): the recognition stretches a word over the music after it, and the fingerprint, pitch and frame of «soʻrab ol..» (6.6 s) were taken from what follows — with the true end it went to the woman who says it. One word before a comma joins its sentence when the sound puts both in one voice group (`comma_heads`). Finished requests are kept (`line_cast_partial.json`), so a step interrupted by an LLM outage continues instead of starting over. Jobs cast before 2026-12-16 keep their `roles.json` | `dub`, `nemotron` |
| lines | lines (one speaker, pauses < 0.8 s, cut at sentence ends; a word end the ASR stretched over music or silence is cut to 0.2 s a letter + 0.5 s, at least 1.5 s — one Uzbek word had come out 43 s long and failed the voicing; the mix cuts the mute the same way; a short cry that is a sentence of its own, «Yoʻq,», is a line even when the ASR times it under 0.2 s), emotion2vec+, speaker pitch; a **voiceprint** (CAM++) per line; a **second ASR** (faster-whisper large-v3, not for uz / ar) hears every line again — where it disagrees strongly the translator sees both (a monster's distorted roar was «Power! … I'm in power!» to one ASR and «… I will kill you all!» to the other) | `dub`, `nemotron`, `fw` |
| translate:&lt;lang&gt; | GLM with the whole episode script, 12 lines per request; a speaker whose gender the cast does not name gets a hint from the voice's pitch («probably a woman», ≥ 3 s of speech; a named gender is never overruled), so she does not speak as a man in Russian; the reasoning works on meaning only (no syllable numbers — GLM otherwise recounts every variant: 2–6× the tokens), a question the ASR wrote without «?» («Are you satisfied») gets one in the translation (the TTS reads intonation from punctuation); lines that miss their syllable range get 3 shorter/longer versions **without reasoning** (up to 3 rounds) and our counter picks; a batch whose reasoning runs out of tokens (≈ 1.8k per line — e.g. garbled recognition the model keeps decoding) is answered from its own reasoning notes in one request without reasoning (about a minute, instead of re-reasoning halves one after another); a short video is spread over all 8 parallel requests (60 lines → 8 per request); resumes from its partial file | `dub` |
| tts:&lt;lang&gt; | OmniVoice; **voices per character**: labels the cast step names as one character (a dragon split over four diarization labels) share their voice samples, and a line whose own voice is far from its character's (a roar, a mislabelled line) is never a sample; **one voice sample per character** for all his lines — his cleanest long line (2.5–10 s, most voice over background: a noisy sample, e.g. laughter, makes the clone mumble) at his speaking pitch, in his usual colour and voice — and two more only for the lines he says 1.3 times and more above or below that pitch (a raised voice, a low one), kept while his next lines stay there; until 2026-12-26 a line of 2 s and more was cloned from itself and the others from the three of six clips closest to it, and a clone takes the **colour** of its clip (the room, the microphone, what the separation left of the music): one character's samples gave takes with the lows 11 dB over the middle and 0.8 dB, so her voice went thin and full again from line to line (neighbouring lines of one character more than 6 dB apart in the lows: 22 % of the pairs, in a hand-made dub 8 %, now 1 %); every sample, and less so every take, is brought to the character's colour (`dub_tone.py`: six octaves, the median of his clean lines); **the sample is tuned** before a character with 8 lines and more is voiced: a clone does not speak at its sample's pitch but at 0.82–1.27 of it, each sample in its own way, so his main samples are tried on three of his lines and the one whose clones come out at his speaking pitch is taken, moved by PSOLA if they are still 6 % off; a character's samples, his speaking pitch and his colour are kept in `tts/<lang>/voices.json` and taken from there by every later run of the language (a resume, the editor), so his voice stays the one he was first voiced in; samples are cut from the **44.1 kHz** voice stem (from the 16 kHz one the clone had nothing above 8–10 kHz and sounded muffled) and get **silence before and after** (cut tight they end mid-sound, the model continues it and loses the first word: 8 → 0 lost first words on a test episode) and OmniVoice's 0.1 s fades are cut to 10 ms; every take gets the time its text needs at OmniVoice's own rate +15 % (+30 % under 1.5 s), up to the next line + the 0.3 s overrun the mix allows (at least 0.8 s; short lines swallowed their end); **every line is checked by ear** — Whisper, for Uzbek **Ovoz** (Whisper does not know Uzbek: it flagged 27 of 38 good lines), for Kyrgyz, Tajik and Turkmen **GigaAM-Multilingual-v2** (Whisper has no Kyrgyz) — CER vs the text, the first and last word heard whole (short words exactly, a «…» cut-off counts); **accent guard**: Whisper's language-ID score of the *source* language on each take — above −2.0 (log10) the take sounds foreign (mostly short shouts cloned from the original); up to 4 takes (+2 for short lines): three seeds of the line's sample, then a spare sample of the character; then a **second pass** for lines still unclear or foreign-sounding with this speaker's already voiced clean lines as the reference (the voice in the target language, no accent); **made voices**: a character of `male_voice` / `female_voice` is not cloned — OmniVoice makes the voice from a description (`tts/madevoices/<lang>/`, men 110–140 Hz, women 195–235), one for all the lines; **a line the voice-over reader says** (`read`) is voiced in its character's own voice from his other lines, never from itself; **a voice on the phone** (`dub_pitch.thin_lines`: 150–400 Hz more than 15 dB under 600–3400 Hz at a pitch below 360 Hz; 53 lines of four calls in «Rangsiz gullar», the hand-made dub cuts them the same way) is voiced from the character's full lines when he has them — cloned from the cut voice it was thin in one take and full in the next — and the take is cut to 550–5500 Hz like the original; **pitch** (`dub_pitch.py`): the clone does not keep its reference's pitch (every third take was 15 % and more below the original line, a cry came out at 500–590 Hz), so each line has a pitch to be at — half of the actor's rise or fall against the character's speaking pitch (`dub_pitch.aimed`), within 0.75–1.35 of that pitch — and a take further than 15 % from it is brought back inside (PSOLA from `praat-parselmouth`, timbre and length kept, the smallest move, ×1.3 at most); asked for the actor's own pitch within 12 %, every second take had to be moved and a third of them by more than 20 % — a calm clone raised by a quarter is thin (takes moved by more than 12 %: 196 of 564 → 65, by more than 20 %: 112 → 29; a take's likeness to its character's mean dubbed voice: 0.73 → 0.81); a stretch of a take far from its own level is brought back too — the model often begins a line high and goes on at the right pitch («thin at first, then clear»: 430 Hz, then 260; 11 % of the takes began more than a quarter above their level, 5 % of the original lines), so the take is held within a quarter above and a fifth below the line's pitch, wider where the original line itself goes further; one out of reach, or one whose two halves are still at different pitches where the original's are not (a question that began at 264 Hz and ended at 171), is voiced again and the closest clear take wins; **voice-consistency pass**: every take's voiceprint vs its character's mean dubbed voice — a take below 0.5 (OmniVoice sometimes gives another timbre) is voiced again from the character's most typical dubbed lines; **the editor** (below) voices single lines again with `--edits` and `--only` and keeps every take as a version (`tts/<lang>/versions/`); **songs** (marked by the cast step) and **non-verbal lines** (only «о-о-о», «э-э», «ха-ха», «хм» in the translation, or only interjections in the original: «oh, oh!», «Whoa.», «Huh?» — the translation sometimes makes words of them) are not voiced — the original sound stays; neither is a line that is only a name in no character's voice (a studio's jingle: «Sinimedia.» → «Синимедиа»); a line whose voice stem is silent (loudest 0.2 s < −45 dB: words the recognition heard in silence, «Thank you.» at −59 dB) is not voiced, the original sound stays | `omnivoice` |
| mix:&lt;lang&gt; | dub over the background stem; the original **voice stem is kept wherever no word is spoken** (Demucs puts laughter, applause, crowd there), muted under words (±0.12 s, 40 ms fades), on while the voice goes on without a dip (up to 0.35 s after a word and 1 s before it: the recognition starts the first word of a sentence late, and the original voice was heard before the dubbed line) and through gaps shorter than 0.6 s (`dub_gaps.py`; scraps of the original words had clicked through the dub); the TTS padding is trimmed so a line starts on time; loudness matched per line, ×1.15 max speed-up (ffmpeg `atempo`; a phase vocoder smears the voice), 0.3 s overrun before a cut; mp4 with the dub (track 1) and the original (track 2), srt; a line is put in its place by `dub_place.py`, the same for the whole episode and for one line the editor has voiced again | `dub` |
| report | translation table per language; all results uploaded to the bucket | `dub` |

**Version by the YouTube captions**: for a YouTube link the new-job form asks for the text of the lines - "our speech recognition" (checked, the default) and "the video's YouTube captions" (unchecked). Both: our job runs as usual and, when it is done, the runner makes the captions version next to it (`captions_version`, `runner.make_versions`, once); captions only: one job with `use_captions`. A finished YouTube job without a captions version has a button that makes it (`POST jobs/{uid}/captions/`). Each job shows on top where its text comes from and a button to the other version. A video with no captions in the original language: the captions version stops at the lines step with that error, never quietly using our recognition's text. That version takes the original's work on the GPU host (media, recognition timings, speakers, cast; audio as hard links) and redoes translation, voicing and the mix; the fetch step downloads the video's captions in the source language (the uploader's, else YouTube's automatic captions of the original audio, never machine translations) and `dub_captions.py` makes them the lines' text (each caption word to the line it is spoken in; our ASR stays as `text_asr` and is shown to the translator as the other hearing; caption phrases of 2+ words in no line at all become new lines with the diarization's speaker there - YouTube's "Heat." for music is dropped).

A step whose outputs exist is skipped, so **Resume** continues a failed / stopped job where it stopped. **Stop**
sets a flag; the worker kills the running steps' process groups within ~10 s.

## Parallel work (nothing waits without a reason)

The steps form a graph, not a queue — a step starts as soon as what it needs is done:

```
fetch ─┬─ separate (Demucs) ─────────────┬─ cast ─ lines ─┬─ translate:ru ─ tts:ru ─ mix:ru ─┐
       └─ stt ─ diarize ─────────────────┘                └─ translate:en ─ tts:en ─ mix:en ─┴─ report
                                    (tts also needs separate: voice references come from the voice stem)
```

- Demucs and speech recognition run at the same time; a translated language is voiced and mixed while the next one
  is still translating; a failed language does not stop the others (the job fails at the end, resume redoes the rest).
- The GPU worker runs `DUBBING_PARALLEL_JOBS` jobs at once (default 2: the host has 47 GB RAM), so one job uses the
  GPU while another one waits for the LLM.
- What they use together is limited on the host by a shared ledger (`apps/dubbing/resources.py`, `NEEDS` in
  `runner.py`): GPU memory `DUBBING_GPU_BUDGET_GB` (40 of 48; voicing 10, speech recognition 8, diarization 6,
  Demucs 4, emotions 4) and `DUBBING_CPU_SLOTS` (2 mixes / reports at once). A step waiting for its turn shows
  "waiting for 22 GB of GPU memory - in use by <job>: <step>". A holder that died frees its share by itself.
- LLM requests: **8 slots per key** (the shared rule); the slots of all keys of `GLM_KEYS` are one pool that the
  translations running now divide (`gpu/scripts/glm_client.py`, a ledger under flock). With 3 keys: one translation —
  24 requests at once, two — 12 each, three — 8, four — 6, of one job or several. The **load sliders** of the form
  (`Job.lang_shares`, % per language, 100 in all) shift the parts inside a job: 75 / 25 of two languages — 18 and 6.
  A slot a translation does not need goes to the others; one that starts later gets its part as requests in flight
  end (the log shows "N waiting for their turn"). A key that fails (no answer: 2 min, 401/403: 10 min, 429: 1 min) is
  set aside and the slots left are divided. More requests at once make a short video's batches smaller (4 lines at
  least), so its prompt tokens grow.
- `DUBBING_PARALLEL_STEPS=0` runs the steps one after another (debugging).

## Self-healing (nobody has to watch a job)

| What goes wrong | What the platform does |
|---|---|
| LLM (GLM) server unreachable / timeouts | the step does not fail: the job waits, probing the server every `DUBBING_LLM_CHECK_S` (120 s, `GET /models` with the key, no tokens), and continues by itself when it answers — translation redoes only the lines that failed. Gives up after `DUBBING_LLM_MAX_WAIT_H` (12 h), or when the server answers but lines keep failing for 3 rounds. The step shows "LLM server unavailable since HH:MM" meanwhile. If the server stops answering while the translation (or cast) script runs, the runner notices within a minute (same probe, every 60 s): the step shows "LLM server not answering since HH:MM (no connection)", and after `DUBBING_LLM_STOP_MIN` (10 min) the script is stopped and the step waits as above — before, its requests hung on as "6 request(s) streaming: 0 tokens so far" and the job looked frozen. The script's own progress line now tells "request(s) sent, no reply from the GLM server yet" from streaming ones. |
| GPU memory taken by another process | waits up to `DUBBING_GPU_MAX_WAIT_MIN` (120 min) |
| any other step failure (network during a download, a crash) | the step is retried `DUBBING_STEP_RETRIES` (2) times, after 2 and 4 min |
| bad input (no audio track, longer than `DUBBING_MAX_HOURS`, no source) | fails at once with the reason — retrying cannot fix it |
| GPU worker crashed / killed / host rebooted | cron (`make gpu-cron`) starts the worker again within a minute and at boot; the worker puts the cut-off job back in the queue on start; independently the **watchdog** (Celery beat, every 2 min) requeues any running job whose heartbeat (step `updated_at`, every ~10 s) stopped for `DUBBING_STALE_MIN` (10 min) — at most `DUBBING_AUTO_RESUMES` (3) times per job |
| a queue message lost (Redis restarted / flushed) | the watchdog sends a queued job again when nothing runs and the GPU queue is empty |
| Postgres restarted under a long job | the runner reconnects and retries the write |
| Docker / MinIO containers stopped | `restart: unless-stopped` (needs the Docker service enabled at boot) |

Live updates: the studio page holds a WebSocket (`/ws/dubbing/`, Django Channels over Redis db 2); the GPU worker
and the API publish every change, so the page never reloads. If the socket drops, the page reconnects with backoff
and asks the REST API every 15 s meanwhile. The backend runs ASGI (gunicorn + uvicorn workers); nginx proxies `/ws/`.


## The editor of a finished dub

A finished job has **Open the editor** for every language (`/<lang>/studio/<job>/editor/<language>/`). The page is
laid out as an editing room (the user asked for it with a picture of a film editor, 2026-12-26; its look is its own,
not the studio's theme): a top bar (the jobs, Editing, Export: build the video, the files of the language); the
**source** of the picked line (its original words, which can be corrected, its sound, the voice sample it was cloned
from, its takes, the numbers of its take); the **program monitor** with the timecode, the switch between the dub and
the original, a strip of the whole video and the transport (start and end of a stretch, line to line, a second back
and on, play the stretch); the **properties** of the picked line (who says it, the voice it is cloned from — a list
with its character's own samples first, then the other characters' — the translation, voice it again, its place in
the mix, louder, higher, when), of the lines picked together and of the marked **stretch**; the **project** (the
lines with a search, the characters as bins, what is to be checked); a **tool palette** (selection, stretch, razor,
voice picker, new line, hand, zoom, text); the **timeline** with track heads (the video, the original voice, the
dub, one track per character in his colour with mute and solo for listening, music and effects); level meters; a
status bar with what the tool in hand does. The right button on a line, on the lines picked together, on the stretch
or on an empty place opens the actions for it where the pointer is.

A person can change the words of a line and its original words, give it to another character (or a new one), choose
the clip to clone from — a sample from the list, any other line, any stretch of the original, for one line or for
everything a character says — move the line, make it louder, higher or lower, leave it as the original or silent, add
a line the recognition missed, cut a line in two; then voice the line again (every take is kept and any of them can
be taken back), hear it in its place against the original and build the video again.

**The sound of a dubbed take can be edited** without voicing the line again (a line's `audio` in the edits, applied
when the take is put in the mix: `dub_place.place`): cut at its start or its end - by dragging the start or the end
of the line's clip, on its character's track or on the Dub track, where every take is a clip - a piece taken out or
silenced (selected on the take's waveform in the Dub audio tab), a tempo set by hand instead of the automatic fit
(ffmpeg atempo, 0.6-1.6), fades. The take itself stays as voiced, so every cut can be taken back; when the start is
cut the rest stays where it was heard.

**The voice lists say what each sample is**: a clone is as high as the clip it is cloned from, so a line cloned from
a shout comes out as a thin squeal (a woman's line cloned from her scream at 511 Hz came out at 487 Hz). The page
works out every character's calm pitch from the lines it shows (the median of his lines; of one who cries in most of
them the median of his calm lines when there are 2 s of them, else a man's 150 or a woman's 250 Hz at most) and names
each sample "calm voice", "raised voice" (from 1.25 of that pitch) or "shout or cry" (from 1.6) with its pitch, the
calm ones first; the character's longest low calm line is offered as a sample even when the studio did not choose
it, a shout that is chosen gets a warning, and the Characters bin has "Clone from the calm line" for all his lines.

**Several lines can be picked together** (asked for on 2026-12-27: a marked stretch took every character's lines of
that time, and only one character's were wanted): a box dragged over the tracks picks the lines it touches, Shift or
Ctrl and a click adds a line or takes one away, in the list Shift picks a run; on the Dub track the box picks the
takes of that time. The lines picked move as one when one of them is dragged, the properties show them together (who
says them, the voice they are cloned from, their place in the mix, louder, earlier or later, remove) and the
studio's steps run for them alone. A drag over the video or the original voice still marks a stretch, and so does
the Stretch tool anywhere.

**The voice picker** (the tool that was "Voice sample"): a click on a line takes the voice it is dubbed with - the
clip its take was cloned from, else the one it would be - and every next click dubs a line with it at once (the
sample is set and the line is voiced); Alt and a click takes another voice, a click on the original voice track
takes a line as it sounds there, a drag any stretch of the original. The Voice sample tab lists every character's
voice, to hear one after another and give to the picked line or lines. A voice made from a description has no clip
to hand on: the page says so, and who says the line can be changed instead. The voice taken is the one that SOUNDS:
the clip the take in use was cloned from, whatever was chosen for the line since and is not voiced yet, and whoever
says the line now - a take made before the line was given to another character is still the voice of the one it was
made for (2026-12-28: a line moved to another character was shown with that character's clip, the picker took it,
and six lines were dubbed with a voice the line they were "taken from" does not have). In a job voiced before
2026-12-26 a take says only "the first of its character's six clips"; the editor's state finds the line each of
those clips was cut from by the clip's length (`dub_editor.clip_line`), and the voicing keeps the old list in
runs.json when it has one.

**Where the dub passed a voice by**: the page lays the outline of the original voice over the lines - a moment counts
from 0.3 of a dubbed line's usual level, 0.6 s and longer is a place, a pause of 0.3 s is still the same one (138
places, 188 s, in a 46-minute episode: cries, breath and laughter among them, which nobody dubs) - and draws each as
a dashed box on the Dub track. A click marks it as a stretch; the right button on any empty place offers to dub it:
on a character's track a line of his is put there (as long as the voice sounds, else 2.5 s between its neighbours)
and heard, translated and voiced in one request; elsewhere the stretch goes through the same steps and the studio
finds who speaks. A line without words has one button in its properties for the same.

**The New line tool adds one line and hands back to Selection** (2026-12-28: it stayed in hand, so every click meant
to pick the new line put another one next to it, a dozen on one track, some over each other; and a drag showed its
length as a band over every track, which read as a marked stretch). A click on a free place of a character's track
adds the line, a drag draws it as a dashed box on that track alone; neither goes over another line of the character -
the drag stops at his next line, and where less than 0.3 s is free nothing is added and the status bar says so. A
click on a line that stands there picks it. **Delete or Backspace removes what is picked** (nothing did before): one
line at once, several after a question unless all of them are empty lines just added; the status bar says how many
went and that Ctrl+Z brings them back. A press whose release the page never saw (the window lost the mouse) is given
up at the next move instead of going on by itself.

**A word written long is voiced as the word** (2026-12-29: a line added as «Нееееет!!» sounded like a robot). The
voice model reads such a word letter by letter - in Russian every "е" after a vowel begins with a "й" - so all nine
takes of that line were heard as "Не едет." in two or three quick beats, and the check, which counts letters, held
"Не едет." closer to «Нееееет» than the one take that did say "Нет.". Now the model gets the word as the dictionary
spells it (`dub_text.unstretched`: a vowel three and more times in a row, hyphens between or not, and "е", "ё", "ю",
"я" doubled through a hyphen) and what was heard is compared the same way; the line keeps its words as they were
typed, for the page and the subtitles, and runs.json says what the model was given (`say`). The same line then took
one take instead of nine: "Нет.", clear, 12 s of the voicing script instead of 27. How it is said is the voice
model's, and it does not scream: at that place the actress screams at 770 Hz and the take is a word at her calm
230 Hz, 14 dB quieter in the mix.
**... and it lasts as long as it was written** (the same day: "why is «нееееет» not drawn out?"). The model says a
word in the time a word takes: asked for 1.0-4.0 s for «Нет!!» (42 takes) it padded the take with silence and a
quiet whistle, and the vowel stayed 0.1-0.3 s long. So the length is given to the finished take: the vowel of a
word written long is lengthened (`dub_pitch.held`: Praat's overlap-add lays the vowel's pitch periods out over the
longer time; only the vowel is taken from it, the take's own samples stay around it and are joined where the two
waves agree), after the hearing check, which so hears the word as the model said it. A line of such words alone
lasts as long as the line - and is asked of the model in the time its words take, not the line's; in a line with
other words the vowel gets 0.12 s for every letter it was written over (where the word is in the take: Whisper's
word times). A vowel is made six times longer at most, so a word reaches about a second; of up to six takes the
one whose vowel fills the line best is kept. On the line above: the vowel 0.16 s -> 0.70 s, the word as long as
its line of 1.01 s, the pitch falling from 340 to 200 Hz over it as it fell over the short one. Only a word of one
vowel ("Нееет", "Стооой", "Дааа"): in a longer word ("Мамааа", "Помогитеее") the vowels cannot be told apart by
their loudness (syllables counted right in 27 of 56 short takes at best), so it is said as the model says it. A
take's tempo as a whole is the Dub audio tab's.
**The original voice goes under a dubbed line that was added**, as it does under the pipeline's lines: the
recognition has no words where a line was added by hand, so nothing muted the voice it was put over - on that line
the dubbed word was followed by what was left of the actress's scream, 8 dB louder than the word. The mix now mutes
the stretch of such a line once it has a take (with the same run-on while the voice goes on: there to 176.06 s
instead of 175.53), and the page does it at once, before the next full mix.
**An added line can be left as the original sound** ("In the mix: Original"): nothing is voiced there and the mute
of the words around it stops at its edges, so a scream over the end of a dubbed line is heard as the actress gave
it. The page already played the original for such a line; the built video went on dubbing it (an added line was
always a dubbed one in `dub_edits.apply`, and the mix looked for kept lines among the pipeline's own). Without any
line there the scream is cut: the mute of the last word runs 0.35 s on while the voice sounds, and what is left of
the scream comes through after it.
**A clip chosen for a line stays its voice**: a take that came out unclear was voiced once more from the character's
own clear lines in this language, also when a person had chosen the clip - that line was given one clip's voice and
came out in the voice of two other lines. A line with a chosen clip now keeps it in every pass.

**The scale of the timeline is continuous**: Ctrl or Alt and the wheel, a pinch, the keys, the buttons and the zoom
tool set a scale the timeline glides to (nine tenths of the way in 0.14 s; at once with reduced motion), the moment
under the pointer staying where it is; a slider sets it directly, and a drag with the zoom tool fills the window
with a stretch. A frame of the glide lays out 640 lines in 11-12 ms.

**Any part of the video can go through the studio's steps again** (`redo`): mark a stretch (drag on the original
voice or with the Stretch tool, or I and O at the playhead) or pick lines, and run for them alone
- **recognise the speech again** — the job's own recognition on the stretch (the sound of the video, then the voice
  stem when nothing is heard there; Ovoz: 9 s for a stretch, 6 of them loading the model). The lines that stand there
  keep their bounds, their character, their translation and their takes and get the words heard now; what is said
  where no line stood becomes new lines; nothing is taken away. Lines picked are heard by themselves
  (`dub_redo.py cut --lines`: each one's own sound, a piece after a piece, so lines minutes apart are one request):
  each gets the words heard in it and nothing is added next to them. (The first version cut the words into lines anew:
  with no diarization of the stretch a doorman's answer and the heroine's next words, 0.1 s apart, came back as one
  line of his.)
- **find who speaks** — asked of the LLM that reads the script, the way the cast step asks it (`dub_who.py`: the
  cast, the script around the part with the speaker each line has now, three answers, a line changes hands when two
  agree). Careful rather than thorough: on four scenes of a real episode nothing the cast had right moved, and of
  three lines given to the wrong woman on purpose the one that names her came back. Not by the voice: a line's
  voiceprint carries the room as much as the speaker — in one scene two women and a man were 0.6–0.85 alike and 7
  right lines would have gone to the wrong woman with 0.8–0.9. A line `recognise` added is asked about at once.
- **translate again** — `dub_translate_scene.py --only --edits` with the job's own settings (the whole script as
  context, the corrected original words marked as such), under its own tag: the episode's translation stays as it is.
- **voice again**, **mix again**, or recognise, translate and voice in one go.
What a step finds is a change of the person's edits, laid over the edits as they are by then; the page takes it as
one more change, so Ctrl+Z takes it back.

- **The changes** are a JSON object kept in the database (`Editor.edits`, one row per job and language) and laid over
  the pipeline's lines by `gpu/scripts/dub_edits.py`; the manifest and the translation stay as the pipeline made them.
  The page saves on every change (`PATCH jobs/<uid>/editor/<lang>/` with the revision it has; another window that
  saved meanwhile gets 409 and takes over the newer state).
- **Requests to the GPU host** (`POST jobs/<uid>/editor/<lang>/<verb>/`, `backend/apps/dubbing/editing.py`):
  `prepare` (the editor's files, once for a language: under a minute), `voice` (these lines again:
  `dub_episode_tts.py --edits --only`), `place` (a moved or louder line in the mix again), `take` (back to an earlier
  take), `redo` (`{"steps": ["hear", "who", "translate", "voice"], "start", "end"}` or `"lines"`: the steps above,
  with `dub_redo.py` cutting the part out and turning what the scripts made into a change of the edits; what it did
  is left in `Editor.result` for the page), `build` (`dub_mix.py --edits`, the translation table, and this
  language's video, audio and subtitles replaced in the storage). They wait in `Editor.queue` and run one after
  another on the Celery queue `DUBBING_EDIT_QUEUE` (`edit`), served by a **second worker** on the GPU host
  (`scripts/gpu_worker.sh edit`, one request at a time) so that a line voiced again does not wait behind a whole
  episode; GPU memory and CPU slots go through the same ledger as the jobs. Voicing requests that wait together run
  as one (the model is loaded once). The LLM requests of the editor are counted as the job's usage (`editor:<lang>`).
  The page hears of every step over the WebSocket (`{"edit": {"uid", "lang"}}` → `{"type": "editor"}`).
- **What the page plays** is its own mix, so a change is heard before the video is built: the two stems
  (`editor/background.m4a`, `editor/voice.m4a`), the original voice silenced where the dub speaks (`mutes` of
  `state.json`), and every dubbed line as a clip exactly as it sits in the mix (`editor/<lang>/clips/*.flac`,
  `dub_mix.py --editor`). The original is the two stems with nothing silenced. The files are made in
  `<job>/dub/editor/` by `dub_mix.py --editor` and `dub_editor.py` and sent to the storage under
  `dubbing/<job uid>/editor/`; every file but `state.json` is named by a checksum or a counter, so it is sent once.
- A job voiced before 2026-12-26 opens too (its takes show the clips they were cloned from: the line itself or one
  of six); its lines get the one-sample voice when they are voiced again.

## Disk space and job sizes

The GPU worker measures the server's disk (the one holding `DUBBING_BENCH_DIR`; MinIO's volume is on the same disk
here) every `DUBBING_HOST_REPORT_S` (60 s) and shares the numbers through the cache; the studio's top bar shows
"Disk: free X GB of Y GB", in red under twice `DUBBING_MIN_FREE_GB` (the fetch step refuses to start below it).
No numbers while no GPU worker runs. Every job shows what it keeps: the queue its total, the job sheet its results
in the storage, its work files on the host (measured after every step, re-measured every
`DUBBING_HOST_JOBS_EVERY` reports) and the uploaded original, every file its size. `GET /api/v1/dubbing/host/`
returns the disk numbers. Deleting a job removes its results from the storage at once, and the GPU worker removes
its work folder on the host within minutes (only `runs/studio_<12 hex>` folders whose job is gone and that have not
changed for `DUBBING_ORPHAN_GRACE_MIN`, 10 min; symlinks never followed). `DUBBING_DELETE_WORK_DIRS=0` turns that
off; `make gpu-cleanup` lists such folders and `make gpu-cleanup delete` removes them by hand.

## LLM usage (tokens)

Every LLM step records its requests and tokens (prompt, completion, of them reasoning — taken from the server's own
usage in the streamed answers) in `LLMUsage`, live while the step runs. The studio shows a table per job (by step,
with totals); **LLM usage** in the studio header opens the report by day or month (users see their own, staff
everyone's): jobs, video minutes, tokens, tokens per video minute, cost, CSV download. Rows stay after a job is
deleted. Cost appears when prices are set in `.env`: `DUBBING_LLM_PRICE_PROMPT_PER_M`,
`DUBBING_LLM_PRICE_COMPLETION_PER_M` (per 1M tokens), `DUBBING_LLM_CURRENCY`.

## Setting up the GPU host

Requirements: Docker with Compose (installed by the administrator), the NVIDIA driver, `git` and `curl`. Everything
the pipeline steps need outside Docker comes with one command, run on the GPU host in the repo:

```bash
make gpu-setup      # ~1 h and ~90 GB the first time; safe to run again
make gpu-check      # what is in place, what is missing and the command that fixes it
```

`gpu-setup` (scripts/gpu_setup.sh, logs in `$DUBBING_BENCH_DIR/logs/gpu_setup_*.log`):
1. `uv` (a pinned release) into `~/stt_bench/bin`;
2. the 10 model environments in `~/stt_bench/envs` (`3dspeaker cohere dub fw hf4 hf5 nemotron omnivoice qwenasr tools`) from
   `gpu/envs/<name>.txt`, each on its Python and with torch from the CUDA build its list names. An existing env that
   differs from its list is only reported; `make gpu-setup ARGS=--repair` syncs it to the list;
3. `ffmpeg` (the static build in the tools env) as `~/stt_bench/bin/ffmpeg`; `yt-dlp` lives in the tools env;
4. the CAM++ ONNX model (`diar/models/campp.onnx`, checksum checked) and the 3D-Speaker repo at a pinned commit;
5. the weights of every model the steps load (~17 GB from Hugging Face into `~/stt_bench/models/hf`, ~2 GB from
   ModelScope into `~/.cache/modelscope`), so the first job does not download mid-run; `ARGS=--skip-models` skips them.

Two workers run on the host, both kept alive by `make gpu-cron` (scripts/gpu_worker_watchdog.sh, tmux sessions
`gpuworker` and `editworker`) and both restarted by `make gpu-restart`: the jobs' worker (`scripts/gpu_worker.sh`,
queue `gpu`) and the editor's (`scripts/gpu_worker.sh edit`, queue `edit`, logs in `edit_worker.log`).

**The editor's voice model stays in memory.** 2026-12-28, one line voiced again in the editor: 17 s in
`dub_episode_tts.py` - 8.5 s cutting, colouring and measuring the samples of all 565 lines of the episode, 5.5 s
imports and weights, 2 s the line itself. Now, with `--only`, the script prepares the samples of the asked lines
alone (identical takes; 11-12 s), and the editor's worker runs it in a process that keeps the models:
`gpu/scripts/dub_voice_server.py` runs the script again and again, and what the script asks `dub_warm.keep()` for -
OmniVoice, Whisper, the hearing check of Uzbek / Kyrgyz / Tajik / Turkmen - is loaded by the first request and found
loaded by the next ones (a line: 2.5 s; the whole request with the mix, the state and the upload 3.3-4.6 s). The
takes are the same file byte for byte as from the script run by itself. The process

- is started by the first line voiced when nothing answers on `~/stt_bench/run/voice.sock` (its own log:
  `~/stt_bench/run/voice.log`), and leaves its starter at once;
- reads the voicing script and the `dub_*.py` modules from disk for every request, so a `git pull` of `gpu/scripts`
  needs no restart; `make gpu-restart` stops it with the workers (a change of the process itself, or of an
  environment), and the next line voiced starts it again;
- holds about 4 GB of GPU memory, counted as 6 in the ledger (`resources.hold`, owner "editor/voice model"); a
  request then takes the other 4 of the voicing's 10 for as long as it runs;
- gives way: a job's step or another request that cannot get its memory - in the ledger, or really free on the GPU -
  tells it to leave when no request is using it (`resources.evict`; measured: gone in 0.2 s), and the next line
  voiced loads the model again (11 s once). `make gpu-status` says whether it is loaded.

`DUBBING_KEEP_VOICE=False` runs the script by itself every time, as before; `DUBBING_KEEP_VOICE_IDLE_MIN=30` lets the
model go after half an hour without a request (default 0: it stays). When the process cannot be had - it does not
start, the budget has no room to keep a model - the script runs by itself, and so it does when a run fails in the
process or the process stops in the middle (it is then told to leave: what it kept may be why). A request never
fails for the kept model: at worst a line is voiced as it was before, and the editor's log says so.

Part of it only: `make gpu-setup ARGS="--only envs,tools"` (steps `tools envs diar models`). The LLM key is set by
hand (step 3 below); the setup prints the commands. `make gpu-check ARGS=--quick` skips the import tests.

The worker installs the backend into `backend/.venv` on Python 3.13 (the image's version; `UV_PYTHON`). One
dependency (django-stdimage, from git) needs `msgfmt` to build. Without sudo, unpack gettext into user space once:
`cd /tmp && apt-get download gettext && dpkg -x gettext_*.deb ~/stt_bench/syslibs/root` — the worker script uses it
only for that install step.

1. Clone this repo on the GPU host and create `.env` with **`./scripts/init_env.sh`** (generates every secret; a
   hand-copied `.env.example` keeps `CHANGE_ME` and prod refuses to start). Then in `.env`: `ENVIRONMENT=prod`
   (the registry image has no dev packages), `DJANGO_BEHIND_TLS=False` when the studio is reached over plain HTTP
   (SSH tunnel / private network, no TLS proxy in front). Then `make minio` (shared MinIO + bucket) and
   `make prod deploy`; the entrypoint migrates and creates the admin from `DJANGO_SUPERUSER_*`.
   Postgres and Redis are published on `127.0.0.1:${HOST_DB_PORT}` / `127.0.0.1:${HOST_REDIS_PORT}` for the
   worker (localhost only). Postgres keeps the password it was first started with: if the stack was ever started
   with a placeholder password, drop the (still empty) volumes once: `docker compose -f docker-compose.prod.yml down -v`.
2. In `.env`: `DUBBING_BENCH_DIR` (default `~/stt_bench`), and `DJANGO_MINIO_CUSTOM_URL` = the address the
   **browser** uses for the bucket — uploads go straight from the browser to MinIO (presigned PUT), and videos play
   from it. MinIO's default CORS allows any origin; with S3 or a locked-down MinIO allow `PUT` from the studio origin.
3. LLM keys: the server URL is in `~/stt_bench/.secrets/llm_url` (chmod 600). Keys: `GLM_KEYS` in the repo's `.env`
   on the GPU host, comma-separated, any number (`.env` chmod 600; the worker passes it to the scripts) — a key that
   gets no answer (timeout, no connection) or is refused (401/403/429) is set aside
   for a while; the step log says "GLM key 1/3: no answer -> set aside for 120 s" (never the key). Without `GLM_KEYS`
   the scripts read `~/stt_bench/.secrets/llm_key`. Never put keys in code or logs. A new key in `.env` takes effect
   after `make gpu-restart`. The shared GLM rules (≤ 8 parallel requests per key, counted over all runs on the host,
   backoff) are enforced in `gpu/scripts/glm_client.py`. Request timeout: `DUBBING_GLM_TIMEOUT_S` (3600 — the administrator allowed this key
   answers of any length; set 300 for a key under the shared 300 s rule).
4. Keep the worker running: **`make gpu-cron`** (once) — a user crontab, no sudo: it starts the worker in the tmux
   session `gpuworker` at boot and checks every minute that it is alive (`gpu_worker_watchdog.log` lists restarts).
   Without a worker jobs stay `queued`. By hand: `tmux new -d -s gpuworker 'make gpu-worker 2>&1 | tee -a gpu_worker.log'`.
5. Open `http://<host>:${APP_PORT}/` → log in (admin login) → the studio. Through the bastion forward both the app
   and MinIO (uploads and video go straight to the bucket):
   `ssh -N -L 8050:127.0.0.1:8050 -L 9000:127.0.0.1:9000 dubbing` → `http://localhost:8050`
   (`DJANGO_MINIO_CUSTOM_URL=http://localhost:9000`).

Disk: a 50-minute episode takes ~3 GB on the host (stems, voiced lines, mixes) and ~0.5 GB per language in the bucket.
Deleting a job in the studio removes its bucket files at once and, within minutes, the GPU worker removes its work
folder on the host. `make gpu-cleanup` lists leftover folders of deleted jobs (e.g. while the worker was down) and
`make gpu-cleanup delete` removes them.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| translate step fails with "N lines not translated" | the LLM server was unreachable (HTTP 000 / timeouts). Resume when it is back: only those lines are redone. |
| a step fails with "GPU busy" | another process holds GPU memory (e.g. a vLLM server). Free it and resume. |
| translation log: "N waiting for their turn" | normal: the request slots of all keys are divided between the translations running now. |
| a step says "waiting for … GB of GPU memory" | other jobs' steps use the GPU budget; it starts when they finish. Raise `DUBBING_GPU_BUDGET_GB` only if the GPU has room. |
| upload fails in the browser | the browser cannot reach `DJANGO_MINIO_CUSTOM_URL`, or CORS on the bucket blocks `PUT`. |
| video does not play in Safari | the source was AV1; links are fetched as H.264 first, uploaded files are used as they are. |
| Arabic STT: `libcublas.so.12` not found | the runner sets `LD_LIBRARY_PATH` to the CUDA libs inside `envs/fw`; check they are installed there. |
