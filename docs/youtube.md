# kilix-transcribe-youtube

`kilix-transcribe-youtube` transcribes a YouTube video and prints the
transcript as text, JSON, WebVTT or SRT. It uses the method that was most
accurate on three reference videos: MiniMax `asr-1.0` supplies the words, and
YouTube's own automatic caption track supplies the word timing.

```sh
kilix-transcribe-youtube https://www.youtube.com/watch?v=zaLQ0AnY9dI --format srt --output talk.srt
kilix-transcribe-youtube zaLQ0AnY9dI --score            # also report accuracy against the uploader track
kilix-transcribe-youtube search "using jev in your agent harness"
```

`VIDEO` is an 11-character video id or a `youtube.com`, `youtu.be`,
`/shorts/` or `/embed/` URL. `--cookies-from-browser chrome` passes a browser
profile to yt-dlp for videos that need a signed-in viewer.

## Requirements

- A current `yt-dlp` at `~/.local/bin/yt-dlp`, on `PATH`, or named by
  `KILIX_YT_DLP`. Distribution packages are often too old for YouTube.
- `ffmpeg` and `ffprobe`.
- A MiniMax API key in the private data directory (below).

## Private data

Everything personal stays in one directory readable only by its owner:
`$XDG_DATA_HOME/kilix-transcribe-youtube`, which is
`~/.local/share/kilix-transcribe-youtube` by default
(`KILIX_TRANSCRIBE_YOUTUBE_HOME` overrides it).

```sh
install -d -m 700 ~/.local/share/kilix-transcribe-youtube
install -m 600 /path/to/minimax-key ~/.local/share/kilix-transcribe-youtube/minimax_api_key
```

The key file must be a regular file owned by you with no group or other
permissions, or the command refuses it. The key is sent only in the MiniMax
request header and is never printed, logged or written anywhere else.

Each video gets `runs/<video-id>/` (mode 700, files mode 600): the audio, the
caption tracks, MiniMax's reply for every piece, and `result.json`, a short
record of the method and, with `--score`, the measured word-error rate. A
second run of the same video reuses all of it and makes no new requests. A run
stopped by a MiniMax plan limit (exit status 69) keeps every finished piece and
resumes from the next one.

## How it works

1. yt-dlp downloads the uploader's English caption track, if there is one, and
   YouTube's original-language automatic track (`en-orig`) in two separate
   requests with a pause between subtitle downloads. Asking for several tracks
   in one burst draws HTTP 429, and asking for `en` with automatic captions
   selects a machine translation. Rate limits are waited out and retried.
2. The audio is cut into mono 16 kHz MP3 pieces of 7 minutes, under MiniMax's
   500-second cap. 16 kHz is deliberate: the same video scored 1.00% word
   errors cut at YouTube's 48 kHz and 0.66% at 16 kHz.
3. Each piece goes to MiniMax with `response_format=json`. `verbose_json` adds
   segment times, but its words are different and worse: it writes "I am"
   where the speaker and the uploader's transcript say "I'm". Each mode returns
   the same words on every call, so this is the mode, not chance.
4. MiniMax's words are aligned with the automatic track's word-timed words.
   Words the two agree on take YouTube's timing, and the words between two
   agreements are spread evenly across the gap. A match more than 15 seconds
   outside its own piece is ignored. If a video has no automatic track,
   MiniMax is also asked for `verbose_json`, and its segment times are used.
5. Words are grouped into cues of at most 84 characters (two subtitle lines)
   and 7 seconds, breaking at sentence ends and pauses, and rendered by
   `kilix_transcribe.surface.render_transcript`.

## Why this method

Every available method was tried on three videos with a word-for-word uploader
transcript as the reference. *Normalized* word-error rate ignores spelling
style ("5" and "five", "etc" and "et cetera", "data sets" and "datasets");
`kilix_transcribe_youtube.score` implements it.

| Method | AREX-2 (16:28) | Jev & OpenJevs (19:19) | Jev in your harness (20:25) |
|---|---|---|---|
| **MiniMax asr-1.0** | **0.5%** | **1.3%** | **0.6%** |
| YouTube automatic captions (`en-orig`) | 1.5% | 1.6% | 1.2% |
| Whisper medium.en (local) | 1.7% | 1.9% | 2.6% |
| Whisper small.en (local) | 1.9% | 2.5% | 1.5% |
| Vosk lgraph-en-us (local) | 11.4% | not run | not run |
| Vosk small-en-us (local) | 13.4% | not run | not run |

Whisper medium's 2.6% on the third video comes from leaving out its final 67
words. Whistle could not finish a 2-minute piece within its time limit on the
test machine, the VibeVoice runtime was not built, and the Whisper tiny
runtime was not prepared, so none of the three was scored. The Vosk models were
dropped after the first video. The bench measured MiniMax with
`response_format=json` on 16 kHz audio, the settings the command uses; the
finished command, run on the same three videos with `--score`, measured 0.59%,
1.26% and 0.61%.

## Local engine: Whisper large-v3 (q5_0)

`--engine whisper-large-v3-q5_0` transcribes on this machine's CPU, so the
audio never leaves it. The download from YouTube and the caption timing work
as above, and no MiniMax key is needed.

```sh
KILIX_WHISPER_CLI=/path/to/whisper-cli \
  kilix-transcribe-youtube zaLQ0AnY9dI --engine whisper-large-v3-q5_0 --download-model --format srt
```

- **The model is not shipped.** On first use the command shows the model's
  source, size, SHA-256 and licence (MIT; OpenAI's Whisper weights converted
  to ggml by the whisper.cpp project) and stops. `--download-model` accepts
  the licence. The file is then downloaded from
  `huggingface.co/ggerganov/whisper.cpp` at revision `5359861c`, checked
  against its pinned size (1,081,140,203 bytes) and SHA-256 (`d75795ec...`),
  and installed in `models/` in the private data directory with a receipt of
  the acceptance. A download that does not match installs nothing. The file is
  checked again before every run.
- **`whisper-cli` is not shipped either.** Build it from whisper.cpp
  `371b5a7561823ab2bb32142d2751e35e7534727b` (v1.9.3), the revision
  `kilix-transcribe` pins, and name it with `KILIX_WHISPER_CLI` or put it on
  `PATH`.
- It always runs with `-mc 0`, which stops text context from carrying between
  30-second windows. Without it, the model repeated one sentence 493 times
  from 11:52 to the end of a 21-minute video, for 137% word errors.
- `--threads N` (default 6). On a 16-thread CPU with 6 threads it took
  1.27 times the audio's length.
- The result is kept in `runs/<video-id>/local/` and recorded in
  `result.whisper-large-v3-q5_0.json`, so it does not replace the MiniMax
  record. A second run of the same video is free.

Measured on one 20:47 video with an uploader transcript (`ZINu6a3kVnA`), with
the same scorer as above:

| Method | Normalized | Raw |
|---|---|---|
| MiniMax asr-1.0 | 3.46% | |
| Whisper large-v3 q5_0, `-mc 0` | 3.71% (134 of 3,615) | 3.88% |
| Whisper large-v3 full precision, `-mc 0` | 3.79% (137 of 3,612) | 3.99% |
| Whisper large-v3 q5_0, without `-mc 0` | 137% | |

Full precision was no more accurate on this video, and its model is three
times the size, so q5_0 is the one offered. This is one video. MiniMax is
still the default.

## Name spellings from the description

`--glossary-from-description` downloads the video's description (once; it is
kept as `description.txt`) and corrects the transcript's spelling of names
and terms the description spells, such as "Open BMB" to "OpenBMB" or
"Balestrieri" to "Balestriero". It works with either engine. It is
conservative by design. It corrects only:

- the same letters in a different form, for terms with an inner capital or a
  digit;
- two words that join to such a term;
- a capitalised word that is a close misspelling of a description term, when
  the word does not start a sentence and is not in the description itself.

Links, handles, hashtags, headings in Title Case and capitalised words at the
start of a sentence are not taken as terms. Every correction is printed with
its time and listed in the run record as `glossary_corrections`. With
`--score`, the engine's own words are scored as before, and the corrected text
is scored separately as `wer_normalized_after_glossary`.

On the cached transcripts of eight videos, the corrections agreed with those
made earlier by hand where hand corrections exist (17 of 17 on `oaIgPi4OLcU`,
plus every `OpenCode` and `LoRA` on `4nnFw0TPDKM`). Two names that the
uploader's own transcript of `ZINu6a3kVnA` confirms were also corrected. No
correction was wrong on those three. Those videos were also used to tune the
rules, so this is not a held-out measurement.

## Limits

- English only. Other languages would need their own reference videos before
  this method is trusted for them.
- With the default engine, the words come from a hosted service: the audio of
  each video is uploaded to MiniMax. Use `--engine whisper-large-v3-q5_0` for
  audio that must not leave the machine.
- Word times are YouTube's, so they are as good as YouTube's automatic track;
  a word the two transcripts disagree on is placed between its neighbours.

## Exit status

| Status | Meaning |
|---|---|
| 0 | transcript written |
| 1 | download, ffmpeg, whisper-cli or MiniMax failure after retries, or a model that does not match its pin |
| 2 | bad video id, the key or data directory is missing or too open, or the local model's licence is not yet accepted |
| 69 | MiniMax refused the request (plan, balance or key); finished pieces are kept |

With automatic captions, a warning on stderr identifies piece joins where
the tracks disagree by three or more consecutive words. The corresponding cut
times in milliseconds appear in `result.json` as `review_joins_ms`. Listen at
those times to check the wording. Both tracks can make mistakes. The warning
leaves the selected engine's transcript intact.
