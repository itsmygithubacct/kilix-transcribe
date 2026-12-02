"""kilix-transcribe-youtube: transcribe a YouTube video.

  kilix-transcribe-youtube VIDEO [--format text|json|webvtt|srt] [--output FILE]
                                 [--score] [--cookies-from-browser BROWSER]
                                 [--engine minimax|whisper-large-v3-q5_0]
                                 [--download-model] [--threads N]
                                 [--glossary-from-description]
  kilix-transcribe-youtube search QUERY [--count N]

VIDEO is a video id or a youtube.com / youtu.be URL. Audio, captions and the
service's replies are kept under the private data directory, so a second run
of the same video reuses them and spends nothing.

--engine whisper-large-v3-q5_0 transcribes on this machine's CPU instead of
uploading the audio to MiniMax. Its model is downloaded on first use, after
--download-model accepts its licence.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from kilix_transcribe.surface import render_transcript

from kilix_transcribe_youtube import ENGINE_ID, MODEL_ID, SCHEMA, align, captions, cues, minimax
from kilix_transcribe_youtube import glossary, local_whisper, paths, score
from kilix_transcribe_youtube.fetch import Fetcher, FetchError
from kilix_transcribe_youtube.video import VideoError, video_id

EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_UNAVAILABLE = 69  # the service refused: plan, balance or key
LOCAL_ENGINE = "whisper-large-v3-q5_0"


def _stderr(line: str) -> None:
    print(f"kilix-transcribe-youtube: {line}", file=sys.stderr, flush=True)


def _search(argv: list[str], fetcher_factory) -> int:
    parser = argparse.ArgumentParser(prog="kilix-transcribe-youtube search")
    parser.add_argument("query", nargs="+")
    parser.add_argument("--count", type=int, default=5, choices=range(1, 51), metavar="N")
    args = parser.parse_args(argv)
    for hit in fetcher_factory(None).search(" ".join(args.query), args.count):
        print(f"{hit.video_id}\t{hit.duration}\t{hit.channel}\t{hit.title}")
    return 0


def _scores(text: str, reference: Path) -> dict[str, float]:
    return {label: round(score.score(text, captions.plain_text(reference), normalized=normalized).wer, 4)
            for label, normalized in (("normalized", True), ("raw", False))}


def _transcribe(argv: list[str], fetcher_factory, transport, environ, download) -> int:
    parser = argparse.ArgumentParser(prog="kilix-transcribe-youtube", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--format", choices=("text", "json", "webvtt", "srt"), default="text")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--score", action="store_true",
                        help="report the word-error rate against the uploader's captions, if any")
    parser.add_argument("--cookies-from-browser", metavar="BROWSER",
                        help="pass a browser profile to yt-dlp (age-restricted videos)")
    parser.add_argument("--engine", choices=("minimax", LOCAL_ENGINE), default="minimax",
                        help="minimax uploads the audio to MiniMax (the default, most accurate); "
                             f"{LOCAL_ENGINE} runs whisper.cpp on this machine")
    parser.add_argument("--download-model", action="store_true",
                        help="accept the local model's licence and download it if it is missing")
    parser.add_argument("--threads", type=int, default=local_whisper.DEFAULT_THREADS,
                        choices=range(1, 65), metavar="N", help="CPU threads for the local engine")
    parser.add_argument("--glossary-from-description", action="store_true",
                        help="correct the spelling of names the video's description spells")
    args = parser.parse_args(argv)

    vid = video_id(args.video)
    root = paths.data_root(environ)
    local = args.engine == LOCAL_ENGINE
    # Before any download: fail fast. Nothing of the key is printed.
    if local:
        model = local_whisper.LARGE_V3_Q5_0
        executable = local_whisper.whisper_cli_path(environ)
        model_path = local_whisper.ensure_model(paths.private_directory(root) / "models", model,
                                                accept=args.download_model, download=download,
                                                progress=_stderr)
        engine_id, model_id, result_name = local_whisper.ENGINE_ID, model.model_id, f"result.{LOCAL_ENGINE}.json"
    else:
        key = paths.read_key(root)
        engine_id, model_id, result_name = ENGINE_ID, MODEL_ID, "result.json"
    run = paths.run_directory(root, vid)

    fetcher = fetcher_factory(args.cookies_from_browser)
    fetched = fetcher.fetch(vid, run)
    _stderr(f"{vid}: audio and captions ready")
    caption_words = captions.timed_words(fetched.auto_captions) if fetched.auto_captions else []
    join_warnings: list[int] = []
    if local:
        segments = local_whisper.transcribe(fetched.audio, paths.private_directory(run / "local"),
                                            model_path, model, executable, threads=args.threads,
                                            progress=_stderr)
        # Whisper's segments are a few seconds long and need no join check.
        words = align.align(segments, caption_words)
    else:
        if not caption_words:
            _stderr("no automatic caption track: asking MiniMax for segment times as well")
        work = paths.private_directory(run / "minimax")
        segments = minimax.transcribe(key, fetched.audio, work, segment_times=not caption_words,
                                      transport=transport, progress=_stderr)
        words = align.align(segments, caption_words, join_warnings=join_warnings)
        for cut in join_warnings:
            _stderr(f"review piece join at {cut / 1000:.1f}s: transcript and auto captions disagree")
    text = " ".join(segment.text for segment in segments)
    corrections: list[glossary.Correction] = []
    if args.glossary_from_description:
        description = fetcher.description(vid, run)
        terms = glossary.terms(description)
        words, corrections = glossary.correct(words, terms, description)
        for fix in corrections:
            _stderr(f"glossary at {fix.start_ms / 1000:.1f}s: {fix.before!r} -> {fix.after!r}")
        _stderr(f"glossary: {len(terms)} terms from the description, {len(corrections)} corrections")
    result = cues.transcript(words)
    rendered = render_transcript(result, args.format)

    timing = ("youtube-auto-captions" if caption_words
              else "whisper-segments" if local else "segment-spread")
    record = {"schema": SCHEMA, "video_id": vid, "engine": engine_id, "model": model_id,
              "timing": timing, "words": len(words), "cues": len(result.segments)}
    if local:
        record.update({"engine_revision": local_whisper.ENGINE_REVISION,
                       "model_sha256": model.sha256, "max_context": 0})
    if join_warnings:
        record["review_joins_ms"] = join_warnings
    if args.glossary_from_description:
        record["glossary_corrections"] = [{"ms": f.start_ms, "from": f.before, "to": f.after}
                                          for f in corrections]
    if args.score:
        if fetched.uploader_captions:
            # The engine's own words, so engines stay comparable; glossary
            # corrections are scored separately.
            for label, value in _scores(text, fetched.uploader_captions).items():
                record[f"wer_{label}"] = value
            record["reference"] = fetched.uploader_captions.name
            _stderr(f"WER against {fetched.uploader_captions.name}: "
                    f"{record['wer_normalized']:.2%} normalized, {record['wer_raw']:.2%} raw")
            if corrections:
                corrected = " ".join(word.text for word in words)
                for label, value in _scores(corrected, fetched.uploader_captions).items():
                    record[f"wer_{label}_after_glossary"] = value
                _stderr(f"after glossary corrections: {record['wer_normalized_after_glossary']:.2%} "
                        f"normalized, {record['wer_raw_after_glossary']:.2%} raw")
        else:
            _stderr("no uploader caption track to score against")
    previous_path = run / result_name
    if not args.score and previous_path.is_file():
        # A run without --score keeps the score an earlier run of the same
        # engine measured.
        try:
            previous = json.loads(previous_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = {}
        if (previous.get("engine"), previous.get("model")) == (engine_id, model_id):
            for name in ("wer_normalized", "wer_raw", "reference"):
                if name in previous:
                    record[name] = previous[name]
    previous_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    previous_path.chmod(0o600)

    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


def main(argv: list[str] | None = None, *, fetcher_factory=None,
         transport=minimax.urllib_transport, environ=None,
         download=local_whisper.urllib_download) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    factory = fetcher_factory or (lambda cookies: Fetcher(cookies_from_browser=cookies))
    try:
        if argv[:1] == ["search"]:
            return _search(argv[1:], factory)
        return _transcribe(argv, factory, transport, environ, download)
    except (VideoError, paths.PrivateDataError, local_whisper.ModelNotAccepted) as error:
        _stderr(str(error))
        return EXIT_USAGE
    except minimax.MiniMaxLimit as error:
        _stderr(f"{error}; pieces already transcribed are kept, so a rerun resumes")
        return EXIT_UNAVAILABLE
    except subprocess.CalledProcessError as error:
        _stderr(f"{Path(str(error.cmd[0])).name} failed with exit status {error.returncode}")
        return EXIT_FAILED
    except (minimax.MiniMaxError, local_whisper.LocalWhisperError, FetchError, OSError) as error:
        _stderr(str(error))
        return EXIT_FAILED
