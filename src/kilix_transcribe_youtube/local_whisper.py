"""Whisper large-v3 (q5_0) on the local CPU: no audio leaves the machine.

The model is not shipped. On first use it is downloaded from its source, at a
pinned revision, after the user accepts its licence, and checked against a
pinned SHA-256 before every run. ``whisper-cli`` is built by the user from the
whisper.cpp revision kilix-transcribe pins (see docs/youtube.md).

``-mc 0`` (no text context carried between windows) is not optional: without
it, the same model on a 21-minute video repeated one sentence 493 times from
11:52 to the end (137% word errors). With it the run scored 3.71%.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from kilix_transcribe_youtube.minimax import Segment

ENGINE_ID = "whisper.cpp"
ENGINE_REVISION = "371b5a7561823ab2bb32142d2751e35e7534727b"  # v1.9.3, as kilix_transcribe.runtime
DEFAULT_THREADS = 6


@dataclass(frozen=True, slots=True)
class Model:
    model_id: str
    filename: str
    url: str
    size: int
    sha256: str
    licence: str
    licensor: str


LARGE_V3_Q5_0 = Model(
    model_id="large-v3-q5_0",
    filename="ggml-large-v3-q5_0.bin",
    url=("https://huggingface.co/ggerganov/whisper.cpp/resolve/"
         "5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-q5_0.bin"),
    size=1_081_140_203,
    sha256="d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1",
    licence="MIT",
    licensor="OpenAI (Whisper weights), converted to ggml by the whisper.cpp project",
)

# (url, destination) -> None; writes the response body to destination.
Downloader = Callable[[str, Path], None]
Runner = Callable[[list[str]], subprocess.CompletedProcess]


class LocalWhisperError(RuntimeError):
    pass


class ModelNotAccepted(LocalWhisperError):
    """The model is not installed and the user has not agreed to download it."""


def urllib_download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "kilix-transcribe-youtube/1"})
    with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def terms(model: Model) -> str:
    return (f"Whisper {model.model_id} is not installed. It is downloaded on first use, never shipped:\n"
            f"  source   {model.url}\n"
            f"  size     {model.size:,} bytes\n"
            f"  sha256   {model.sha256}\n"
            f"  licence  {model.licence}, {model.licensor}\n"
            f"Rerun with --download-model to accept the licence and download it.")


def ensure_model(models: Path, model: Model, *, accept: bool,
                 download: Downloader = urllib_download,
                 progress: Callable[[str], None] = lambda line: None,
                 clock: Callable[[], float] = time.time) -> Path:
    """The verified model file, downloading it only when *accept* is given."""
    path = models / model.filename
    if path.is_symlink():
        raise LocalWhisperError(f"refusing a symlinked model file: {path}")
    if not path.exists():
        if not accept:
            raise ModelNotAccepted(terms(model))
        models.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(models, 0o700)
        partial = models / f".{model.filename}.part"
        partial.unlink(missing_ok=True)
        progress(f"downloading {model.filename} ({model.size:,} bytes) from {model.url}")
        try:
            download(model.url, partial)
            partial.chmod(0o600)
            if partial.stat().st_size != model.size or _sha256(partial) != model.sha256:
                raise LocalWhisperError(
                    f"the downloaded {model.filename} does not match its pinned size and SHA-256; "
                    "nothing was installed")
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)
        receipt = {"model": model.model_id, "url": model.url, "sha256": model.sha256,
                   "size": model.size, "licence": model.licence, "licensor": model.licensor,
                   "accepted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(clock()))}
        receipt_path = models / f"{model.filename}.receipt.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        receipt_path.chmod(0o600)
    if path.stat().st_size != model.size or _sha256(path) != model.sha256:
        raise LocalWhisperError(f"{path} does not match its pinned SHA-256; delete it and download again")
    return path


def whisper_cli_path(environ: dict[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    if env.get("KILIX_WHISPER_CLI"):
        return env["KILIX_WHISPER_CLI"]
    found = shutil.which("whisper-cli", path=env.get("PATH"))
    if not found:
        raise LocalWhisperError(
            "whisper-cli was not found; build whisper.cpp "
            f"{ENGINE_REVISION[:12]} (v1.9.3) and name it with KILIX_WHISPER_CLI")
    return found


def _run(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)


def command(executable: str, model_path: Path, wav: Path, out_stem: Path, threads: int) -> list[str]:
    return [executable, "-m", str(model_path), "-f", str(wav), "-mc", "0", "-l", "en",
            "-t", str(threads), "-ng", "-np", "-oj", "-of", str(out_stem)]


def segments_from_json(payload: dict) -> list[Segment]:
    out = []
    for item in payload.get("transcription", []):
        text = " ".join(str(item.get("text", "")).split())
        offsets = item.get("offsets") or {}
        if not text:
            continue
        start, end = int(offsets.get("from", 0)), int(offsets.get("to", 0))
        out.append(Segment(start, max(start, end), text))
    return out


def transcribe(audio: Path, work: Path, model_path: Path, model: Model, executable: str, *,
               threads: int = DEFAULT_THREADS, runner: Runner | None = None,
               progress: Callable[[str], None] = lambda line: None) -> list[Segment]:
    """Segments on the audio's clock. The result is saved beside a record of
    the model digest and settings, so a second run of the same video is free."""
    runner = runner or _run
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    wav = work / "audio-16000.wav"
    if not wav.is_file():
        runner(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(audio),
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)])
        wav.chmod(0o600)
    stem = work / f"{model.model_id}-mc0"
    result, settings = stem.with_suffix(".json"), stem.with_suffix(".settings.json")
    wanted = {"engine_revision": ENGINE_REVISION, "model_sha256": model.sha256,
              "max_context": 0, "language": "en"}
    if not (result.is_file() and settings.is_file()
            and json.loads(settings.read_text(encoding="utf-8")) == wanted):
        result.unlink(missing_ok=True)
        progress(f"whisper.cpp {model.model_id} is transcribing on {threads} CPU threads "
                 "(about 1.3x the audio's length at 6 threads)")
        runner(command(executable, model_path, wav, stem, threads))
        if not result.is_file():
            raise LocalWhisperError(f"whisper-cli wrote no {result.name}")
        result.chmod(0o600)
        settings.write_text(json.dumps(wanted, indent=2) + "\n", encoding="utf-8")
        settings.chmod(0o600)
    return segments_from_json(json.loads(result.read_text(encoding="utf-8", errors="replace")))
