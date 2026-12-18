# Changed for tiny-voca-de: the German front end's revision chosen to match the checkpoint, German sentence splitting and messages (now in textsplit.py), --voice checked against the checkpoint, AI-generated audio mark, Vocos post-filter (used by default when its file is next to the checkpoint). Original: tiny-voca by n4ze3m (Apache-2.0).
import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import torch
from .config import CHECKPOINT_FORMAT, Config
from .model import TinyVoca, UtteranceTooLong
from .vocos import add_vocos_arguments, vocos_from_arguments
from .textsplit import _CLAUSE_END, _CLOSING, _NOT_AN_END, _NOT_AN_END_DE, _SENTENCE_END, _SPACE, _TEXT_END, finished, sentences, shorter  # noqa: F401
from .text import (DE_REVISIONS, FRONTEND_VARIABLE, FRONTENDS, NothingToPronounce, de_revision, frontend, frontend_fingerprint,
                   phonemize, set_de_revision, set_frontend)

# The loudest sample of the audio that ``speak_text`` and the command return.
PEAK = 0.99
# Said when no sentence of a text could be read.
ENGLISH_ONLY = "tiny-voca only reads English for now"
GERMAN_ONLY = "tiny-voca-de reads German text"


def _match_de_revision(wanted):
    """Switch the German front end to the revision whose fingerprint is ``wanted``, or leave it unchanged."""
    current = de_revision()
    for revision in (current,) + tuple(r for r in DE_REVISIONS if r != current):
        set_de_revision(revision)
        if frontend_fingerprint() == wanted:
            return True
    set_de_revision(current)
    return False


def load_model(path, device="cpu", check_frontend=True):
    """``check_frontend=False`` lets a checkpoint speak tokens of the other
    front end (same inventory, slightly different conventions): for listening
    tests of the new phonemizer before the model is retrained on it."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != CHECKPOINT_FORMAT:
        raise ValueError("unsupported checkpoint format: byte-token checkpoints (format 2-3) cannot be used with this code")
    wanted = state["frontend"]["fingerprint"]
    if check_frontend and wanted != frontend_fingerprint():
        if not (frontend() == "de" and _match_de_revision(wanted)):
            raise ValueError("checkpoint was trained with a different phoneme inventory/front end")
    model = TinyVoca(Config.from_dict(state["config"]))
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def match_frontend(path):
    """Select the front end the checkpoint was trained with."""
    wanted = torch.load(path, map_location="cpu", weights_only=True)["frontend"]["fingerprint"]
    if frontend() == "de":   # the German table is fixed at import time; its revision is not
        return "de" if _match_de_revision(wanted) else None
    for name in FRONTENDS:
        if name == "de":
            continue
        set_frontend(name)
        try:
            if frontend_fingerprint() == wanted:
                return name
        except ImportError:
            continue
    set_frontend(FRONTENDS[0])
    return None


def _only():
    return GERMAN_ONLY if frontend() == "de" else ENGLISH_ONLY


def limit_peak(wave, peak=PEAK):
    """``wave`` scaled down as a whole when its loudest sample is above
    ``peak``; quieter audio is returned as it is. The model sometimes peaks
    above 1.0, and that clips when the audio is saved as 16-bit samples."""
    loudest = float(wave.abs().max()) if wave.numel() else 0.0
    return wave * (peak / loudest) if loudest > peak else wave


def _style_tensor(model, style, device):
    if not model.config.styles:
        return None
    if isinstance(style, int):
        idx = style
    elif style is None:
        idx = 0
    else:
        from .expressive_de import resolve_style
        idx = model.config.styles.index(resolve_style(style, model.config.styles))
    return torch.tensor([idx], dtype=torch.long, device=device)


def _voice(model, phones, voice, speed, pitch_shift, seed, pitch_range, style=None, direct_vocos=None):
    """Phonemes -> (float waveform tensor, details): one call of the model."""
    device = next(model.parameters()).device
    tokens = torch.tensor([phones.ids], device=device)
    stress = torch.tensor([phones.stress], device=device)
    speaker = torch.tensor([model.config.speakers.index(voice)], device=device)
    styles = _style_tensor(model, style, device)
    # mark=True: the audio carries the machine-readable AI-generated mark (EU AI Act, Article 50(2)); see watermark.py.
    audio, lengths, details = model.synthesize(tokens, stress, torch.tensor([len(phones)], device=device), speaker, speed, pitch_shift, seed,
                                               pitch_range, mark=True, styles=styles, direct_vocos=direct_vocos)
    if not torch.isfinite(audio).all():
        raise RuntimeError("model produced non-finite audio")
    return audio[0, :int(lengths[0])].cpu(), details


def speak(model, text, voice, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, style=None):
    """One utterance: text -> (float waveform tensor, phonemized text, details).
    Same front end as training. The audio is the model's output as it is and
    can peak above 1.0 (see ``limit_peak``). ``speak_text`` reads text of any
    length."""
    active_style = style
    if model.config.styles:
        from .expressive_de import extract_style
        active_style, text = extract_style(text, default=style or model.config.styles[0], available=model.config.styles)
    phones = phonemize(text)
    if len(phones) > model.config.max_tokens:
        raise ValueError("text is too long for one utterance; speak_text splits it into sentences")
    wave, details = _voice(model, phones, voice, speed, pitch_shift, seed, pitch_range, style=active_style)
    return wave, phones, details


def speak_text(model, text, voice, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, peak=PEAK, vocos=None, style=None):
    """Text of any length -> (float waveform tensor, phonemized utterances).

    The text is read sentence by sentence and the audio is joined. A text that
    ends without a mark gets a full stop (``finished``). A sentence
    too long for one call of the model (``max_tokens`` phonemes or
    ``max_frames`` frames) is cut after commas, then between words. A sentence
    with nothing to pronounce (another script, a face, signs only) is skipped;
    when no sentence could be read, ``NothingToPronounce`` says so. The audio
    is scaled down as a whole when it peaks above ``peak``, so that it can be
    saved as 16-bit samples without clipping; ``peak=None`` returns the
    model's output as it is. ``vocos`` (``tiny_voca.vocos.load_vocos``) resynthesises the
    joined audio with the Vocos post-filter, which carries the AI-generated mark too."""
    limit = model.config.max_tokens - 12
    waves, spoken = [], []
    default_style = style or (model.config.styles[0] if model.config.styles else None)

    from .vocos import DirectVocos, FlowMelVocos
    direct = vocos if isinstance(vocos, (DirectVocos, FlowMelVocos)) else None
    post = None if direct is not None else vocos

    def read(piece, piece_style):
        if model.config.styles:
            from .expressive_de import extract_style
            piece_style, piece = extract_style(piece, default=piece_style, available=model.config.styles)
            if not piece:
                return
        try:
            phones = phonemize(piece)
        except NothingToPronounce:
            return
        if len(phones) <= limit:
            try:
                kw = {}
                if piece_style is not None:
                    kw["style"] = piece_style
                if direct is not None:
                    kw["direct_vocos"] = direct
                wave, _ = _voice(model, phones, voice, speed, pitch_shift, seed + len(waves), pitch_range, **kw)
            except UtteranceTooLong:
                pass
            else:
                waves.append(wave)
                spoken.append(phones)
                return
        pieces = shorter(piece)
        if not pieces:
            raise ValueError(f"one word is too long to speak: {piece[:40]!r}")
        for part in pieces:
            read(part, piece_style)

    for sentence in sentences(finished(text)):
        read(sentence, default_style)
    if not waves:
        raise NothingToPronounce(f"nothing in the text could be read: {_only()}")
    wave = torch.cat(waves)
    if post is not None:
        with torch.inference_mode():
            wave = post(wave[None].to(next(post.parameters()).device).float())[0].cpu()
    return (wave if peak is None else limit_peak(wave, peak)), spoken


@dataclass(frozen=True)
class StreamChunk:
    """One low-latency PCM frame emitted by ``speak_stream`` for real-time playback and barge-in."""
    audio: torch.Tensor
    sample_rate: int
    text: str
    style: str | None
    interrupted: bool = False
    final: bool = False


def _is_cancelled(cancel):
    if cancel is None:
        return False
    if callable(cancel):
        return bool(cancel())
    return bool(cancel.is_set())


def _apply_cosine_fade_out(frame, fade_samples):
    """Smooth raised-cosine fade-out on a 1-D waveform frame so mid-sentence barge-in never clicks."""
    if frame.numel() == 0:
        return frame
    n = min(int(fade_samples), int(frame.numel()))
    if n <= 0:
        return frame
    out = frame.clone()
    t = torch.linspace(0.0, math.pi, n, dtype=out.dtype, device=out.device)
    ramp = 0.5 * (1.0 + torch.cos(t))
    out[:n] *= ramp
    return out[:n]


def speak_stream(model, text, voice, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, peak=PEAK,
                 vocos=None, style=None, chunk_ms=20, fade_out_ms=10, cancel=None, split_clauses=True):
    """Yield low-latency ``StreamChunk`` frames with instant mid-sentence barge-in support.

    ``text`` may be a string or an iterable of strings (e.g. streamed clauses/sentences from an LLM).
    ``cancel`` may be a ``threading.Event`` (or any zero-arg callable returning ``True`` when the user
    barges in). When ``cancel`` triggers mid-utterance, the current frame receives a smooth cosine
    fade-out of ``fade_out_ms`` milliseconds, is yielded with ``interrupted=True, final=True``, and
    all remaining utterances are skipped immediately without synthesizing them.
    """
    limit = model.config.max_tokens - 12
    sr = model.config.sample_rate
    chunk_samples = max(1, int(round(sr * chunk_ms / 1000.0)))
    fade_samples = max(1, int(round(sr * fade_out_ms / 1000.0)))
    default_style = style or (model.config.styles[0] if model.config.styles else None)

    from .vocos import DirectVocos, FlowMelVocos
    direct = vocos if isinstance(vocos, (DirectVocos, FlowMelVocos)) else None
    post = None if direct is not None else vocos

    text_items = [text] if isinstance(text, str) else text
    utterance_idx = 0

    def iter_pieces(raw_text, base_style):
        for sentence in sentences(finished(raw_text)):
            pieces = shorter(sentence) if (split_clauses and len(sentence) > 120) else [sentence]
            if not pieces:
                pieces = [sentence]
            for piece in pieces:
                yield piece, base_style

    def synth_piece(piece, piece_style):
        nonlocal utterance_idx
        if _is_cancelled(cancel):
            return
        if model.config.styles:
            from .expressive_de import extract_style
            piece_style, piece = extract_style(piece, default=piece_style, available=model.config.styles)
            if not piece:
                return
        try:
            phones = phonemize(piece)
        except NothingToPronounce:
            return
        if len(phones) <= limit:
            try:
                kw = {}
                if piece_style is not None:
                    kw["style"] = piece_style
                if direct is not None:
                    kw["direct_vocos"] = direct
                wave, _ = _voice(model, phones, voice, speed, pitch_shift, seed + utterance_idx, pitch_range, **kw)
            except UtteranceTooLong:
                pass
            else:
                utterance_idx += 1
                if post is not None:
                    with torch.inference_mode():
                        wave = post(wave[None].to(next(post.parameters()).device).float())[0].cpu()
                if peak is not None:
                    wave = limit_peak(wave, peak)
                yield piece, piece_style, wave
                return
        parts = shorter(piece)
        if not parts:
            raise ValueError(f"one word is too long to speak: {piece[:40]!r}")
        for part in parts:
            yield from synth_piece(part, piece_style)

    emitted_any = False
    for item in text_items:
        if _is_cancelled(cancel):
            return
        for piece, base_style in iter_pieces(item, default_style):
            if _is_cancelled(cancel):
                return
            for spoken_text, active_style, wave in synth_piece(piece, base_style):
                total = int(wave.numel())
                pos = 0
                while pos < total:
                    frame = wave[pos: min(pos + chunk_samples, total)]
                    pos += chunk_samples
                    if _is_cancelled(cancel):
                        faded = _apply_cosine_fade_out(frame, fade_samples)
                        yield StreamChunk(faded, sr, spoken_text, active_style, interrupted=True, final=True)
                        return
                    emitted_any = True
                    yield StreamChunk(frame, sr, spoken_text, active_style, interrupted=False, final=False)
    if emitted_any:
        yield StreamChunk(torch.zeros(0, dtype=torch.float32), sr, "", default_style, interrupted=False, final=True)


def main():
    parser = argparse.ArgumentParser(description="Generate speech from a trained tiny-voca inference checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Text of any length; it is read sentence by sentence")
    source.add_argument("--text-file", type=Path, help="Read the text from a file (UTF-8)")
    parser.add_argument("--voice", default=None, help="Speaker name from the checkpoint (default: the first)")
    parser.add_argument("--style", default=None, help="Delivery style/emotion when the checkpoint defines styles (e.g. neutral, excited, whisper)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--pitch-shift", type=float, default=0, help="Added to log F0 (0.058 is about one semitone)")
    parser.add_argument("--pitch-range", type=float, default=1, help="Scale pitch movement around the utterance mean (1 = as predicted)")
    add_vocos_arguments(parser)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--frontend", choices=FRONTENDS, help="Phonemizer (default: TINY_VOCA_FRONTEND, else the one the checkpoint was trained with)")
    parser.add_argument("--allow-frontend-mismatch", action="store_true",
                        help="Speak although the checkpoint was trained on the other front end's tokens")
    args = parser.parse_args()
    import soundfile as sf
    if args.frontend:
        set_frontend(args.frontend)
    elif FRONTEND_VARIABLE not in os.environ:
        match_frontend(args.checkpoint)
    model = load_model(args.checkpoint, args.device, check_frontend=not args.allow_frontend_mismatch)
    voice = args.voice or model.config.speakers[0]
    if voice not in model.config.speakers:
        parser.error(f"--voice must be one of {', '.join(model.config.speakers)}")
    text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
    try:
        vocos = vocos_from_arguments(args, args.checkpoint, args.device)
        raw, spoken = speak_text(model, text, voice, args.speed, args.pitch_shift, pitch_range=args.pitch_range, peak=None,
                                 vocos=vocos, style=args.style)
    except NothingToPronounce:
        parser.exit(1, f"{_only()}. Nothing in the text could be read, so no file was written.\n")
    wave = limit_peak(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Float samples, never above PEAK: a later conversion to 16-bit does not clip. The file also says in its
    # metadata that it is AI-generated (the audio itself carries the mark of watermark.py).
    with sf.SoundFile(args.output, "w", model.config.sample_rate, 1, subtype="FLOAT") as out:
        if out.format in ("WAV", "WAVEX", "FLAC", "OGG"):
            out.software = "tiny-voca-de"
            out.comment = "AI-generated speech (tiny-voca-de). KI-generierte Sprache."
        out.write(wave.numpy())
    for phones in spoken:
        print(" ".join(phones.symbols))
    loudest = float(raw.abs().max())
    scaled = f", scaled down to {PEAK}" if wave is not raw else ""
    print(f"Saved {len(wave)/model.config.sample_rate:.2f}s in {len(spoken)} utterance{'s' if len(spoken) != 1 else ''}; peak={loudest:.4f}{scaled}")


if __name__ == "__main__":
    main()
