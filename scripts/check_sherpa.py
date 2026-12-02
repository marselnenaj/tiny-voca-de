"""Check the sherpa-onnx export (scripts/export_sherpa.py) with sherpa-onnx 1.x itself (pip install "sherpa-onnx<2").

1. Tokens: a probe model that returns its input as audio shows exactly what sherpa-onnx sends for each sentence.
   That goes through the export's conversion and is compared with ``tiny_voca.text.phonemize`` (the model's own
   front end), and the exported graph is compared with the plain-Python conversion.
2. Audio: the exported model.onnx speaks a few sentences through sherpa-onnx; the files must carry the AI-generated
   mark.

    TINY_VOCA_FRONTEND=de PYTHONPATH=src:scripts python scripts/check_sherpa.py <export dir> <espeak-ng-data dir>
"""
import argparse
import collections
import difflib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import sherpa_onnx
import soundfile as sf

import export_sherpa as E
from tiny_voca import text as T
from tiny_voca import watermark

ROOT = Path(__file__).resolve().parents[1]
SAY = ["Hallo, ich bin die Stimme von tiny-voca DE. Wie klingt das bei dir?",
       "Am Dienstag um halb acht geht es los, und danach hast du frei.",
       "Moment, ich schau kurz nach. Das hat leider nicht geklappt, tut mir leid."]


def tts(model, tokens, data_dir, threads=1):
    vits = sherpa_onnx.OfflineTtsVitsModelConfig(model=str(model), tokens=str(tokens), data_dir=str(data_dir))
    config = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(vits=vits, num_threads=threads),
                                          max_num_sentences=1, silence_scale=1.0)
    return sherpa_onnx.OfflineTts(config)


def probe(directory, chars):
    """A Piper-format model whose 'audio' is its input ids."""
    graph = helper.make_graph(
        [helper.make_node("Cast", ["input"], ["output"], to=TensorProto.FLOAT)], "probe",
        [helper.make_tensor_value_info("input", TensorProto.INT64, [1, "T"]),
         helper.make_tensor_value_info("input_lengths", TensorProto.INT64, [1]),
         helper.make_tensor_value_info("scales", TensorProto.FLOAT, [3]),
         helper.make_tensor_value_info("sid", TensorProto.INT64, [1])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, "T"])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", E.OPSET)])
    model.ir_version = 8
    for key, value in E.METADATA.items():
        model.metadata_props.add(key=key, value=value)
    onnx.save(model, str(directory / "probe.onnx"))
    with open(directory / "probe-tokens.txt", "w", encoding="utf-8") as f:   # every codepoint gets its own id
        for i, char in enumerate(chars):
            f.write(f" {i}\n" if char == " " else f"{char} {i}\n")
        for n, code in enumerate(range(0x21, 0x2ff), start=len(chars)):
            if chr(code) not in chars and not chr(code).isspace():
                f.write(f"{chr(code)} {n}\n")
    return directory / "probe.onnx", directory / "probe-tokens.txt"


def sentences_of(engine, text):
    parts = []
    engine.generate(text, sid=0, speed=1.0, callback=lambda samples, progress: parts.append(
        [int(round(x)) for x in samples]) or 1)
    return parts


def check_tokens(args, chars, tables, front):
    single, pair, level = tables
    with tempfile.TemporaryDirectory() as directory:
        engine = tts(*probe(Path(directory), chars), args.espeak_data)
        lines = [json.loads(line)["text"] for line in open(args.sentences, encoding="utf-8")][:args.limit]
        same = graph_differs = matched = total = 0
        diffs = collections.Counter()
        for text in lines:
            ours = list(T.phonemize(text).ids), list(T.phonemize(text).stress)
            tokens, stress = [T.SYMBOL_TO_ID[T.BOS]], [0]
            for ids in sentences_of(engine, text):
                ids = [i for i in ids if i < len(chars)]
                t, s = E.convert_reference(ids, single, pair, level)
                g = front.run(None, {"input": np.array([ids], np.int64), "input_lengths": np.array([len(ids)], np.int64),
                                     "scales": np.array([0.667, 1.0, 0.8], np.float32), "sid": np.array([0], np.int64)})
                graph_differs += g[0][0].tolist() != t or g[1][0].tolist() != s
                tokens += t[1:-1]
                stress += s[1:-1]
            tokens.append(T.SYMBOL_TO_ID[T.EOS])
            stress.append(0)
            same += (tokens, stress) == ours
            a, b = [T.SYMBOLS[i] for i in ours[0]], [T.SYMBOLS[i] for i in tokens]
            matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
            matched += sum(block.size for block in matcher.get_matching_blocks())
            total += len(a)
            for op, i1, i2, j1, j2 in matcher.get_opcodes():
                if op != "equal":
                    diffs[" ".join(a[i1:i2]) + " -> " + " ".join(b[j1:j2])] += 1
    n = len(lines)
    print(f"{n} texts: tokens and stress identical to tiny_voca.text.phonemize in {same}/{n} ({same / n:.1%}),"
          f" {matched / total:.2%} of the tokens; graph differs from the reference in {graph_differs} sentences")
    for change, count in diffs.most_common(12):
        print(f"  {count:5d}  {change}")
    return graph_differs == 0


def check_audio(args):
    engine = tts(args.export / "model.onnx", args.export / "tokens.txt", args.espeak_data, threads=args.threads)
    ok = True
    for voice in (0, 1):
        for n, text in enumerate(SAY, 1):
            start = time.perf_counter()
            audio = engine.generate(text, sid=voice, speed=1.0)
            seconds = time.perf_counter() - start
            wave = np.array(audio.samples, np.float32)
            path = args.export / f"check-{voice}-{n}.wav"
            sf.write(path, wave, audio.sample_rate)
            marked, score = watermark.detect(wave, audio.sample_rate)
            ok &= bool(marked)
            print(f"voice {voice} line {n}: {len(wave) / audio.sample_rate:.1f} s audio in {seconds * 1000:.0f} ms"
                  f" ({len(wave) / audio.sample_rate / seconds:.0f}x real time, {args.threads} thread),"
                  f" mark found: {marked} (score {score:.1f}) -> {path.name}")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("export", type=Path, help="directory written by export_sherpa.py")
    parser.add_argument("espeak_data", type=Path, help="sherpa-onnx's espeak-ng-data directory")
    parser.add_argument("--sentences", type=Path, default=ROOT / "voice-design/scripts.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    chars, single, pair, level = E.tables()
    with tempfile.TemporaryDirectory() as directory:
        import torch
        path = Path(directory) / "front.onnx"
        front = E.Front(single, pair, level).eval()
        example = (torch.tensor([[1, 5, 6, 2]]), torch.tensor([4]), torch.tensor([0.667, 1.0, 0.8]), torch.tensor([0]))
        torch.onnx.export(front, example, str(path), input_names=["input", "input_lengths", "scales", "sid"],
                          dynamic_axes={"input": {1: "codepoints"}}, opset_version=E.OPSET, dynamo=False)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        tokens_ok = check_tokens(args, chars, (single, pair, level), session)
    audio_ok = check_audio(args)
    print("OK" if tokens_ok and audio_ok else "FAILED")
    raise SystemExit(0 if tokens_ok and audio_ok else 1)


if __name__ == "__main__":
    main()
