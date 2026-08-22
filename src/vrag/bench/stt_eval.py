"""STT head-to-head benchmark: ElevenLabs vs Sarvam on identical audio.

Requirement #1 says "pick one." Picking with evidence beats picking on
published-latency claims alone (docs/DECISIONS.md D-007 is currently based
on network RTT parity + vendor-published numbers - a real WER/latency run
head-to-head is the missing piece). See PERSON_A.md A2.

This benchmark needs *recorded audio*, which nothing in this repo ships
(the corpus is text-only). Two-step workflow:

    # 1. Sample reference text for 10 English + 10 Hindi clips from the
    #    labelled corpus. Add 10 code-mixed Hinglish rows by hand - the
    #    corpus has no code-mixed text - then record ~5s/clip, 16kHz mono,
    #    and fill in each row's audio_path.
    python -m vrag.bench.stt_eval --generate-manifest

    # 2. Once every row has real audio, run both available providers
    #    against every clip and write bench_results/STT.md.
    python -m vrag.bench.stt_eval --manifest bench_results/stt_manifest.jsonl

Nothing here has been run against real audio - there is no recording
environment and no API key in this session. That is stated in
bench_results/STT.md rather than left implicit.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from vrag.bench.metrics import summarize_latencies
from vrag.bench.translit import normalize_token
from vrag.data.ingest import load_corpus
from vrag.stt import ElevenLabsSTT, SarvamSTT
from vrag.stt.base import STTProvider

DEFAULT_MANIFEST = "bench_results/stt_manifest.jsonl"
DEFAULT_REPORT = "bench_results/STT.md"


@dataclass
class ManifestRow:
    clip_id: str
    language: str  # "en" | "hi" | "hi-en" (code-mixed)
    reference_text: str
    audio_path: str = ""  # filled in by hand after recording

    def to_json(self) -> dict:
        return {
            "clip_id": self.clip_id,
            "language": self.language,
            "reference_text": self.reference_text,
            "audio_path": self.audio_path,
        }


def generate_manifest(
    corpus_dir: str = "data/corpus", n_per_lang: int = 10, seed: int = 0
) -> list[ManifestRow]:
    """Sample reference text for the English and Hindi thirds of the manifest.

    The Hinglish third is not auto-generated: MSMARCO-XI carries no
    code-mixed text, and PERSON_A.md's own example ("mujhe corporation ka
    definition batao") is hand-authored. Emit placeholder rows instead of
    fabricating Hinglish that wasn't verified to be natural.
    """
    _, queries = load_corpus(corpus_dir)
    rng = random.Random(seed)
    pool = [q for q in queries if q.query_en and q.query_hi]
    rng.shuffle(pool)

    rows: list[ManifestRow] = []
    for i, q in enumerate(pool[:n_per_lang]):
        rows.append(ManifestRow(clip_id=f"en_{i:02d}", language="en", reference_text=q.query_en))
    for i, q in enumerate(pool[n_per_lang : n_per_lang * 2]):
        rows.append(ManifestRow(clip_id=f"hi_{i:02d}", language="hi", reference_text=q.query_hi))
    for i in range(n_per_lang):
        rows.append(
            ManifestRow(
                clip_id=f"hien_{i:02d}",
                language="hi-en",
                reference_text="<FILL IN — hand-author a natural code-mixed sentence>",
            )
        )
    return rows


def load_manifest(path: str) -> list[ManifestRow]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(ManifestRow(**json.loads(line)))
    return rows


def save_manifest(rows: list[ManifestRow], path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r.to_json(), ensure_ascii=False) + "\n")


# Same keep-set as index/lexical.py's _TOKEN: plain \w excludes Devanagari
# combining marks (category Mn/Mc), so a naive "strip non-word chars off each
# end" would eat the dependent vowel sign off a word like "है" and corrupt it.
# Match against what to *keep*, not what to strip, same fix as that bug -
# except U+0964/U+0965 (danda / double danda) must stay excluded from the
# keep-set even though they fall inside ऀ-ൿ: they are sentence
# punctuation ("है।"), not letters, and this normalizer needs them stripped.
_KEEP = r"0-9A-Za-z_ऀ-ॣ०-ൿ‌‍"
_PUNCT_STRIP = re.compile(rf"^[^{_KEEP}]+|[^{_KEEP}]+$")


def _normalize_words(text: str) -> list[str]:
    """Lowercase and strip surrounding punctuation per token before WER comparison.

    Without this, a perfect transcription like "What is Hightail software?"
    scores as 4/4 wrong against a lowercased, unpunctuated reference - the
    live A2 run (Aug 2026) initially reported ~0.42 mean WER on clips a
    manual read-through showed were transcribed correctly; the gap was this
    normalization gap, not a provider accuracy problem. Case/punctuation are
    not signal for STT correctness, so both are normalized away here.
    """
    return [w for w in (_PUNCT_STRIP.sub("", t).lower() for t in text.split()) if w]


def word_error_rate(reference: str, hypothesis: str, translit: bool = False) -> float:
    """Standard WER: Levenshtein edit distance over words, normalized by reference length.

    `translit=True` additionally maps both sides through Devanagari->Latin
    romanization and a canonical reduction (see bench/translit.py). It exists
    for the code-mixed clips only, where the reference was hand-typed in Latin
    and every provider correctly answers in native mixed script - so a
    word-perfect transcription scores as almost entirely wrong. It is NOT the
    default: for the en and hi clips both sides are already in one script, and
    running a lossy reduction over them would hide real substitution errors.
    """
    ref = _normalize_words(reference)
    hyp = _normalize_words(hypothesis)
    if translit:
        ref = [normalize_token(w) for w in ref]
        hyp = [normalize_token(w) for w in hyp]
    if not ref:
        return 0.0 if not hyp else 1.0
    # DP edit distance (substitution, insertion, deletion), unit cost.
    prev = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        curr = [i] + [0] * len(hyp)
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[len(hyp)] / len(ref)


@dataclass
class ClipResult:
    clip_id: str
    provider: str
    language: str
    wer: float
    latency_ms: float
    ok: bool
    error: str = ""
    # Script-normalized WER. Equal to `wer` for single-script clips; for the
    # code-mixed ones it is the number that reflects transcription accuracy
    # rather than the Latin-vs-Devanagari gap. Both are reported, always -
    # publishing only the lower one would be choosing the flattering metric.
    wer_translit: float = 0.0
    hypothesis: str = ""


def run_provider(provider: STTProvider, rows: list[ManifestRow]) -> list[ClipResult]:
    results = []
    for row in rows:
        if not row.audio_path or not Path(row.audio_path).exists():
            results.append(
                ClipResult(row.clip_id, provider.name, row.language, wer=1.0, latency_ms=0.0,
                            ok=False, error="no audio_path on this row - manifest is a template")
            )
            continue
        audio = Path(row.audio_path).read_bytes()
        lang_code = {"en": "en-IN", "hi": "hi-IN", "hi-en": "hi-IN"}[row.language]
        t0 = time.perf_counter()
        try:
            t = provider.transcribe(audio, language=lang_code)
            latency_ms = (time.perf_counter() - t0) * 1000
            wer = word_error_rate(row.reference_text, t.text)
            wer_t = word_error_rate(row.reference_text, t.text, translit=True)
            results.append(ClipResult(row.clip_id, provider.name, row.language, wer, latency_ms,
                                      ok=True, wer_translit=wer_t, hypothesis=t.text))
        except Exception as e:  # noqa: BLE001 - report the failure per clip, keep going
            results.append(
                ClipResult(row.clip_id, provider.name, row.language, wer=1.0, latency_ms=0.0,
                            ok=False, error=f"{type(e).__name__}: {e}")
            )
    return results


def summarize(results: list[ClipResult]) -> dict:
    by_provider: dict[str, dict] = {}
    for provider in {r.provider for r in results}:
        p_results = [r for r in results if r.provider == provider]
        ok = [r for r in p_results if r.ok]
        by_lang = {}
        for lang in {r.language for r in p_results}:
            lang_ok = [r for r in ok if r.language == lang]
            by_lang[lang] = {
                "n": len(lang_ok),
                "mean_wer": sum(r.wer for r in lang_ok) / len(lang_ok) if lang_ok else None,
                "mean_wer_translit": (
                    sum(r.wer_translit for r in lang_ok) / len(lang_ok) if lang_ok else None
                ),
                "latency_ms": summarize_latencies([r.latency_ms for r in lang_ok]) if lang_ok else None,
            }
        by_provider[provider] = {
            "n_ok": len(ok),
            "n_total": len(p_results),
            "overall_latency_ms": summarize_latencies([r.latency_ms for r in ok]) if ok else None,
            "by_language": by_lang,
        }
    return by_provider


def write_report(summary: dict, results: list[ClipResult], path: str) -> None:
    lines = [
        "# STT Head-to-Head — ElevenLabs vs Sarvam",
        "",
        "Requirement #1: pick Sarvam or ElevenLabs, with evidence.",
        "Reproduce: `python -m vrag.bench.stt_eval --manifest bench_results/stt_manifest.jsonl`",
        "",
        "## Methodology caveats — read before trusting a number below",
        "",
        "- **Clips are TTS-synthesized (gTTS), not recorded human speech.** No",
        "  microphone was available where this was run. Real accents, mic",
        "  quality, and background noise are untested; this measures the",
        "  provider on clean synthetic audio, not the hardest real case.",
        "- **Read the script-normalized column for hi-en.** The reference text",
        "  was hand-authored in romanized Latin script (e.g. `\"mujhe corporation",
        "  ka definition batao\"`), but Scribe correctly returns native",
        "  mixed-script output - Hindi words in Devanagari, English words in",
        "  Latin (e.g. `\"मुझे corporation का definition बताओ।\"`). Word-for-word",
        "  that is a correct transcription; naive string WER scores it as mostly",
        "  wrong because it never transliterates across scripts. The",
        "  script-normalized column romanizes the Devanagari on both sides",
        "  first (`bench/translit.py`), so it measures transcription accuracy",
        "  rather than the script gap. Both columns are published: the raw one",
        "  is what a naive scorer sees, the normalized one is what the provider",
        "  actually got right. The normalized number is still not zero - some of",
        "  the remainder is genuine error (e.g. \"glenoid\" heard as \"Glidoid\"),",
        "  and some is a proper noun whose romanization is ambiguous.",
        "- **Sarvam is absent from this report if `SARVAM_API_KEY` was unset when",
        "  it ran** - this benchmark only scores providers with a live key",
        "  available; see the summary below for which ones actually ran.",
        "",
    ]
    failures = [r for r in results if not r.ok]
    if failures:
        lines += [
            "## Not run",
            "",
            f"{len(failures)}/{len(results)} clips had no usable result "
            "(missing audio, missing key, or a live-API error). See errors below "
            "before trusting any percentile in this report.",
            "",
        ]
    for provider, s in summary.items():
        lines.append(f"## {provider}")
        lines.append("")
        lines.append(f"{s['n_ok']}/{s['n_total']} clips succeeded.")
        lines.append("")
        lines.append("| language | n | mean WER | WER (script-normalized) | latency p50 | p70 | p100 |")
        lines.append("|---|---|---|---|---|---|---|")
        for lang, d in sorted(s["by_language"].items()):
            if d["n"] == 0:
                lines.append(f"| {lang} | 0 | — | — | — | — | — |")
                continue
            lat = d["latency_ms"]
            lines.append(
                f"| {lang} | {d['n']} | {d['mean_wer']:.3f} | {d['mean_wer_translit']:.3f} | "
                f"{lat['p50']:.0f} ms | {lat['p70']:.0f} ms | {lat['p100']:.0f} ms |"
            )
        lines.append("")
    if failures:
        lines.append("## Errors")
        lines.append("")
        for r in failures[:20]:
            lines.append(f"- `{r.clip_id}` ({r.provider}): {r.error}")
        lines.append("")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate-manifest", action="store_true")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--out", default=DEFAULT_REPORT)
    args = ap.parse_args()

    if args.generate_manifest:
        rows = generate_manifest(args.corpus)
        save_manifest(rows, args.manifest)
        print(f"wrote {len(rows)} template rows to {args.manifest}")
        print("fill in audio_path for each row (record ~5s/clip, 16kHz mono),")
        print("hand-author the 10 hi-en rows, then re-run with --manifest")
        return

    rows = load_manifest(args.manifest)
    providers: list[STTProvider] = [ElevenLabsSTT(), SarvamSTT()]
    available = [p for p in providers if p.available]
    if not available:
        print("no STT provider has an API key set (ELEVENLABS_API_KEY / SARVAM_API_KEY) —")
        print("nothing to benchmark. This is expected in a keyless environment.")
        return

    all_results: list[ClipResult] = []
    for provider in available:
        all_results += run_provider(provider, rows)

    summary = summarize(all_results)
    write_report(summary, all_results, args.out)
    print(json.dumps(summary, indent=2, default=str))
    print(f"\nreport written to {args.out}")


if __name__ == "__main__":
    main()
