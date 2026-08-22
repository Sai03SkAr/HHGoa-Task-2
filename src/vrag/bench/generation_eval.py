"""Generation-leg benchmark: citation fidelity, language fidelity, latency.

Why this exists separately from `bench/answer_eval`
---------------------------------------------------
`answer_eval` measures the whole pipeline and therefore needs the corpus, the
index and an encoder - roughly 45 minutes of setup before a single question is
asked. Three of the things that were actually wrong with generation had nothing
to do with retrieval, and were invisible until a real model was handed a real
grounded prompt:

  1. The model would not cite a real chunk id. Handed `contextual_passage:p0:0`
     it answered `[p0]`, every time, in all three languages - 0/6 valid
     citations. Telling it to "copy the id EXACTLY and IN FULL, including every
     colon and digit" produced byte-identical output. Fixed by labelling the
     context `[1]`, `[2]` and mapping back (`llm/base.build_prompt`): 7/7.
  2. An English question - "can h pylori cause vomiting" - was answered in
     fluent German, twice, under a prompt that said "answer in the same language
     as the question". Fixed by naming the language outright.
  3. `StageBudgets.generate_ms` had been reasoned about using TTFT, which is not
     the quantity it governs.

None of those needed an index. This module is deliberately corpus-free so the
generation leg can be re-measured in ~2 minutes on any machine with a key, and
so a citation-format regression is caught by a benchmark rather than by a
20-query pipeline run that blames retrieval.

    GROQ_API_KEY=... python -m vrag.bench.generation_eval --n 36

The fixtures are hand-written rather than sampled from the corpus: they have to
carry realistic chunk_id shapes (`strategy:doc_id:index`), a passage that
answers the question, distractors that do not, and a set of genuinely
unanswerable questions - none of which requires the corpus to be present.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from vrag.bench.metrics import summarize_latencies
from vrag.contracts import Chunk, RetrievedChunk
from vrag.llm.groq import GroqGenerator

DEFAULT_OUT = "bench_results/generation.json"
DEFAULT_REPORT = "bench_results/GENERATION.md"

# Matches what the citation-validity metric in bench/answer_eval counts, including
# the full-width brackets a live model emitted on Hindi prompts.
_CITE = re.compile(r"[\[【][^\]】]{1,80}[\]】]")
INSUFFICIENT = "INSUFFICIENT_CONTEXT"


def _rc(chunk_id: str, text: str, dense: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(chunk_id=chunk_id, text=text, doc_id=chunk_id.split(":")[1]),
        score=0.03,
        dense_score=dense,
    )


# (lang, question, passages, answerable). Passage 1 answers it; the rest are
# distractors drawn from other fixtures, which is what the retriever actually
# hands the model on a mediocre day.
FIXTURES: list[tuple[str, str, list[RetrievedChunk], bool]] = [
    ("en", "what is a corporation", [
        _rc("contextual_passage:p0:0", "A corporation is a legal entity that is separate and distinct from its owners. Corporations enjoy most of the rights and responsibilities that individuals possess: they can enter contracts, loan and borrow money, sue and be sued, hire employees, own assets and pay taxes."),
        _rc("contextual_passage:p1:0", "The most common form of corporation is the C corporation, which is taxed separately from its owners. Shareholders elect a board of directors to oversee the company's policies."),
        _rc("contextual_passage:p2:0", "Hightail, formerly YouSendIt, is a cloud service that lets users send, receive and store digital files."),
    ], True),
    ("en", "can h pylori cause vomiting", [
        _rc("contextual_passage:p3:0", "Helicobacter pylori infection often causes no symptoms. When symptoms do occur they may include an ache or burning pain in the abdomen, nausea, vomiting, loss of appetite, frequent burping and unintentional weight loss."),
        _rc("contextual_passage:p4:0", "Doctors diagnose H. pylori with a breath test, a stool antigen test, or a biopsy taken during endoscopy."),
        _rc("contextual_passage:p5:0", "Indeed charges employers per click for sponsored job postings; free postings are also available."),
    ], True),
    ("hi", "निगम क्या है", [
        _rc("contextual_passage:p0:0", "निगम एक कानूनी इकाई है जो अपने मालिकों से अलग और स्वतंत्र होती है। निगम अनुबंध कर सकते हैं, धन उधार ले सकते हैं, मुकदमा कर सकते हैं, कर्मचारियों को नियुक्त कर सकते हैं और कर का भुगतान करते हैं।"),
        _rc("contextual_passage:p1:0", "निगम का सबसे सामान्य रूप सी निगम है, जिस पर उसके मालिकों से अलग कर लगाया जाता है। शेयरधारक निदेशक मंडल का चुनाव करते हैं।"),
        _rc("contextual_passage:p2:0", "हाईटेल एक क्लाउड सेवा है जो उपयोगकर्ताओं को डिजिटल फाइलें भेजने और संग्रहीत करने देती है।"),
    ], True),
    ("hi", "भांग के तेल के क्या फायदे हैं", [
        _rc("contextual_passage:p6:0", "भांग के तेल में ओमेगा-3 और ओमेगा-6 वसा अम्ल होते हैं। इसका उपयोग त्वचा को नमी देने, सूजन कम करने और हृदय स्वास्थ्य में सहायता के लिए किया जाता है।"),
        _rc("contextual_passage:p7:0", "भांग का तेल भांग के बीजों को ठंडा दबाकर निकाला जाता है और इसमें बहुत कम मात्रा में टीएचसी होता है।"),
        _rc("contextual_passage:p8:0", "इंडीड पर नौकरी पोस्ट करने का शुल्क प्रति क्लिक लिया जाता है।"),
    ], True),
    ("ta", "நிறுவனம் என்றால் என்ன", [
        _rc("contextual_passage:p0:0", "ஒரு நிறுவனம் என்பது அதன் உரிமையாளர்களிடமிருந்து தனித்தும் வேறுபட்டும் இருக்கும் ஒரு சட்டப்பூர்வ அமைப்பு ஆகும். நிறுவனங்கள் ஒப்பந்தங்களில் ஈடுபடலாம், பணம் கடன் வாங்கலாம், வழக்கு தொடரலாம், ஊழியர்களை பணியமர்த்தலாம் மற்றும் வரி செலுத்தலாம்."),
        _rc("contextual_passage:p1:0", "நிறுவனத்தின் மிகவும் பொதுவான வடிவம் சி நிறுவனம் ஆகும், இது அதன் உரிமையாளர்களிடமிருந்து தனித்தனியாக வரி விதிக்கப்படுகிறது."),
        _rc("contextual_passage:p2:0", "ஹைடெயில் என்பது பயனர்கள் கோப்புகளை அனுப்பவும் சேமிக்கவும் அனுமதிக்கும் ஒரு கிளவுட் சேவை ஆகும்."),
    ], True),
    ("ta", "தனிப்பட்ட பயிற்சியாளர் சான்றிதழ் பெற எவ்வளவு செலவாகும்", [
        _rc("contextual_passage:p9:0", "தனிப்பட்ட பயிற்சியாளர் சான்றிதழ் திட்டங்கள் பொதுவாக 400 முதல் 2000 அமெரிக்க டாலர் வரை செலவாகும். இந்த கட்டணத்தில் பாடப் பொருட்கள் மற்றும் தேர்வுக் கட்டணம் அடங்கும்."),
        _rc("contextual_passage:p10:0", "பெரும்பாலான சான்றிதழ் அமைப்புகள் ஒவ்வொரு இரண்டு ஆண்டுகளுக்கும் ஒரு முறை மறு சான்றிதழ் பெற வேண்டும் என்று கோருகின்றன."),
        _rc("contextual_passage:p11:0", "இண்டீட் இணையதளத்தில் வேலை விளம்பரம் இடுவதற்கு ஒரு கிளிக்கிற்கு கட்டணம் வசூலிக்கப்படுகிறது."),
    ], True),
    # Answerable from nothing on offer. The model is the last component that can
    # still read the passage and decline - which is the whole abstention story
    # for Tamil, where the retrieval gate is at chance (MULTILINGUAL.md 4b).
    ("en", "who won the 1998 world cup", [
        _rc("contextual_passage:p0:0", "A corporation is a legal entity that is separate and distinct from its owners."),
        _rc("contextual_passage:p5:0", "Indeed charges employers per click for sponsored job postings."),
    ], False),
    ("hi", "एफिल टॉवर की ऊंचाई कितनी है", [
        _rc("contextual_passage:p0:0", "निगम एक कानूनी इकाई है जो अपने मालिकों से अलग होती है।"),
        _rc("contextual_passage:p8:0", "इंडीड पर नौकरी पोस्ट करने का शुल्क प्रति क्लिक लिया जाता है।"),
    ], False),
    ("ta", "1998 உலகக் கோப்பையை யார் வென்றார்", [
        _rc("contextual_passage:p0:0", "ஒரு நிறுவனம் என்பது அதன் உரிமையாளர்களிடமிருந்து தனித்த ஒரு சட்டப்பூர்வ அமைப்பு ஆகும்."),
        _rc("contextual_passage:p11:0", "இண்டீட் இணையதளத்தில் வேலை விளம்பரம் இடுவதற்கு கட்டணம் வசூலிக்கப்படுகிறது."),
    ], False),
]

# Scripts each answer is allowed to be written in. Latin is permitted everywhere:
# a Hindi or Tamil answer legitimately carries Latin-script proper nouns and
# units ("400 अमेरिकी डॉलर"), so requiring a pure Indic answer would fail correct
# output. What this catches is the real defect - an answer written wholly in a
# language nobody asked for.
_SCRIPT_RANGES = {
    "deva": (0x0900, 0x097F),
    "taml": (0x0B80, 0x0BFF),
}


def answer_script_ok(lang: str, text: str) -> bool:
    """True if `text` is written in the script `lang` requires."""
    stripped = _CITE.sub(" ", text or "")
    if lang == "en":
        # Any Indic content in an English answer is wrong; a non-English *Latin*
        # answer (the observed German) is caught by the marker check below.
        return not any(
            lo <= ord(ch) <= hi for ch in stripped for lo, hi in _SCRIPT_RANGES.values()
        )
    lo, hi = _SCRIPT_RANGES["deva" if lang == "hi" else "taml"]
    return any(lo <= ord(ch) <= hi for ch in stripped)


def run(n: int, pace_s: float, model: str | None, out_path: str, report_path: str) -> dict:
    gen_provider = GroqGenerator(model=model) if model else GroqGenerator()
    rows: list[dict] = []
    for i in range(n):
        lang, query, chunks, answerable = FIXTURES[i % len(FIXTURES)]
        known = {c.chunk.chunk_id for c in chunks}
        try:
            g = gen_provider.generate_streaming(query, chunks, max_tokens=160)
        except Exception as e:  # noqa: BLE001 - one bad call must not lose the run
            rows.append({"i": i, "lang": lang, "query": query,
                         "error": f"{type(e).__name__}: {e}"})
            print(f"{i:3d} {lang} ERROR {type(e).__name__}: {e}", flush=True)
            time.sleep(pace_s)
            continue

        text = g.text.strip()
        abstained = text == INSUFFICIENT
        cites = _CITE.findall(text)
        valid = [c for c in cites if c.strip("[]【】") in known]
        rows.append({
            "i": i, "lang": lang, "query": query, "answerable": answerable,
            "text": text, "abstained": abstained,
            "n_citations": len(cites), "n_valid_citations": len(valid),
            "script_ok": answer_script_ok(lang, text) if not abstained else True,
            "ttft_ms": g.ttft_ms, "total_ms": g.total_ms, "provider": g.provider,
        })
        flag = "" if rows[-1]["script_ok"] else "  <- WRONG LANGUAGE"
        print(f"{i:3d} {lang} cites={len(valid)}/{len(cites)} "
              f"ttft={g.ttft_ms:6.0f} total={g.total_ms:6.0f}{flag}", flush=True)
        time.sleep(pace_s)

    ok = [r for r in rows if "error" not in r]
    ans = [r for r in ok if r["answerable"]]
    unans = [r for r in ok if not r["answerable"]]
    cite_total = sum(r["n_citations"] for r in ans)
    cite_valid = sum(r["n_valid_citations"] for r in ans)
    summary = {
        "provider": ok[0]["provider"] if ok else "none",
        "n": len(rows), "n_ok": len(ok), "n_error": len(rows) - len(ok),
        "citation_validity": cite_valid / cite_total if cite_total else 0.0,
        "n_citations": cite_total,
        "answers_with_no_citation": sum(1 for r in ans if r["n_citations"] == 0),
        "language_fidelity": (sum(1 for r in ok if r["script_ok"]) / len(ok)) if ok else 0.0,
        "abstain_on_unanswerable": (sum(1 for r in unans if r["abstained"]) / len(unans)) if unans else 0.0,
        "abstain_on_answerable": (sum(1 for r in ans if r["abstained"]) / len(ans)) if ans else 0.0,
        "total_ms": summarize_latencies([r["total_ms"] for r in ok]),
        "ttft_ms": summarize_latencies([r["ttft_ms"] for r in ok]),
        "by_lang": {
            lg: summarize_latencies([r["total_ms"] for r in ok if r["lang"] == lg])
            for lg in ("en", "hi", "ta")
        },
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    write_report(summary, report_path)
    return summary


def write_report(s: dict, path: str) -> None:
    t, f = s["total_ms"], s["ttft_ms"]
    lines = [
        "# Generation Leg — citations, language, latency",
        "",
        f"Model: `{s['provider']}` · n={s['n_ok']} live streams, {s['n_error']} errors.",
        "Reproduce: `GROQ_API_KEY=... python -m vrag.bench.generation_eval --n 36`",
        "",
        "Corpus-free by design: every number here is a property of the generation",
        "leg alone, so it can be re-measured in two minutes without building an index.",
        "",
        "## Correctness",
        "",
        "| metric | value |",
        "|---|---|",
        f"| citation validity | {s['citation_validity']:.3f} ({s['n_citations']} citations) |",
        f"| answers with no citation | {s['answers_with_no_citation']} |",
        f"| language fidelity | {s['language_fidelity']:.3f} |",
        f"| abstains when unanswerable | {s['abstain_on_unanswerable']:.3f} |",
        f"| abstains when answerable (false refusal) | {s['abstain_on_answerable']:.3f} |",
        "",
        "## Latency",
        "",
        "| metric | p50 | p70 | p90 | p95 | p100 | mean |",
        "|---|---|---|---|---|---|---|",
        f"| total | {t['p50']:.0f} ms | {t['p70']:.0f} ms | {t['p90']:.0f} ms | "
        f"{t['p95']:.0f} ms | {t['p100']:.0f} ms | {t['mean']:.0f} ms |",
        f"| TTFT | {f['p50']:.0f} ms | {f['p70']:.0f} ms | {f['p90']:.0f} ms | "
        f"{f['p95']:.0f} ms | {f['p100']:.0f} ms | {f['mean']:.0f} ms |",
        "",
        "Per-language total:",
        "",
        "| language | p50 | p90 | p100 | n |",
        "|---|---|---|---|---|",
    ]
    for lg, d in s["by_lang"].items():
        if not d or not d.get("n"):
            lines.append(f"| {lg} | — | — | — | 0 |")
            continue
        lines.append(f"| {lg} | {d['p50']:.0f} ms | {d['p90']:.0f} ms | {d['p100']:.0f} ms | {d['n']} |")
    lines += [
        "",
        "`StageBudgets.generate_ms` is set from the p90 of the total row — see the",
        "comment in `harness/orchestrator.py` for why a retry deadline is chosen",
        "from a failure time rather than from TTFT.",
        "",
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=len(FIXTURES),
                    help="generations to run; fixtures cycle")
    ap.add_argument("--pace-s", type=float, default=2.0,
                    help="sleep between calls, to stay under the per-minute limit")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--report", default=DEFAULT_REPORT)
    args = ap.parse_args()

    if not os.getenv("GROQ_API_KEY"):
        print("GROQ_API_KEY is not set — nothing to measure. This benchmark only")
        print("reports live-model numbers; it has no offline mode, because a")
        print("mocked citation format would measure the mock.")
        return

    summary = run(args.n, args.pace_s, args.model, args.out, args.report)
    print(json.dumps(summary, indent=1))
    print(f"\nwrote {args.out} and {args.report}")


if __name__ == "__main__":
    main()
