# STT Head-to-Head — ElevenLabs vs Sarvam

Requirement #1: pick Sarvam or ElevenLabs, with evidence.
Reproduce: `python -m vrag.bench.stt_eval --manifest bench_results/stt_manifest.jsonl`

> **The hi-en row below is stale.** It predates the transliteration
> normalizer (`src/vrag/bench/translit.py`), so it is raw string WER across a
> script boundary and overstates the error - that was always documented, and is
> now fixed rather than only disclosed. Re-running this benchmark with
> `ELEVENLABS_API_KEY` set republishes the table with a second
> script-normalized column. Measured effect of the normalizer on the same 30
> clips, using Groq whisper-large-v3 hypotheses (a different provider - see
> `bench_results/translit_validation.json`): hi-en mean WER **0.885 -> 0.299**,
> with two clips going to exactly 0.000, while the English clips are unchanged.

## Methodology caveats — read before trusting a number below

- **Clips are TTS-synthesized (gTTS), not recorded human speech.** No
  microphone was available where this was run. Real accents, mic
  quality, and background noise are untested; this measures the
  provider on clean synthetic audio, not the hardest real case.
- **hi-en (code-mixed) WER overstates real error.** The reference text
  was hand-authored in romanized Latin script (e.g. `"mujhe corporation
  ka definition batao"`), but Scribe correctly returns native
  mixed-script output - Hindi words in Devanagari, English words in
  Latin (e.g. `"मुझे corporation का definition बताओ।"`). Word-for-word
  that is a correct transcription; naive string WER scores it as mostly
  wrong because it never transliterates across scripts. Read the actual
  transcripts before trusting the hi-en number - a genuine per-clip
  error (e.g. "glenoid" heard as "Glidoid") is a small fraction of it.
- **Sarvam is absent from this report if `SARVAM_API_KEY` was unset when
  it ran** - this benchmark only scores providers with a live key
  available; see the summary below for which ones actually ran.

## elevenlabs

30/30 clips succeeded.

| language | n | mean WER | latency p50 | p70 | p100 |
|---|---|---|---|---|---|
| en | 10 | 0.034 | 1235 ms | 1403 ms | 1980 ms |
| hi | 10 | 0.245 | 1065 ms | 1283 ms | 1468 ms |
| hi-en | 10 | 0.587 | 1099 ms | 1114 ms | 1470 ms |
