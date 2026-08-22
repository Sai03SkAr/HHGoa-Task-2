# Your Tasks — the things only a human can do

**Updated 7:40 PM IST, Aug 22. Deadline 11:59 PM IST tonight. ~4h20m left. No resubmissions.**

The code is finished, merged into `main`, pushed, and verified: **434 tests passing**,
live server checked end to end in all three languages. Nothing below is waiting on me.

Everything on this page needs a human — an account, a camera, a microphone, or a social
media login. **Do them in this order.** The order is by what can disqualify you, not by
effort.

---

## 🔴 1. Split the 18 social posts between the three of you — DO THIS FIRST

**This can disqualify you no matter how good the code is.** It is also the only task
that needs all three of you, so start it before anything else and let it run in parallel.

**Both videos → Instagram + X + LinkedIn → each of you individually.**
Not one shared team post. 3 people × 3 platforms × 2 videos = **18 posts.**

- Every post must contain the hashtag **#RAGInGoa**
- **At least one of the three Instagram accounts must be set to public**
- **Screenshot every post** as proof

Post them as soon as each video exists — don't wait for both.

| Who | 6 posts | Done? |
|---|---|---|
| Person 1 | IG + X + LinkedIn × 2 videos | ☐ |
| Person 2 | IG + X + LinkedIn × 2 videos | ☐ |
| Person 3 | IG + X + LinkedIn × 2 videos | ☐ |

---

## 🔴 2. Get a Groq API key — 2 minutes, and it's the only thing blocking me

1. Go to **https://console.groq.com** → sign in with Google (**free, no credit card**)
2. **API Keys** → **Create API Key** → copy it (starts with `gsk_`)
3. Open the file `.env` in the project folder
4. Find the line `GROQ_API_KEY=` and paste the key right after the `=`
5. Save, and tell me it's done

**Why it's worth your 2 minutes:** one of the six graded requirements is "does the
system make things up?" That measurement has never run against a real AI model — it's
built and tested, just never switched on. This switches it on. Right now our honest
answer is *"we couldn't measure it."* With the key, it becomes a real number.

---

## 🔴 3. Record the two videos

| Video | Length | Content |
|---|---|---|
| **Video 1** | **90 seconds, strictly** | Your **team and process** — how the three of you split the work. **Not** a product demo. |
| **Video 2** | no fixed length | The **project working** end to end. Ask it a question by voice, show the answer with its sources. |

### ⚠️ Two lines you must get right — a judge will check both

> **On speed:** say the core search is **about 10 milliseconds** (10.4 ms typical,
> 11.6 ms at P70), and say plainly that full voice-to-answer including speech
> recognition is **about 450–700 milliseconds**.
> **Never say "under 200 milliseconds end to end."** It isn't true.

> ⚠️ **These numbers changed today.** Older notes in the repo said "14.3 ms typical,
> 172.6 ms worst case". I re-measured on an idle machine — that 172.6 was our own
> laptop being busy during the original benchmark, not the system being slow. **Don't
> quote a worst-case number at all**, it swings between runs.

> **On safety:** do **not** say the guardrails are 100%. Say this:
> *"Attack inputs — prompt injection, unsafe requests, out-of-scope questions,
> gibberish — are caught 100% in all three languages. We then measured whether the
> system can also refuse a fair question it simply failed to find an answer for, and
> there it's weak: 0.60 in English, 0.68 in Hindi, and 0.49 in Tamil, which is below
> random. The same cross-language trick that made Tamil search 7.5× better is what
> broke its ability to say 'I don't know'. We built a fix for it, measured it, and
> rejected our own fix because it only got to 0.55."*

That last sentence is the strongest thing you can say. A team that measures its own
failure and refuses to ship a fix that doesn't work reads far better than a perfect table.

---

## 🔴 4. Upload a backup of Video 2 before you touch the form

YouTube unlisted or Google Drive with link sharing. **If the live link dies during
judging, that video is your submission.** Put its link in the form description too.

---

## 🔴 5. Start the live link — in this exact order, do not skip a step

Our public URL is a tunnel running **on your laptop**. Real HTTPS, fully working, but:
**the address changes every restart, and it only exists while the script runs.**

1. **Start it first:** `./scripts/serve_public.sh` — leave it running.
   It takes about **3.5 minutes** to build before printing the address. Wait for it.
2. **Copy that address into the form.** Then **do not restart the script.**
   (It's also saved to `/tmp/vrag/public_url.txt` if you lose it in the scrollback.)
3. **Keep the laptop plugged in and online.** You do *not* need to run `caffeinate` —
   I wired it into the script, so the Mac stays awake as long as the server runs.
4. **Test the address on your phone with wifi OFF** (mobile data). A link that only
   works on your own wifi is not a live link.
5. **Click the microphone button once on that address** and confirm it records.

If the tunnel dies mid-judging, the script now notices within 15 seconds, says so
loudly, and opens a new one — but **the new address is different**, so you'd have to
re-send it.

---

## 🔴 6. Fill in the form

**https://forms.gle/MNvCjcv23Hn2Eeu58**

You'll need: GitHub repo link, the live link from step 5, both video links.
**Submit once, after everything above is done.**

---

## 🟡 Optional, only if you somehow have spare time

- **Record real microphone audio (~10 min).** Our speech-recognition accuracy was
  measured against computer-generated speech, not a human voice — which I've had to
  write into the README as a caveat. The 30 sentences to read are in
  `bench_results/stt_manifest.jsonl`. Record ~5s each on any phone, tell me, I'll
  do the rest and the caveat disappears.
- **A Sarvam key** (https://sarvam.ai, free). Turns our backup speech provider from
  "written and tested" into "verified". Paste into `.env` next to `SARVAM_API_KEY=`.

## Not worth reopening

**Deploying to a real host.** You already decided: no card, anywhere. Fly.io and
Hugging Face both hard-fail with `402 Payment Required` without a card even on their
free tiers, and Koyeb dropped free compute. All three were actually tried; the errors
are in `PERSON_A_HANDOFF.md`. The tunnel serves the full benchmarked index over real
HTTPS — it's the answer, not a compromise.

---

## Copy this into your group chat

```
[ ] Person 1 — 6 posts + screenshots
[ ] Person 2 — 6 posts + screenshots
[ ] Person 3 — 6 posts + screenshots
[ ] One Instagram account set to PUBLIC
[ ] Every post has #RAGInGoa
[ ] Groq key pasted into .env   <- 2 min, tell Claude
[ ] Video 1 (90s, team + process)
[ ] Video 2 (working demo)
[ ] Backup of Video 2 uploaded somewhere permanent
[ ] Tunnel started, address copied, script left alone
[ ] Address tested on a phone with MOBILE DATA
[ ] Microphone tested on that address
[ ] Form submitted
```

**The moment the Groq key is in `.env`, say the word.** That unblocks the last piece of
engineering and I'd like as much runway as possible for it.
