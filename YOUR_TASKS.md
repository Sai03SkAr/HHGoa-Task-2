# Your Tasks — the things only a human can do

**Written 5:45 PM IST, Aug 22. Hard deadline: 11:59 PM IST tonight. No resubmissions.**

I can write code, run benchmarks and fix docs. I **cannot** make an account, record a
video, hold a microphone, or post to Instagram. Everything on this page is blocked on
you. Do them in the order given — the order is by deadline risk, not by effort.

---

## 🔴 DO THIS FIRST — 2 minutes, unblocks the most work

### 1. Get a Groq API key

1. Go to **https://console.groq.com**
2. Sign in with Google. It is **free** and needs **no credit card**.
3. Click **API Keys** → **Create API Key**. Copy it (starts with `gsk_`).
4. Open the file `.env` in the project folder.
5. Find the line that says `GROQ_API_KEY=` and paste the key right after the `=`,
   so it reads `GROQ_API_KEY=gsk_xxxxxxxx`. Save the file.
6. Tell me it's done.

**Why this matters more than anything else you can do:** the whole "does the AI make
things up?" measurement — which is literally one of the six graded requirements — has
never run against a real AI model. It's built, it's tested, it just has never been
switched on. This key switches it on. Two minutes of your time buys the single
biggest jump in what we can honestly claim.

---

## 🔴 START THIS IN PARALLEL — it is the biggest disqualification risk

### 2. The two videos

You need **two separate videos**:

| Video | Length | Content |
|---|---|---|
| **Video 1** | **90 seconds, strictly** | Your **team and process** — how the three of you split the work, how you worked. **Not** a product demo. |
| **Video 2** | no fixed length | A **demo of the project working**, end to end. Ask it a question by voice, show the answer with its sources. |

**Two things you must say correctly in the videos.** Getting these wrong is worse than
not mentioning them, because a judge will check:

> **On speed:** say the core search is **about 10 milliseconds typical** (10.4 ms P50,
> 11.6 ms P70), and say plainly that the full voice-to-answer time including speech
> recognition is **about 450–700 milliseconds**.
> **Do NOT say "under 200 milliseconds end to end."** It isn't true.
>
> ⚠️ **These numbers changed today.** Older notes in the repo said "14.3 ms typical,
> 172.6 ms worst case". I re-measured on an idle machine and that 172.6 was a
> CPU-contention artifact, not real. If anyone already scripted the old figures,
> re-record that line. Don't quote a worst-case number at all — it swings run to run.

> **On safety:** do **not** say the safety filters are 100%. Say this instead:
> *"Attack inputs — prompt injection, unsafe requests, out-of-scope questions, gibberish
> — are caught 100% in all three languages. We then measured whether the system can
> also refuse a fair question it simply failed to find an answer for, and there it is
> weak: 0.62 in English, 0.67 in Hindi, and 0.49 in Tamil, which is below random. The
> same cross-language trick that made Tamil search 7.5× better is what broke its
> ability to say 'I don't know'."*

That second one sounds like a weakness. It isn't. It's a team that found and measured
its own failure — which reads far better to a judge than a suspiciously perfect table.

### 3. Upload a backup copy of the demo video

Upload Video 2 somewhere permanent (YouTube unlisted, Google Drive with link sharing)
**before** you fill the form. If the live link dies during judging, that video is your
submission. Put its link in the form description too.

### 4. The 18 social media posts

This is the one that can **disqualify you no matter how good the code is**.

**Both videos → Instagram + X + LinkedIn → by each of the three of you individually.**
Not one shared team post. That is **3 people × 3 platforms × 2 videos = 18 posts.**

- Every single post must include the hashtag **#RAGInGoa**
- **At least one of the three Instagram accounts must be set to public**
- **Take a screenshot of every post** as proof

Split it now: each person does their own 6 posts. Don't leave it to one person.

### 5. Fill in the submission form

**https://forms.gle/MNvCjcv23Hn2Eeu58**

You'll need: the GitHub repo link, the live link, and both video links.

⚠️ **Read task 8 below before you paste the live link.** The order matters and it is
easy to get wrong.

---

## 🟡 WORTH DOING IF YOU HAVE TIME

### 6. Record real microphone audio — about 10 minutes

Right now the speech-recognition accuracy scores were measured against **computer-generated
speech**, not a real human voice. That's a caveat I have to write into the README.
If you record real audio, the caveat goes away and the numbers become real.

The exact sentences to read are already in the file
`bench_results/stt_manifest.jsonl` — 30 short lines, 10 English, 10 Hindi, 10 mixed.
Record each one as roughly a 5-second clip. Any phone voice recorder works.
Tell me when they're recorded and I'll do the rest.

### 7. Get a Sarvam API key (optional)

**https://sarvam.ai** — free signup. We have a backup speech-recognition provider
written and tested, but it has never once made a real call. A key turns "we wrote a
fallback" into "we verified a fallback." Paste into `.env` next to `SARVAM_API_KEY=`.

---

## ⚠️ ON SUBMISSION NIGHT — the live link, in this exact order

Our public web link comes from a tunnel running **on your laptop**. It is a real,
working HTTPS address, but it has two catches you must plan around:

- **The address changes every single time the script is restarted**
- **It only exists while the script is running on the laptop**

So, in this order, and do not skip a step:

1. **Start it first.** Run `./scripts/serve_public.sh` and leave it running.
   It takes about **2.5 minutes** to build before it prints the address. Wait.
2. **Copy that address into the form.** Then **do not restart the script.**
   The address is also saved to `/tmp/vrag/public_url.txt` if you lose it in the
   scrollback.
3. **Keep the laptop plugged in and online.** You no longer need to run
   `caffeinate` yourself — I've wired it into the script, so the Mac stays awake
   for exactly as long as the server is running.
4. **Test the address on your phone using mobile data** (turn wifi OFF). Not just on
   the laptop — a link that only works on your own wifi is not a live link.
5. **Click the microphone button once on that address** and confirm it records. The
   mic needs a secure HTTPS address to work at all; the tunnel gives us one, but
   confirm it rather than assuming.

**If the tunnel dies while you're being judged**, the script now notices within 15
seconds, says so loudly, and automatically opens a new one. Be aware the new address
is **different** — a restart cannot bring the old link back, so if that happens you
will need to re-send the new address.

### About the "just deploy it properly" option

You already decided: **no card, anywhere.** I'm not reopening that — I'm only
recording what it costs, so nobody wastes time tonight rediscovering it.

Fly.io and Hugging Face Spaces both hard-fail with a `402 Payment Required` without a
card on file, even to stay inside their free tiers. Koyeb dropped its free compute
tier, and at 512 MB could never have run this anyway (the speech model alone is
795 MB). All three were actually tried and the errors are recorded in
`PERSON_A_HANDOFF.md`. The `Dockerfile` and `fly.toml` are written and ready if that
constraint ever changes.

**So the tunnel is the answer, not a compromise** — it serves the full benchmarked
index over real HTTPS. It just has to be running when someone looks.

---

## Quick checklist

Copy this into your group chat:

- [ ] Groq key pasted into `.env` ← **do this first, 2 minutes**
- [ ] Video 1 recorded (90 s, team + process)
- [ ] Video 2 recorded (working demo)
- [ ] Backup copy of Video 2 uploaded somewhere permanent
- [ ] Person 1 — 6 posts done + screenshots
- [ ] Person 2 — 6 posts done + screenshots
- [ ] Person 3 — 6 posts done + screenshots
- [ ] At least one Instagram account set to public
- [ ] Every post has **#RAGInGoa**
- [ ] Tunnel started, address copied, script left alone
- [ ] Address tested on a phone with **mobile data**
- [ ] Microphone tested on that address
- [ ] Form submitted

---

**Anything on this page you'd rather I take a shot at, tell me and I will.** And the
moment the Groq key is in `.env`, say the word — that one unblocks about four hours of
work on my side and I'd like to start it as early as possible.
