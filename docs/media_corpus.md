# Training set v4: Trump's words from recordings

Code: `src/slf/media/`, `scripts/run_media_pipeline.sh`. Run: `notebooks/07_media_corpus.ipynb` (Colab),
with transcription optionally on Kaggle in `notebooks/08_kaggle_asr.ipynb`.
Status, 25 December 2026: built and tested on CPU with synthetic data. **Nothing has been downloaded or transcribed yet.**

## Why

The v3 training set holds about 12M words of Trump, but its spoken documents are nearly all GPO
transcripts from his two terms and TRUMP-CHRONOS rallies. Unscripted long-form speech is thin:

| Genre in v2 train | Documents |
|---|---:|
| INTERVIEW | 64 |
| DEBATE | 2 |
| PRESS_CONF | 148 |

Between January 2021 and January 2025 the corpus has rallies only: no interviews, podcasts,
radio call-ins or out-of-office speeches. That is the period just before the evaluation windows.

## Sources, in the agreed order

| Tier | What | Rights | Main use |
|---|---|---|---|
| 1 | White House YouTube (second term; first-term archive channel) | US government work, public domain | Calibration against GPO transcripts; events GPO has not published yet (it runs about two months late) |
| 2 | Full event streams (RSBN), his own channel (Agenda47, 2011-2013 video blog) | Copyrighted, research use | 2021-2024 speeches outside rallies |
| 2 | 26 podcasts and radio shows through their public RSS feeds (Rogan, Theo Von, Full Send, Flagrant, All-In, Hannity, Levin, Hewitt, John Fredericks, Howie Carr, ...) | Copyrighted, research use | Long-form interviews and phone-ins |
| 2-3 | 25 search seeds (debates 2015-2024, town halls, Meet the Press, X Spaces with Musk, trial testimony, Fox & Friends 2013-2014, Stern, Larry King, Oprah 1988) | Copyrighted, research use | Single appearances; **every hit is reviewed by a person before download** |
| - | APP debates category (human transcripts) | As the existing APP data | The 2015-2016, 2016, 2020 and 2024 debates the person filter missed |

Additions beyond the original plan: podcast RSS feeds (the publisher's own distribution, so less
YouTube), radio call-ins, debates from APP, court testimony, the GPO calibration, a held-out set of
transcribed interviews, and a separate pre-2015 arm.

### Not used

- **Roll Call Factbase, in any form.** Its robots.txt blocks AI-training crawlers (GPTBot, ClaudeBot,
  CCBot and others) from the whole site, and its transcript listing loads only through a search path
  that robots.txt disallows for every crawler. The gated Hugging Face copy
  (`arianpasquali/rollcall-factbase-trump-discourses`, CC-BY-NC) was uploaded by a third party, not
  Roll Call. The old Factbase loader in `clean_dedup.py` stays unused.
- **Untimed instruction datasets** on Hugging Face (`pookie3000/*`): question/answer pairs with no
  dates or sources, so neither leakage nor speaker can be checked.
- **Books** (ghost-written, not his speech).

### Rules for the data

- Audio, transcripts and voice embeddings stay on Drive. Nothing from them is committed to this
  repository; a released dataset would list recording URLs and the code, not text.
- YouTube downloads are against YouTube's terms of service unless YouTube offers a download button.
  Podcast feeds and government footage do not have that problem, which is why they come first.
- If a site asks for a bot check or rate-limits, that source stops for the run. It is not retried
  through other addresses, proxies or cookies.

## Pipeline

```
discover  ->  download  ->  asr (GPU)  ->  assemble  ->  build_v4  ->  4B pilots
```

1. **`slf.media.discover`** lists each source and keeps items whose title and length pass
   `catalog.title_reason`: titles about impressions, parodies, AI voices, reactions, compilations or
   other family members are dropped, and so are podcast episodes *about* him rather than *with* him.
   Search hits go to `review.csv` with `approved` empty.
2. **`slf.media.download`** saves 16 kHz mono Opus at 32 kbps (about 14 MB per hour): tier 1 first,
   newest first.
3. **`slf.media.asr`** runs faster-whisper `large-v3` (batched, word times, VAD) and pyannote
   `speaker-diarization-3.1`, which also returns one voice embedding per speaker. Shards by media id,
   so two GPUs run two processes.
4. **`slf.media.assemble`**:
   - **Calibration.** Government recordings whose words match a GPO transcript already in the corpus
     (within 3 days, half the 5-grams shared) are split in two by id. Half A gives the reference
     voice: the diarized speakers who say the transcript's TRUMP words. Half B picks the threshold:
     the lowest cosine `tau` at which pooled word precision is at least 0.99. The script stops if
     held-out precision is below 0.99.
   - **Attribution.** Speakers at or above `tau` are Trump. A speaker just below `tau` with a minute
     of speech makes the recording *ambiguous*, and it is dropped. Words where he overlaps someone,
     words in segments Whisper was unsure of, and words with no speaker nearby are dropped.
     Everything else keeps its OTHER turns as unsupervised context, as the APP interviews do.
   - **Cleanup** (`textnorm`): fillers, bracketed noises, "thanks for watching", and decoding loops
     (a 2-word unit repeated more than 4 times, 1 word more than 6). `style_stats` compares the
     result with GPO text on the calibration pairs.
   - **Gates.** At least 300 Trump words, no more than 35% of words dropped, mean log-probability
     above -0.8, and an interview with only one voice is dropped (host and guest merged).
5. **`slf.media.build_v4`**:
   - **Duplicates.** One event uploaded twice, or a clip inside a full stream, keeps the
     public-domain copy, then the podcast feed, then the one with more of his words. An event the
     corpus already has in a human transcript is dropped (human text wins).
   - **Leakage guard.** Training recordings are all published before the validation window opens,
     so they cannot contain held-out speech. A last check against validation and prospective text
     (8-grams, 60%) still runs and is counted in the report.
   - **Outputs.** Validation and prospective files are not touched. Recordings from those windows
     go to `eval_extra_v4.jsonl`.

### Dates

A recording is often published after it was made, and the posts header must hold only earlier
posts. The header date is therefore a lower bound on the event date:

| Recording | Header date |
|---|---|
| Live stream | Its start, US Eastern date |
| Official upload | One day before publication |
| Podcast, TV, radio | A date in the title or description up to 60 days before publication, else 14 days before publication |
| APP transcript | The transcript's date |

The split comes from the publication time. A document whose header date and publication fall in
different splits is dropped.

## Decision rule (fixed before any run)

The 4B pilots use 20% of documents, drawn with the v3 pilot rule, so the `v3_clean` arm is the same
set as before and its adapter is reused. Arms: `v3_clean`, `v4`, `v4_pre2015`.
`compare_arms --rule media` picks `v4` only if its mean gain over `v3_clean` is positive on both
validation and prospective speeches. `v4_pre2015` replaces `v4` only if it beats `v4` on both.
The extra interview set is reported but does not decide, because only the media arms have seen
that genre in quantity.

## Cost

These are rough figures. The script measures throughput on 3 recordings and stops before the rest
if the projection exceeds `MAX_ASR_CU` (default 60).

| Step | Estimate |
|---|---|
| Discovery and download | Hours of wall time on a home connection; no GPU |
| ASR + diarization, 500 h of audio | 30-60x realtime on an L4: about 10-20 L4 hours, 25-50 Colab units. On Kaggle's free T4s, about a week of the weekly quota with two shards |
| 4B pilots | Two runs on the 20% subsets, a few Colab units each, plus scoring |

## First Kaggle run, 25 December 2026

- Discovery kept 3,911 podcast and radio episodes (4,437 hours): daily talk shows put "Trump" in many titles
  because they talk about him. Podcast and radio titles must now also show that he is on (`catalog.WITH_HIM`:
  his name as a title segment, "joins", "calls in", "interview with", ...). `discover --refilter` applies a rule
  change to an existing list without listing the feeds again.
- Downloads went newest first and spent the 150-hour budget on November-December 2026 episodes, which can only
  enter the extra evaluation set. Work is now ordered tier, then training period, then newest
  (`download.priority_key`), and `download --splits train` restricts it.
- Transcription failed at once: pyannote.audio 4.2 fetches files from the gated
  `pyannote/speaker-diarization-community-1` repo. `asr` now loads that model on pyannote 4.
- `asr` transcribes only recordings that are still approved.

## Transcribing on Kaggle

`notebooks/08_kaggle_asr.ipynb` runs only step 3 (asr), one process per T4. It costs no Colab units.

- **Audio in.** Either upload `data/media` (with `audio/`) from home as a private Kaggle dataset, or let the
  notebook fetch the podcast feeds itself. YouTube usually refuses Kaggle's addresses, and is then skipped.
- **Time limit.** Sessions stop at 12 hours, so `asr --deadline-minutes 660` starts no new file after 11 hours.
  The next run takes the previous output as an input and skips what is done. Kaggle's weekly GPU quota
  (30 hours when last checked; it changes) is the real limit.
- **Out.** `media_for_drive.tar` (candidates, downloads log, transcripts; no audio) goes into `data/media` on
  Drive. Then notebook 07 Part A runs with `SKIP_ASR=1` (CPU is enough), and Part B on a Colab L4.
- **Why the pilots stay on Colab.** T4s have no bf16, so the 4B pilots would need fp16 or 4-bit. Arms
  trained that way could not be compared fairly with the bf16 `v3_clean` adapter, which is reused.
- **Speed.** Unmeasured. My guess is 10-25x realtime per T4 with diarization, so 250-600 hours of audio per
  session on two GPUs. The shard logs report the real figure.

## What Miko has to do

1. On Hugging Face, accept the terms of `pyannote/speaker-diarization-community-1` (pyannote.audio 4),
   `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`, and add a read token to Colab or
   Kaggle Secrets as `HF_TOKEN`.
2. Run discovery and download on his own computer (commands in notebook 07). Then mark the search
   hits in `review.csv` and run `discover --apply-review` and `download` again.
3. Run notebook 07, Part A, then Part B. Or transcribe on Kaggle with notebook 08 first, then run Part A
   with `SKIP_ASR=1`.

To add recordings later: run discover and download again, delete `media_docs.jsonl` and
`pilot_v4/`, and rerun.

## Known gaps

- Channel handles and podcast names were not checked from this workspace, which cannot reach
  YouTube or Apple. `discovery_report.json` lists every source that did not resolve.
- The voice threshold is calibrated on government footage (podcasts sound different). The precision
  check covers press gaggles with many reporters, but not phone interviews. The one-voice gate and
  the ambiguous band are the defence there. A hand check of 20 random podcast documents before the
  9B or 27B run would be worth the hour.
- Whisper's text style differs from GPO's. The calibration report gives the size of the difference.
