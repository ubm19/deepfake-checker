# Instructions for coding agents (Claude, Codex, Cursor, etc.)

This repo is a beginner's project: a Gradio app that checks whether a short video is an AI fake
and answers in Hebrew with a traffic light (red / yellow / green). The owner is learning to code,
so keep changes small, readable and well commented.

## Architecture

- `checker/fetch.py` downloads a video from a link with yt-dlp (raises FetchError with a Hebrew message).
- `checker/tiktok_label.py` wraps yt-dlp's TikTok parser so the post keeps TikTok's own AI label
  (aigcLabelType etc.); `check_source.py` treats it like an #ai hashtag. Alone: yellow. Together with
  a fingerprint hint: red (`judge.py`, the label+length rule; 0 of 59 real videos had the label).
- `checker/preprocess.py` turns a video into `Media` (keyframes + 16 kHz mono wav) with ffmpeg.
- Five check modules, each exposing `check(media: Media) -> CheckResult`:
  `check_signature.py`, `check_source.py`, `check_image.py`, `check_audio.py`, `check_content.py`.
- `check_source.py` also reads the file's metadata (`metadata_hints`: writer program, device, resolution,
  fps, bitrate, re-encoded or not, a WhatsApp-like guess) into `details["file_meta"]`, with at most one
  Hebrew reason added last, so the first reason (the one the judge shows) never changes. It never gives
  a score: metadata is easy to fake. When the post has an AI label, the reason behind the score is also in
  `details["score_reason"]`, because for an old post `reasons[0]` is the date; the judge shows
  `score_reason` when a check has one (task 41).
- `checker/judge.py` `decide(results) -> Verdict` maps scores to a color. The actions say plainly that
  detectors err both ways; a "no evidence" yellow ends with `NO_EVIDENCE_ACTION` (the "liar's dividend":
  calling a real video "AI" is also a claim that needs proof).
- `checker/report.py` renders the Hebrew report. `checker/pipeline.py` runs everything.
  Light checks run in parallel; the CPU-heavy ones (`pipeline.HEAVY`: local models, Whisper, OCR) run
  one at a time behind a lock, because together they only slow each other down (task 6: median 36.5 ->
  29.2 s on 60 videos). Every check gets `details["run_seconds"]`; `run_tests.py` prints a speed table.
- `app.py` is the Gradio UI (also the Hugging Face Space entry point).
- `checker/gallery.py`: `pipeline.analyze(..., frames_dir=...)` copies the keyframes there before
  `cleanup`, so `app.py` can show them in a gallery for reverse image search. Old copies are deleted
  at the start of the next run.
- `checker/detectors/` holds local open-source AI detectors (no external service, no quota). Each module
  has the same interface: `NAME`, `REPO`, `REVISION` (pinned commit), `LICENSE`, `REQUIRES`,
  `score(images) -> list[float]`. Register new ones in `checker/detectors/__init__.py`.
  `checker/check_local.py` `make_check(name)` turns a detector into a regular check.
- Experimental checks (`pipeline.EXPERIMENTAL`) run only when `EXPERIMENTAL_CHECKS` asks for them
  (`run_tests.py` does). Their results are measured, but the judge never sees them until they are
  calibrated with numbers (rule 3). Today: `watermark` is regular: alone it gives yellow, and red
  only together with another detector, the brain or Sightengine (`judge.WATERMARK`); `fingerprint` is regular and can only make a
  video yellow (`judge.FINGERPRINT`), never red; `motion`, `color` and `voice` are regular but give no
  score themselves (the brain needs their numbers); the brain (`pipeline.AFTER`) is regular: alone
  it can only make a video yellow (`judge.BRAIN` = 0.8), red only next to a visible watermark. `smaug` (moved out of the judge in
  December 2026: the brain caught more fakes in the clean rounds 5-6, 11 of 18 vs 6 of 18, without a
  900 MB model), `detectra`, `tropa`, `voiceguard` and `noise` are experimental. The app does not
  install torch: `requirements.txt` has no Smaug packages; the benchmark and the Colab notebook also
  install `requirements-smaug.txt` to keep comparing Smaug with the brain (`tests/test_requirements.py`).
- `check_fingerprint.py` (regular, no model): hints from the file itself (ffprobe): an exact
  generator length (4, 5, 6, 8, 10, 12, 15 s), exactly 24 fps (not 23.976, the TV/film rate that real
  clips use too), an AI tool name in the tags. No hint = None. The brain's few false "suspicious" scores
  on real videos come from these hints (news clips trimmed to 8 s, broadcast footage at 23.976).
  Validated on new videos before it reached the judge (9 of 20 fakes, 0 of 26 real); on test set 3
  it also flagged 3 of 18 real videos (news clips trimmed to 8 or 10 s), so it stays yellow-only.
  Test set 4: 12 of 15 fakes, 0 of 17 real; round 5: 3 of 8 fakes, 0 of 12 real. The red rule (TikTok
  label + length) over all eight test rounds: 24 of 128 fakes red, 0 of 154 real videos red.
  Round 7 added 20 real Hebrew clips from official Israeli news accounts: 2 of them got a length hint
  (6.03 s and 14.93 s), so trimmed news clips remain the fingerprint's known weak spot.
  A candidate hint is measured but not used yet: `grid_aspect` (aspect ratio 20:11 as in 704x1280,
  the generators' 64-pixel grid, instead of a camera's 16:9). Rounds 1-7: 17 of 99 fakes, 2 of 120 real
  (both 352x640 renditions on X). Chosen after seeing the data, so it needs new rounds before it counts.
- `check_motion.py` (experimental, "the math engine", numpy only): camera jitter (FFT phase
  correlation), volatility of frame-to-frame change, max similarity of adjacent frames. For now it only
  measures (fake_score=None); `run_tests.py` prints an AUC per number ("המנוע המתמטי").
- `check_color.py` (experimental, math engine part 2, numpy only): brightness flicker, color drift,
  clipped/black pixels, chroma, saturation, "boiling" of flat areas after camera alignment, spectrum
  slope, and bits per pixel (a bias check, not a fake signal). Also measures only.
- `check_voice.py` (experimental, math engine part 3, numpy only, on the 16 kHz wav): noise floor in the
  quiet parts, digital silence, how even the pauses are, pitch jitter (autocorrelation), energy above
  4 kHz and spectral flatness. Measures only; background music confuses all of these.
- `check_avsync.py` (experimental, math engine part 3b, numpy and ffmpeg only): does the sound move with
  the picture? Ten times a second over the first 20 s it compares how much the picture changes (64x64 gray
  frames) with how loud the sound is (dB), and saves the correlation at zero lag, the best one within
  ±0.5 s, that lag (positive = sound after picture), how sharp the peak is, and the number of samples (a
  bias check: short clips get higher chance peaks, and AI clips are short). The wav forgets when the
  sound starts, so `start_gap` realigns it from ffprobe. Measures only; music, narration and cuts break it.
- `check_noise.py` (experimental, math engine part 4, numpy only): the camera's noise, on a 256x256
  crop at full resolution (scaling would erase it). In flat areas: noise strength, how much is
  perfectly clean, noise variance vs brightness (a real sensor has more noise in bright areas),
  temporal and spatial correlation of the noise, kurtosis. Measures only. Result on 172 social-media
  videos: no number holds across rounds; platform compression erases most camera noise (median noise
  is at the 8-bit quantization step). It may still matter for original files uploaded from a phone.
- `check_cadence.py` (experimental, math engine part 5, numpy + one ffprobe call, no decoding): the
  rhythm of the frame timestamps and keyframes in the first 90 s. Jitter of the frame intervals,
  share of intervals more than 5% off, median keyframe interval (GOP) and its spread. Hypothesis:
  phones record with a variable frame rate and adaptive keyframes, generators encode at an exact
  constant rate with a fixed GOP; platforms re-encode uploads, which may erase this. Measures only.
- `check_codec.py` (experimental, math engine part 6, standard library only, no extra ffprobe call): facts
  about how the file was encoded, from `media.metadata`: color tags, HDR (HLG/PQ), full range, B-frames,
  audio sample rate (kHz) and channels. Hypothesis: phones write rich stream metadata, generators bare
  default streams; platforms re-encode uploads, so read it per platform. Measures only.
- `checker/brain.py` ("the brain", experimental): our own ridge logistic regression in numpy over all
  the math numbers (fingerprint, motion, color, voice noise floor and digital silence, TikTok's AI label), with bits per pixel and the platform (from the URL,
  training only) as control variables that are learned but never affect the score. It runs after the other checks (`pipeline.AFTER`, gets their
  results; it always runs, and its rivals in `pipeline.AFTER_EXPERIMENTAL` run only when asked). Weights live in `checker/brain_weights.json`; retrain with `python train_brain.py`
  (prints leave-one-out with a 95% bootstrap interval, a permutation test, and a "forward in time" test for
  each group of numbers: every test set is scored by a model trained only on the sets before it).
  Training data: `tests/brain_data.csv` (column `set`, order in `train_brain.SET_ORDER`). If you add a
  number to `brain.FEATURES`, retrain, or `test_saved_weights_match_the_features` fails.
  "The small brain" (`brain.STABLE`: fingerprint, TikTok label, digital silence; weights in
  `checker/brain_weights_small.json`, AFTER check `brain_small`) is a rival fixed before test round 5:
  round 5 decides whether the small or the full brain predicts new videos better. Round 5 (20 videos)
  did not decide: full AUC 0.84, small 0.77 (intervals overlap); the small one never gave a real video
  50% or more, the full one gave 4 of 12. Both stay experimental.
  "The cleanliness index" (`brain.CLEAN_SIGNS`, AFTER check `brain_clean`, `checker/brain_weights_clean.json`)
  is a third rival, fixed before round 6: no learning from labels at all, just the average of six
  standardized numbers that were on the same side in all five rounds (AI looks "too clean": less
  flicker, burnt light and boiling, a steeper spectrum, more digital silence and frame similarity),
  each with a fixed direction (equal weights, Dawes' "improper linear model"). All three brains were
  retrained on rounds 1-5 and must not be retrained before round 6 is measured. Round 6 (23 videos):
  full brain AUC 0.97, small 0.80, cleanliness index 0.58 (failed). Over both clean rounds (5 and 6,
  each scored by brains frozen before it): full 0.90, small 0.79. So the full brain wins; the
  cleanliness index did not hold. All three were then retrained on rounds 1-6 (214 videos) and are
  frozen for round 7. `train_brain.py` also breaks the leave-one-out scores down by the kind of real
  video: the brain is weakest exactly on real videos that people wrongly called AI (AUC 0.71, 2 of 10
  scored 70% or more), the case that matters most. Round 7 (37 videos, a clean test of v7): full brain
  AUC 0.73, small 0.83, Smaug 0.46. Over the clean rounds 5-7 (80 videos): full 0.82, small 0.79,
  Smaug 0.63, so replacing Smaug with the brain (#38) held up. Version 8: all three retrained on
  rounds 1-7 (251 videos; leave-one-out AUC 0.82), with the fingerprint values in `brain_data.csv`
  recomputed under the exact-24-fps rule; frozen for round 8. Round 8 (30 videos, a clean test of v8):
  full 0.74, small 0.81, Smaug 0.73, no real video at 80% or more from either brain. Over the clean
  rounds 5-8 (110 videos): full 0.79, small 0.80, Smaug 0.65; at 80% or more the full brain flags 19
  fakes and 3 real videos, the small one 19 fakes and 1 real video. So the small brain is now as good,
  with fewer false alarms. Decision (Uri, December 2026): the full brain stays in the judge. With its
  frozen weights the small brain cannot reach 80% without a fingerprint hint or TikTok's label, and each
  of those already makes a video yellow, so in the judge it would change no color. Benchmark of 9 Dec
  (rounds 1-8, 284 videos): at 80% or more without another hint, the full brain caught 2 fakes and 0 real
  videos, the small one 0 and 0; every real video it flagged already had a fingerprint hint. Round 9
  (28 videos, a clean test of v8): full 0.90, small 0.90 (a tie); at 80% or more 4 and 5 fakes, 0 real
  from either; no video red, real or fake. Version 9: all three retrained on rounds 1-9 (309 videos;
  leave-one-out AUC 0.82, 95% 0.77-0.87, permutation p = 0.010), with rounds 8 and 9 added to
  `brain_data.csv` (set8, set9) from the 9 Dec benchmark; frozen for round 10. Real videos that people
  wrongly called AI stay the weak spot (AUC 0.76; 3 of 13 at 70% or more). On the training videos the
  small brain still stays under 80% without a hint (a muted video with no hint: 75%).
  YouTube now asks the benchmark's GitHub servers to sign in, so YouTube links fail there.
- `check_watermark.py`: OCR with rapidocr for visible AI-tool watermarks such as "Sora", "Veo", "KlingAI"
  (nothing found = no information). Experimental: `checker/audio_detectors/` (local AI-voice
  detectors, same interface as `checker/detectors/` but `score(audio) -> float`), run through
  `check_audio.make_check(name)`. The regular `audio` check still returns None until calibrated.
- `eval_ai/` is a separate research tool, not part of the app: it asks AI assistants (Claude via the API,
  or answers copied by hand from chat apps) whether each labeled video is AI, in Hebrew and English,
  with and without social pressure, and measures false alarms, the "liar's dividend", sycophancy and
  calibration. It may call a paid API with the researcher's own key or research credits (rule 4 still
  applies: keys only from environment variables). The app must never import it. See `eval_ai/README.md`.
- `.github/workflows/benchmark.yml` runs `run_tests.py` on GitHub in 6 parallel shards and prints a
  detector comparison (Actions > benchmark > Run workflow). No secrets are used there.

## Direction (Uri, December 2026): our own math, fully independent

New detection logic is our own math: numpy, ffmpeg and the Python standard library. No pretrained
models, no model downloads, no external services. Every new signal starts as an experimental check
that saves its raw numbers, gets measured with `run_tests.py`, and only then gets a score.
A number counts only if it holds in **every** test round: `tests/labels.csv` has a `round` column
(the collection round, 1, 2, 3, ...; new videos get the next number, at the end of the file), and
`run_tests.py` prints the AUC of every math number per round and marks the ones that hold with ✓.
As of round 6 none does: digital silence held for five rounds (0.63, 0.56, 0.63, 0.78, 0.56) and then
flipped (0.40). Single math numbers are weak and unstable; only combinations (the brain) hold up.
Round 9 repeated this: sound-picture correlation (`avsync_corr0`, higher in fakes: 0.53-0.69 in rounds
1-8) fell to 0.43, and the share of uneven frame gaps (`cadence_vfr_share`, lower in fakes: 0.32-0.50)
gave 0.50. The codec facts show nothing (about 0.5). Only the bias check `avsync_samples` holds (0.20:
fakes are shorter), which is clip length, not a sign of AI.
The existing models and Sightengine stay until our own checks beat them on the numbers.

## Hard rules

1. **The contract.** Every check returns `CheckResult` and never raises. On any failure return
   `fake_score=None` with an `error` string. `fake_score` is 0 (looks real) to 1 (looks fake).
2. **User-facing text is Hebrew.** `reasons`, headlines and actions are short, plain Hebrew a
   non-technical adult understands. Code, comments and commit messages may be English or Hebrew.
3. **False alarms are the worst bug.** Never make the judge more likely to say red on real videos
   without numbers from `python run_tests.py` showing false alarms stay at or near zero.
   "No information" must stay yellow, never green or red.
4. **No secrets in code.** API keys come only from environment variables
   (`SIGHTENGINE_API_USER`, `SIGHTENGINE_API_SECRET`, ...). Document new ones in `.env.example`.
5. **No videos in git.** Test videos live in `tests/videos/`, which is gitignored.
6. **Free only.** Do not add paid services or dependencies that need a paid plan.
   New Python packages go in `requirements.txt`, system packages in `packages.txt`.
7. **Tests.** Run `pytest -q tests` before finishing. Add tests for new logic. Tests must run with
   no network, no API keys and no videos (mock external calls).
8. **Small pull requests.** One task per PR, with a short description of what changed and how it
   was tested. Do not reformat unrelated files.
9. **Privacy.** Uploaded videos are deleted after each check (`cleanup`). Keep it that way.
