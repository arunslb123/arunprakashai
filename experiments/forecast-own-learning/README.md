# Forecasting what training breaks: how to run it

1. Colab, A100 with high RAM (80 GB; a 40 GB A100 should do too). Peak use is estimated at 30 to 35 GB, for the 8B model. Disk: 40 GB free for five models and the results.
2. Copy this folder to `/content/forecast-run/`, `cd` there and run `bash setup.sh`. It checks the packages and the GPU, runs the self-test on the CPU (the last line must be `ALL GOOD`) and then `run.py --tiny` on the GPU, together about 3 minutes, no downloads.
3. `nohup python -u run.py > log.txt 2>&1 &`, then `tail -n 25 log.txt`. It is safe to stop. The same command goes on where it stopped.
4. Parts, in order, with estimated A100 time: `check` 5 min (with the first downloads), `start` 7, `second` 20, `sizes` 25. Together about 55 to 65 min. No new condition starts after 85 min, downloads included (`--minutes 85`). The other models download in the background from the start.
5. Look at the `CHECK` lines first: they put the new numbers beside the published ones, for the averages and for the 38 facts printed in the post. They end in `SAME SETUP`, `SAME RECIPE, ANOTHER DRAW` or `NOT THE PUBLISHED SETUP`; the rest runs in any case.
6. `out/summary.txt` has every number of the plan (`run.py` prints it too, cut at 4,000 characters). `out/check.json`, `start.json`, `second.json`, `sizes.json` are written piece by piece and have all numbers with their ranges as [value, low, high].
7. `out/per_question.npz` has the results per sentence and fact; `np.load` opens it. All of `out/` stays under 300 KB. Change in log-probability: `np.sinh(x/4)*0.1`. Forecasts are places among the sentences in 16 steps, for each fact. `*_lost`: `np.unpackbits(x).reshape(-1, facts)`, 1 = lost.
8. `work/` holds everything in full precision (about 30 MB without the models). Worth a copy to Drive if there is time.
9. `python run.py --summary` reads the saved results again. `--parts second,sizes` runs only those. `--tiny` tries the whole path with very small models, in its own folders.
10. Files: `published.py` is the published code, unchanged; `published_five.json` holds the published results for five sentences; `common.py` and `run.py` are new; `tiny.py` and `test_run.py` are for testing; `plan.md` says what each result would mean.
11. Two smaller looks came later. `words.py` lets every copy go on writing after each question. Its plan is `plan_words.md`, written before it ran, and its results are in `out/words.json`. `after.py` reads the saved numbers again for questions that came up after the run, so `out/after.json` was not planned.
12. `out/per_question.npz` and `work/` are not in this folder. `run.py` makes them again. `examples_not_said` in `out/words.json` shows 15 of the 16 rows that `words.py` picked at random. We took one out by hand.
