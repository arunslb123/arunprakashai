# Gate or pass? Two later runs for the GLM-5.4 loop post

The post sent a compressed copy of GLM-5.4 through its loop once, twice, three and four times. That was its first run. This folder has the second (`run.py`) and the third (`followup.py`). `run.py` asks whether the gain comes from the extra pass or from the gates, with 24 settings. `followup.py` looks closely at the setting that seemed to win.

1. **Machine:** a Colab **G4** with high RAM (RTX PRO 6000, 96 GB; 176 GiB of RAM). `setup.sh` stops on any other machine. The model takes 75 GiB on the card, and the most that was used is 83.
2. **Set up, 25 to 30 minutes:** copy this folder to the machine and run `!bash setup.sh` in it. Nearly all of the time is the 185 GB download. Meanwhile it installs the packages, builds the texts and questions, and tests the whole script on a tiny model. Wait for `TEST PASSED` and `READY`. If it warns that data.json is not complete, run it again before you start.
3. **Our results are in the way.** Finished parts are skipped, so move `out/` and `out_followup/` away before you measure again.
4. **The post's second run:** `%%bash` on the first line of a cell and `nohup python3 -u run.py > run.log 2>&1 &` on the second, in this folder. Watch it with `!tail -5 run.log`. After a stop, the same line goes on with the next part.
5. **Its third run, the follow-up:** when `run.py` has ended, `nohup python3 -u followup.py > followup.log 2>&1 &`. It uses `run.py`'s model, prompts, batches and scoring, with other settings, new trails and new two-step sums.
6. **Time:** ours took 65 and 45 minutes, 10 of them for loading each time. `run.py` starts no new part after 95 minutes.
7. **First thing to look at,** about two minutes after loading: the six lines that start with `check`. They should say 77, 6, 5, 106, 114 and 91 of 120, as in the post. Ours did, both times.
8. If the card runs out of memory, start again with `--room 70000`.
9. **What each result would mean** is in `plan.md`, written before `run.py` ran and not changed since. ("Run 2" and "Run 3" in that plan are its two questions, both in the post's second run.) `plan-followup.md` was written before `followup.py` ran, but after the first scores of `run.py`: its question comes from them.
10. **What is in `out/` and `out_followup/`:** the log, `summary.txt` with every score and range, and each answer as a digit or letter in `*.json`. The texts and the full questions are not here. `setup.sh` builds them in `data/`. The research abstracts come from a live search, so you may get others.
11. `python3 report.py out` prints the summary of a folder again from the saved answers, without a GPU.
12. **Not a new reading:** the follow-up's `one_step_again` asks the 210 sums in the same batches as `run.py`. In every setting that both runs share, all 210 answers are the same. So the setting with 5% of the first pass was read three separate times, not four.
13. `python3 run.py --tiny` and `python3 followup.py --tiny` run the same code on a tiny random model, also without a GPU, in 1 to 3 minutes. They need the packages from `setup.sh`. The numbers mean nothing.
14. `published/` holds files from the post's notebook, unchanged, and the published answers and totals that the check needs. One more file belongs there, `make_data.py`, which makes the texts and questions. `setup.sh` takes it from [the same notebook](../../public/notebooks/glm54_loop_study.ipynb).
