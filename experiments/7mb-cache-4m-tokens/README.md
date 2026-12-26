# Four tests for "Can a 7 MB cache remember 4 million tokens?"

1. **Where:** Colab, A100 with 80 GB, high RAM. About 50 GB of GPU memory at most (estimated). On a 40 GB card, or if memory runs out, it reads fewer texts at a time and takes longer. About 25 GB of disk.
2. **Start:** put this folder on the machine, then `!bash setup.sh` (2 min), `!python run.py --tiny` (1 to 3 min, random models, nothing downloaded), `!python run.py 2>&1 | tee -a run.log`.
3. **Expected times, estimated and not measured:** loading and check 5 min, run 1 21 min, run 3 10 min, run 2 5 min, run 4 17 min plus 2 min for loading the 7B, the extra part of run 1 9 min. About 65 to 70 min. It leaves out what would go over 90 (`--budget 0` for no limit).
4. **First thing to look at,** after about 5 minutes: the line that starts with CHECK. It must be close to 17, 7, 0 and to 22, 0. If it says NOT THE SAME, stop and look. If the script ends by itself with STOP before that, our model code disagrees with the standard one on this machine, and nothing was measured.
5. **Stopping:** at any time. The files are on the Colab machine only, so copy them out (7) before it is closed. Start again with the same command and finished parts are skipped. A part that fails is reported and the next one starts.
6. **Results:** `out/summary.txt` (short, also printed at the end), `out/tables.txt` (every range), `out/*.json` (each question). After every part all of them are up to date.
7. **Copy out:** `python run.py --copy` prints the summary and then all results as one block of base64 text (about 35 KB) between BEGIN and END. It is `out/all.json.gz`.
8. **Only some runs:** `python run.py --only 1,3`. 5 is the extra part of run 1 (filler to 524k tokens), which runs only if at least half of the codes were found at 131k.
9. **What the numbers decide** is in `plan.md`, written before the run.
10. **Not in the summary:** what the model did after a wrong first digit. Each code question is stored as the number of answer tokens that were right from the start (7 = all).
11. **A second, small test:** after run 3 we wrote `plan_far.md` and then ran `far.py`. It asks how far back the Surprise cache still knows a code, and why one place in the text was so bad for it. `!python far.py` needs `work/wiki.npy`, which `run.py` makes. The results are in `out/far.txt` and `out/far.json`.
12. **What it took:** `run.py` 81 minutes and `far.py` 36, on an A100 with 80 GB. `run.py` skipped the extra part of run 1, as planned. The packed copy from step 7, `out/all.json.gz`, is not in this folder.
