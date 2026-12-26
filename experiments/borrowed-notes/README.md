# Borrowed notes, follow-up run
1. **GPU:** Colab A100 with 80 GB, high RAM. vLLM takes 92% of the memory. About 20 GB of disk.
2. **Set up, 6 to 10 minutes:** `!bash setup.sh`. It prints the card first and ends with "SETUP DONE", the number of matching questions and "notes the same".
3. **Run:** `!python run.py`. It changes to vLLM's Python by itself and stops starting new parts at 75 minutes. `--minutes 100` sets another limit.
4. **Time** at the published speed, or in brackets at 7,500 tokens a second: loading 4 min, maths 26 (16), multiple choice 36 (21), extra 4, thinking 28 (22).
5. **At the published speed the thinking part doesn't fit** and is skipped. `!python run.py --minutes 105` then adds only that.
6. **First sign of life:** four short test questions go through every step right after loading. The first real scores come about 8 minutes later, next to the published ones. If the line says "WARNING, SETUP LOOKS DIFFERENT", stop and find out why.
7. **If it breaks:** start the same command again. Finished parts in `out/` are skipped, and texts in `work/` are used again. Details are in `work/log_main.txt` and `work/log_think.txt`.
8. **Copy out:** `out/summary.txt` (about 4,000 characters) and `out/copy_me.txt` (one line, about 20,000 characters, holds every result; read it with base64, lzma and json). Both are written again after every part, so copy them once maths is done.
9. **Later:** `!python run.py --summary` prints the numbers again. The full texts in `work/` vanish with the machine.
10. **Test without a GPU, 2 minutes:** `python run.py --tiny`.
