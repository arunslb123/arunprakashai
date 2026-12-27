# Does this job need a 743B model? How to run it

The post trained GLM-5.4, with 743 billion weights, to pick one of 77 names for a customer message. This run gives the same messages to much smaller models: RoBERTa, a sentence encoder, and Qwen3 with 8 and 4 billion weights.

1. **One file is missing.** `run.py` needs `lora_task.py`, which holds the prompt, the choice of messages, the training loop and the scoring of the first run. The LoRA notebook that is linked at the end of the post writes it. Take it from there, unchanged, and put it beside `run.py`.
2. **Machine:** we used a Colab A100 with 40 GB. One with 80 GB should be faster. The most it used on the card was 19 GiB with gradient checkpointing, which `run.py` turns on when the card has less than 60 GiB. The four models take about 26 GB of disk.
3. **Start:** copy this folder to the machine and run `bash setup.sh` in it. It installs what is missing, runs the whole path once with tiny random models (it must say `tiny run: fine`) and downloads the four models.
4. `out/` here holds our results, and `run.py` skips every part that it finds there. To measure again, first move everything but `out/models.json` away. That file names the exact versions of the models. Then `setsid nohup python3 -u run.py > run.log 2>&1 < /dev/null &`, and look with `tail -n 25 run.log`. The same line starts it again after a stop.
5. **First thing to look at,** in the first two minutes: the four lines with `SETUP CHECK`. They should say 233, 299, 242 and 259.
6. **Time:** ours took 72 minutes. What would go beyond 75 is left out, and `--minutes 95` allows more.
7. `python3 run.py --summary` prints all scores, ranges and comparisons from the saved answers, without a GPU. It needs numpy, torch and `lora_task.py`. `out/summary.txt` is what it prints for us, with the result of `glm-prompt` in it.
8. **What is in `out/`:** scores and answers, as positions in the list of 77 names. The messages, the names and the answers in words go to `work/`, which is not in this folder. `earlier_answers.json` has the answers of GLM-5.4 and of two earlier RoBERTa runs in the same form.
9. **What each result would mean** is in `plan.md`, written before the run and not changed since. It also speaks of a run with 16 solved messages in GLM-5.4's own prompt (`colab-prompt`). That one came a day later and is in the folder `glm-prompt`. `glm_prompt_result.json` is a copy of its result, and with it `run.py` answers question 4d: with the same 16 messages in the prompt, GLM-5.4 is 10 points ahead of the 8B model.
10. **Not in the plan:** its question 4 asks only about the 8B model. That the 4B model did better with examples in its prompt is something we noticed afterwards.
11. `python3 run.py --tiny --dir /tmp/t` runs the whole path on a CPU in about two minutes. Its scores mean nothing.
