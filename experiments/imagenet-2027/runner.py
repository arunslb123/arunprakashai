"""Runs the jobs in a folder one after the other. Start once: setsid nohup python runner.py &

A job is a file /content/queue/NNN-name.sh. Its output goes to /content/out/NNN-name.log, and the file
moves to /content/queue/done when it has ended. An empty file /content/queue/STOP ends the runner."""
import glob, os, subprocess, time

Q, OUT = '/content/queue', '/content/out'
for d in (Q, Q + '/done', OUT):
    os.makedirs(d, exist_ok=True)
while not os.path.exists(Q + '/STOP'):
    jobs = sorted(glob.glob(Q + '/*.sh'))
    if not jobs:
        time.sleep(1)
        continue
    job = jobs[0]
    name = os.path.basename(job)[:-3]
    t = time.time()
    with open(f'{OUT}/{name}.log', 'w') as f:
        code = subprocess.run(['bash', job], stdout=f, stderr=subprocess.STDOUT).returncode
    if os.path.exists(job):                                     # it may have been taken out of the folder meanwhile
        os.rename(job, f'{Q}/done/{name}.sh')
    with open(f'{OUT}/runner.log', 'a') as f:
        f.write(f'{time.strftime("%H:%M:%S")} {name} exit {code} {time.time() - t:.0f}s\n')
