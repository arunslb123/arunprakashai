# Part 1 on a fresh machine: the damage test and the check on own drawings. With 80 GB or more, two models at a time.
cd "$(dirname "$0")"; P=/content/v/bin/python; H=/content/v/bin/hf; O=/content; GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); [ $GB -gt 70000 ] && export VLLM_SHARE=.44; unset UV_SYSTEM_PYTHON UV_PIP_SYSTEM_PYTHON
( uv pip install -q --python $P datasets playwright && /content/v/bin/playwright install --with-deps chromium && $P items_more.py stories $O/stories.json && $P items_more.py pages $O/pages.json $O/pages ) > $O/more.log 2>&1 &
[ -f $O/items.json ] || $P items.py $O/items.json 300 $O/data > $O/items.log 2>&1
one() { # model tag
  $P ruler.py $1 $2 > $O/ruler_$2.log 2>&1 && $P ruler_read.py $2 > $O/ruler_$2.read 2>&1; $P audit.py draw $1 $O/audit_$2.json > $O/audit_$2.log 2>&1; echo "$2 finished"; }
more() { while [ ! -f $O/pages.json ]; do sleep 5; done
  $P ruler.py $1 $2_pages $O/pages.json page > $O/ruler_$2_pages.log 2>&1 && $P ruler_read.py $2_pages $O/pages.json > $O/ruler_$2_pages.read 2>&1
  $P ruler.py $1 $2_stories $O/stories.json story > $O/ruler_$2_stories.log 2>&1 && $P ruler_read.py $2_stories $O/stories.json > $O/ruler_$2_stories.read 2>&1; echo "$2 pages and stories finished"; }
if [ $GB -gt 70000 ]; then
  ( one zai-org/GLM-4.6V-Flash glm46; one Qwen/Qwen3-VL-8B-Instruct q3vl8; more Qwen/Qwen3-VL-8B-Instruct q3vl8 ) &
  ( sleep 100; one Qwen/Qwen3.5-9B q35 ) &
  wait
else one zai-org/GLM-4.6V-Flash glm46; one Qwen/Qwen3.5-9B q35; one Qwen/Qwen3-VL-8B-Instruct q3vl8; more Qwen/Qwen3-VL-8B-Instruct q3vl8; fi
echo FIRST_DONE
