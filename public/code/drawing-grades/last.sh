# After the training: part 3, and the rest of part 1. Finished steps are skipped, so it can be started again.   usage: bash last.sh RUNDIR
cd "$(dirname "$0")"; P=/content/v/bin/python; O=/content; R=${1:-$O/main}; G=google/gemma-4-31B-it-qat-w4a16-ct; export VLLM_SHARE=.88
step() { # file that shows it is done, log, command
  [ -s "$1" ] && return; echo "$(date -u +%H:%M) start $2"; shift 2; for t in 1 2; do "$@" >> $O/last_steps.log 2>&1 && break; pkill -9 -f EngineCore; sleep 15; done; }
damage() { # model tag items task
  step $O/ruler_$2.json $2 sh -c "$P ruler.py $1 $2 $3 $4 && $P ruler_read.py $2 $3 > $O/ruler_$2.read"; }
[ -f $O/items_100.json ] || $P -c "import json; json.dump(json.load(open('$O/items.json'))[::3], open('$O/items_100.json', 'w'))"
step $R/marks.npz marking $P mark.py gemma $G $R
SKIP_PAIRS=1 damage $G g31 $O/items_100.json drawing
step $R/clip.npz clip $P mark.py clip google/siglip2-so400m-patch14-384 $R
$P mark.py read $R > $R/read.txt 2>&1
M=zai-org/GLM-4.6V-Flash
WORDS_TOO=1 step $O/ruler_glm46_words.npz words $P ruler.py $M glm46 && $P ruler_read.py glm46 > $O/ruler_glm46.read
damage Qwen/Qwen3.5-9B q35 $O/items.json drawing
damage Qwen/Qwen3-VL-8B-Instruct q3vl8 $O/items.json drawing
damage $M glm46_pages $O/pages.json page
damage $M glm46_stories $O/stories.json story
echo "$(date -u +%H:%M) LAST_DONE"
