# House style

How a post on arunprakash.ai looks and reads. `src/content/posts/2026/glm-5-4-loop.md` is the example to copy. The bar is a good research lab's blog: the reader sees the idea before the numbers, and no figure only repeats the text.

## The shape of a post

1. **The answer first.** The opening paragraph says what we found or what the reader will be able to do, in bold if it is one sentence. A few bullets can follow, each one finding with its number.
2. **Why it matters now**, and one or two sentences that say how the post goes: “We start with how the loop works. Then we take the second pass away…” Word them differently in each post.
3. **How it works, before any results.** Explain the idea with a drawing. Put each new term in bold where it first appears, and say what it means in the same sentence.
4. **One worked example with real numbers**, small enough to follow by hand.
5. **The results**, one question per section. The heading says the finding or asks the question. It does not say “Results”.
6. **What we can't say yet.** Limits, as bullets with a bold first sentence.
7. **Run it yourself.** Links, hardware, time.

The last line of a section can lead to the next one, when there is a real link between them: “Taking a pass away breaks the model. What if we add one?” Leave it out when it would be filler.

A tutorial keeps the same order: what you will build, a drawing of how its parts talk to each other, then the code in steps. Each step says why it is there before the code, and what to look at in the output after it.

## A post that teaches

Every post about models or methods should leave the reader able to explain it to someone else, also when they have little time. `src/content/posts/2026/rnn-to-moe.md` is the example to copy. The order above stays, with these additions:

- **Something to work at the top.** A figure where the reader changes one thing and sees the idea happen. It runs a real model, real results or real arithmetic, and the post holds a still example for a reader without scripts. In a long post for beginners it comes after its idea is explained, and a small game opens the post.
- **If you have two minutes.** An unnumbered section (`<h2 class="bare">`) near the top with one table: each idea, the question or problem it answers, and what it does about it. A reader who stops there has the whole story. In a long post for beginners it comes at the end, when its words are known, and the opening links to it.
- **Start with something the reader does.** A small game or an everyday choice that has the same problem as the model. Come back to it when the idea arrives.
- **What happens, in numbered steps.** Take one example through, and say at each step what goes in and what comes out. Then give the name in bold, then the code.
- **Every number says what it counts.** “98%” of what? A table heading is a full answer to “what is in this column?”. Take one cell and read it out in the text.
- **Show what the model really did.** If a drawing or a table has a model's answer, run the model and use its answer, also when it is odd. Say so when an example is made up.
- **Places to stop.** A post of more than half an hour has parts (`<h2 class="bare part">Part 1: …</h2>`), each short enough for one sitting. Each ends with a stop: what the reader can now explain, and three questions as `<details class="qa">`.
- **Fail first, then repair.** Start an idea with the simplest thing that could work, show where it breaks, then bring in the idea that fixes it.
- **Small enough to do by hand.** Before the real measurement, the same thing with three numbers, or one token, or a model that trains in a minute on a laptop.
- **Code next to the idea.** 5 to 20 lines that we ran, with what they printed. It is there to be read, so no error handling and no options. The long code goes in a notebook.
- **Say it.** Each section that explains an idea ends with `**Say it:**` and one line to say out loud.
- **Compare like with like.** Before you write that A beats B, list everything else that differs between them: the examples each one saw, the size, the parts around it, the time it had, who was cut off, which text it was tested on. Try the simplest rival too, such as counting words, guessing, or doing nothing. If something else differs, run the fair version. If you can't, say so in the same breath as the claim: in the first sentence, the bullets, the two-minute table, the heading, the chart and its caption. Many readers see only those, so a caveat in the limits comes too late.
- **Show the number that could fool you.** Broken models rarely crash. They give a believable number. So each post has a short section on the one that nearly told the wrong story: the number, the story, the check that caught it, and the habit to take away.
- **Explain it to someone.** Near the end, eight to ten questions that a curious person would ask, as `<details class="qa">`, with answers of two to four sentences. In a post with stops, each stop has three of them instead.
- **Three things to change.** The last section links to a small notebook that runs on a laptop, and names three changes to guess the result of before running them.

Keep what a reader needs in order to explain it. Put second checks, exact values and long logs in a fold (`<details class="numbers">`) or in the notebook.

## Writing

- “We”, short plain sentences, common words. Say the thing and stop.
- No hype, no staged drama, no “In this section we will”, no summary that repeats the post, no emoji.
- Every number comes from the run or a linked source. Round in the text, and keep exact values in a table.
- Sentence case in headings. Two to seven words. Not a question if the answer fits.
- Text between two figures says what to see in the next one.
- Use examples that anyone can follow, from everyday life, books, sport, travel or software.

## Sections, figures and tables

The page adds the numbers. Never type one.

- `##` starts a numbered section. `###` is a part of it. For a section that should not count, write `<h2 class="bare">`.
- Refer to a figure, table or video with an empty link: `[](#fig-trip)` becomes “Figure 1”, `[](#table-claims)` becomes “Table 1” and `[](#video-rnn)` becomes “Video 1”. Ids start with `fig-`, `table-` or `video-`. The build stops if the id does not exist. Every figure, table and video that has an id is mentioned in the text before it appears.
- A caption adds what the picture can't say: what was measured, on how many examples, what the dashed line is. One to three short sentences. It stands in the margin on a wide screen.
- Leave a sentence or more of text between two figures if you can.

| You want | Write this |
| --- | --- |
| A drawing | `<figure class="figure" id="fig-trip" data-draw="loop/trip"><figcaption>…</figcaption></figure>` |
| A chart in HTML | `<figure class="figure" id="fig-…"><p class="chart-title">…</p>…<figcaption>…</figcaption></figure>` |
| A picture or screenshot | `![What it shows](./image.png)`, then a paragraph all in italics: `*The caption. {#fig-name}*` |
| Two pictures side by side | `<figure class="figure shot" id="fig-name">`, an empty line, both pictures on one line, an empty line, then `<figcaption>The caption.</figcaption></figure>` |
| A video | `<figure class="figure video" id="video-…" data-video="post/name"><figcaption>…</figcaption></figure>`, see [Videos](#videos) |
| Code explained line by line | Start the block with ` ```python numbered `, then a numbered list with one item for each line |
| What a piece of code printed | A block that starts with ` ```text printed `, right under the code |
| A numbered table | The Markdown table, then `*Table: The caption. {#table-name}*`. With `{#table-name .stack}` each row is a block on a phone, which suits columns of words. A table without a caption does this by itself when it is too wide for a phone |
| A numbered table in HTML | `<figure class="figure tabular" id="table-…"><table>…</table><figcaption>…</figcaption></figure>` |

In HTML, leave no other empty line inside a `<figure>`, or Markdown cuts it in two. Add `class="full"` to a table with five columns or more. A table with `class="verdicts"` compares claims with findings; copy the one in the example post.

`updated: 2026-12-25` in the settings shows when a post was last revised.

## Drawings

A drawing explains how something works: what goes where, what is kept, what happens first. Most posts need two to seven. If it only repeats the sentence above it, leave it out.

Drawings are code, in `src/lib/figures/<post>.ts`, made with the kit in `src/lib/figures/kit.ts`. The kit gives all of them one look. Each is drawn twice, 672 wide and 312 wide for phones, and the narrow one is usually laid out from top to bottom instead of left to right.

```ts
import type { Drawing } from './kit.ts';

export const ask: Drawing = {
  alt: 'The app sends a question to the model, and the model sends an answer back.',
  draw(s) {
    const w = s.pick(150, 100), y = 10;
    const app = s.box(0, y, w, 48, { fill: 'violet', label: 'your app' });
    const model = s.box(s.W - w, y, w, 48, { fill: 'amber', label: 'model', sub: 'Claude' });
    s.arrow([[app.right[0] + 6, app.right[1]], [model.left[0] - 6, model.left[1]]], { label: 'question' });
    return y + 52; // the height of the drawing
  },
};
```

- `s.box`, `s.cells`, `s.text`, `s.arrow`, `s.line`, `s.bracket`, `s.brace`, `s.sign`, `s.mark`, `s.dot`, `s.key`, `s.rule`, `s.raw`. `s.W` is the width, `s.narrow` is true on the small sheet, and `s.pick(wide, narrow)` chooses between two values.
- Text sizes: 14 for labels, 13.5 at weight 600 for small headings, 12.5 to 13 for notes. Never under 12.
- The build stops if a label overlaps another, crosses the edge of a box, has a line through it or runs off the sheet. Move things until it passes; do not shrink the type.
- `npm run dev` does not notice a change to a drawing. Stop it and start it again to see the change.
- Leave about 6 between an arrow and what it points at, and line things up on a grid.
- Few words. A box holds one to four words and at most one softer line under them.

### Colours

One colour means one thing for a whole post, in the drawings and the charts.

| Colour | Use it for |
| --- | --- |
| violet | the main thing: our method, the released model, your own code |
| amber | the part the post is about: the looped layers, the model being called |
| green | a result, an answer, a thing that works |
| coral | what is lost or wrong |
| blue | a second method, or something new |
| grey, white | everything else |
| deep | one element at most: the thing we follow |

### Drawings that move

A drawing moves when the thing it explains happens in time: a token that goes round a loop, a cache that drops what doesn't fit, messages that go back and forth. Movement shows the order, what is repeated and what waits. It is not decoration. A drawing that shows parts, amounts or a comparison stays still, and so do charts.

The still picture comes first. It has to explain the idea by itself, because that is what a print, a preview and a reader with “reduce motion” get. Then five calls in the same `draw` function play it. Times are in seconds.

| Call | What it does |
| --- | --- |
| `s.at(1.2, () => s.box(…))` | The part arrives at 1.2 s and stays. With `{ faint: true }` it is there from the start, in pale. |
| `s.only(1, 2.5, () => s.text(…))` | The part is there between 1 and 2.5 s and not in the still picture. |
| `s.move(points, { at: 1, seconds: 0.8 })` | A yellow square travels along the points. `draw` moves something else, drawn around 0, 0. `even: true` keeps one speed. |
| `s.lit(box, 1, 2)` | A strong outline around the box that is at work. |
| `s.wipe(1, 2, area, () => s.box(…))` | Uncovers an area from left to right in 2 s, for a bar that grows or a line being written. `{ down: true }` goes from top to bottom. |

- 4 to 9 seconds in all. One thing happens at a time, and a step takes about a second. An outline shorter than half a second only flickers. Give the reader time to read a label that arrives.
- What moves never runs over a label. The build checks it.
- The order is the real one, and the same on the wide and the narrow sheet. If time is squeezed (“one second stands for four”), the caption says so.
- The text and the caption don't depend on the movement. Don't write “watch” or “as the animation shows”.

The page adds the button and the slider. A drawing plays once when the reader gets to it, one drawing at a time.

## Videos

A video shows what cannot stand still in one picture: a piece of code that runs, line by line, while the numbers it works on move. `src/content/posts/2026/rnn-to-moe-code.md` is the example to copy, and [videos/README.md](./videos/README.md) says how to make one. For a movement of a few seconds a drawing that moves is enough.

- 25 to 60 seconds, 3 to 6 steps, one idea. The post says before it what to look for, and explains the same lines again after it.
- What is said is also on the screen, sentence by sentence, so the video works without sound. The page adds the steps as buttons and the whole text under “Read it instead”.
- A drawing appears on the word it belongs to. The working lines of code are marked all the time.
- The numbers are real ones from the run, or the caption says that they are made up.
- The same colours as in the drawings: amber for what is being read now, violet for what is remembered, green for a result, coral for what is lost.

## Charts

- The bars, tracks, keys and two-column layout are in `src/styles/article.css`. Use its colour names, such as `var(--violet)`. Never a new hex value.
- A title says what is measured. A key comes under it when there is more than one colour. Put values at the end of bars.
- One scale per chart. Say so in the caption if it does not start at zero.
- Keep the numbers behind a chart in `<details class="numbers">` under it when they are not all on it.

## Older posts

Code and saved output stay exactly as they were run. Text around them can be rewritten. If the code no longer runs, `note` says so at the top and says what changed.

## Before you publish

1. `npm run check` and `npm run build` pass.
2. Look at the whole page at 1440 and 390 pixels wide. Nothing scrolls sideways except code and wide tables.
3. Read every number once more against its source.
4. Check the outputs for API keys and private paths. This repository is public.
