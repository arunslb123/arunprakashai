# arunprakash.ai

The source of [Explained Intuitively](https://arunprakash.ai), built with [Astro](https://astro.build) and hosted on GitHub Pages.

## Write a post

1. Add a file at `src/content/posts/<folder>/<file>.md`. It is published at `/posts/<folder>/<file>.html`. The folder can be the year, such as `2026`, or a name of its own.
2. Start it with these settings:

   ```yaml
   ---
   title: "Prompt caching in five minutes"
   description: "One or two sentences for the post header, search results and link previews."
   date: 2026-12-22
   topic: api
   cover:
     idea: "Pay once, reuse the prefix"
   ---
   ```

3. Write the post in Markdown. Put images in the same folder and use `![What the image shows](./image.png)`. Start sections at `##`. Write a formula between `$$` signs. A code block names its language after the opening backticks; blocks over 20 lines start folded.
4. Run `npm run dev` and open http://localhost:4321.
5. Push to `main`. GitHub builds the site and publishes it. This needs **Settings > Pages > Source** to be set to **GitHub Actions**.

### Settings

| Setting | What it does |
| --- | --- |
| `searchTitle` | Optional. A title of up to 60 characters for search results and link previews, when `title` is longer. |
| `description` | Shown under the title, in search results and in link previews. Search results cut it after about 155 characters. |
| `date` | Also places the post under its year on the homepage. Posts from the same day keep their order if you add a time: `2026-12-22T09:30:00Z`. |
| `topic` | `tools`, `api`, `models`, `podcasts` or `applied`. Sets the cover colour and the homepage filter. Topics are defined in `src/lib/topics.ts`. |
| `cover.idea` | The one idea to take away, in about 30 characters. It is written on the cover. |
| `cover.motif` | Optional. The cover drawing; each topic has a default. The names are at the end of `src/lib/motifs/models.ts`. |
| `cover.ground` | Optional. `deep` or `light` background. |
| `cover.count` | Optional. The number of tiles in the `episodes` drawing (14 to 140). |
| `note` | Optional. A message above the post, for example when its code no longer runs. |
| `tags` | Optional. Extra words for the homepage search. |
| `draft` | Optional. `true` keeps the post out of the published site. It still shows in `npm run dev`. |

Covers are drawn when the site is built. There are no image files to make. Pictures in a post are saved in several widths, so a phone loads a small one.

### Publish a Jupyter notebook

Save the notebook with its outputs at `src/content/posts/<folder>/<file>.ipynb`. Make its first cell a **raw** cell that holds the settings above, including both `---` lines. Pictures in text cells can be files saved beside the notebook. The site shows the saved outputs and never runs the code. Interactive widgets are not supported.

Four posts have charts of their own. In `2026/forecast-own-learning.ipynb`, an empty `<div data-chart="name">` in a text cell is drawn by `src/scripts/forecast/charts.ts` from `data.json` beside it, and `src/components/ForecastCharts.astro` holds the styles. `2026/7mb-cache-4m-tokens.ipynb` works the same way with `data-kv="name"`, `src/scripts/kv-cache/` and `src/components/KvCacheCharts.astro`, and borrows the styles of the first. The charts of `2026/743b-model-one-colab-gpu.md` are plain HTML in the post and need no script; `src/components/GlmColabCharts.astro` holds their styles. `2026/glm-5-4-loop.md` does the same, with its styles in `src/components/LoopCharts.astro`.

**Check the outputs for API keys and private paths before you push. This repository is public.**

## Commands

| Command | What it does |
| --- | --- |
| `npm install` | Installs what the site needs. Requires Node 22.23.4 or later. |
| `npm run dev` | Runs the site on your computer and updates as you edit. |
| `npm run check` | Checks the code for errors. |
| `npm run build` | Builds the site into `dist/`. |
| `npm run preview` | Shows the built site. |
