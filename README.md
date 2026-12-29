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

3. Write the post in Markdown. Put images in the same folder and use `![What the image shows](./image.png)`. Start sections at `##`; they are numbered for you. Write links as usual: those that leave the page open in a new tab. Write a formula between `$$` signs. A code block names its language after the opening backticks; blocks over 20 lines start folded.
4. Run `npm run dev` and open http://localhost:4321.
5. Push to `main`. GitHub builds the site and publishes it. This needs **Settings > Pages > Source** to be set to **GitHub Actions**.

### Settings

| Setting | What it does |
| --- | --- |
| `searchTitle` | Optional. A title of up to 60 characters for search results and link previews, when `title` is longer. |
| `description` | Shown under the title, in search results and in link previews. Search results cut it after about 155 characters. |
| `date` | Also places the post under its year on the homepage. Posts from the same day keep their order if you add a time: `2026-12-22T09:30:00Z`. |
| `updated` | Optional. The day of the last real revision. It shows beside the date. |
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

### Figures, tables and charts

[STYLE.md](./STYLE.md) says how a post should look and read, and how to add numbered figures, tables and drawings.

- **Drawings** are code in `src/lib/figures/`, one file for each post, made with the kit in `kit.ts`. `<figure class="figure" id="fig-name" data-draw="file/name">` puts one in a post.
- **Figures to work** are a still example in the post, as `<figure data-demo="name">`, and a script in `src/scripts/<name>/demo.ts` that puts the working one in its place. `src/scripts/demo.ts` has the buttons and sliders. The components that load them are in `src/components/`, such as `CacheDemo`.
- **Videos** are made from text files in `videos/`, by code. [videos/README.md](./videos/README.md) says how. `<figure class="figure video" id="video-name" data-video="post/name">` puts one in a post.
- **Charts** use the shared styles in `src/styles/article.css`. Five posts add some of their own, in `src/components/`: `ForecastCharts`, `KvCacheCharts`, `GlmColabCharts`, `LoopCharts` and `NotesCharts`. The last three are plain HTML in the post. The first two are drawn by the `charts.ts` in `src/scripts/forecast/` and `src/scripts/kv-cache/`, from the `data.json` beside it, wherever the post has an empty `<div data-chart="name">` or `<div data-kv="name">`.

**Check the outputs for API keys and private paths before you push. This repository is public.**

## Commands

| Command | What it does |
| --- | --- |
| `npm install` | Installs what the site needs. Requires Node 22.23.4 or later. |
| `npm run dev` | Runs the site on your computer and updates as you edit. |
| `npm run check` | Checks the code for errors. |
| `npm run build` | Builds the site into `dist/`. |
| `npm run preview` | Shows the built site. |
