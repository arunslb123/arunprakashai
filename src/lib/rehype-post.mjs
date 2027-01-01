import { readFile } from 'node:fs/promises';
import { visit, SKIP } from 'unist-util-visit';

const classes = node => [].concat(node.properties?.className ?? node.properties?.class ?? []).join(' ').split(' ');
const has = (node, name) => node.type === 'element' && classes(node).includes(name);
const wrap = (className, children, extra = {}) => ({ type: 'element', tagName: 'div', properties: { className: [className], ...extra }, children });

const LANGUAGES = { python: 'Python', bash: 'Terminal', sh: 'Terminal', js: 'JavaScript', javascript: 'JavaScript', ts: 'TypeScript', typescript: 'TypeScript', json: 'JSON', yaml: 'YAML', html: 'HTML', css: 'CSS', sql: 'SQL', r: 'R', java: 'Java' };
/** Code longer than this starts folded. */
const LONG = 20;

function codeBlock(pre) {
  let lines = 0;
  visit(pre, 'element', node => { if (has(node, 'line')) lines++; });
  const language = LANGUAGES[pre.properties.dataLanguage];
  const size = lines > LONG ? ' long' : lines < 4 ? ' short' : '';
  const bar = wrap('code-bar', language && !size.includes('short') ? [{ type: 'element', tagName: 'span', properties: {}, children: [{ type: 'text', value: language }] }] : []);
  return wrap(`code${size}`, [bar, pre], { role: 'group', ariaLabel: language ? `${language} code` : 'Code', dataLines: lines });
}

/** Puts each code block in one frame with the output it printed. */
function frame(parent) {
  let cell;
  const children = [];
  for (const child of parent.children) {
    const code = has(child, 'astro-code');
    if (code || has(child, 'output')) {
      if (code || !cell) children.push((cell = wrap('cell', [])));
      cell.children.push(code ? codeBlock(child) : child);
      continue;
    }
    if (child.type !== 'text' || child.value.trim()) cell = undefined;
    if (child.children) frame(child);
    children.push(child);
  }
  parent.children = children;
}

const textOf = node => node.value ?? (node.children ?? []).map(textOf).join('');
/** The id Quarto gave a heading, so links shared before the move to Astro still land on the right section. */
const oldId = text => text.toLowerCase().replace(/[^\p{L}\p{N}_\-.\s]/gu, '').trim().replace(/\s+/g, '-').replace(/^[^\p{L}]+/u, '');
const newId = text => text.toLowerCase().replace(/[^\p{L}\p{N}_\-\s]/gu, '').trim().replace(/\s/g, '-');
/** Output that lines up in columns, such as df.info() or an array, must not wrap. Long sentences must. */
function inColumns(text) {
  const lines = text.split('\n').filter(line => line.trim()), count = test => lines.filter(line => test.test(line)).length;
  if (count(/\S {3,}\S/) > 2) return true;
  if (lines.length < 2 || lines.some(line => line.length > 120)) return false;
  return count(/^\s+\S|\S {3,}\S|^-{20,}$|\[=+>?\.*\]/) > 0 || count(/\S {2,}\S/) > 1;
}

const NUMBER = /^([-+(]?[$£€]?[\d.,]*\d[\d.,]*(e[-+]?\d+)?[%)]?|[-+]?inf|nan|nat|none|\.{3}|…|)$/i;
/** Marks the columns that hold only numbers, so those line up on the right and words on the left. */
function markNumbers(table) {
  const rows = [];
  visit(table, 'element', node => { if (node.tagName === 'tr') rows.push(node.children.filter(cell => /^t[hd]$/.test(cell.tagName)).reverse()); });
  if (rows.some(row => row.some(cell => cell.properties.colSpan > 1))) return;
  // Columns are counted from the right, because row labels can span several rows on the left.
  const body = rows.filter(row => row.some(cell => cell.tagName === 'td')), values = column => body.map(row => row[column]).filter(Boolean).map(cell => textOf(cell).trim());
  for (let column = 0; column < Math.max(0, ...rows.map(row => row.length)); column++) {
    const all = values(column);
    if (!all.some(value => /\d/.test(value)) || !all.every(value => NUMBER.test(value))) continue;
    for (const row of rows) if (row[column]) row[column].properties.className = [...classes(row[column]).filter(Boolean), 'num'];
  }
}

/** Gives each cell the heading of its column, which a phone shows before the cell when the rows of a table are blocks. */
function labelCells(table) {
  const heads = [];
  visit(table, 'element', cell => { if (cell.tagName === 'th') heads.push(textOf(cell)); });
  visit(table, 'element', row => { if (row.tagName === 'tr') row.children.filter(cell => cell.tagName === 'td').forEach((cell, i) => { cell.properties.dataLabel = heads[i]; }); });
}

/** Is a table of words too wide for a phone, or so narrow there that a sentence gets two words to a line? Widths are guessed from the longest word of each column. Tables of numbers stay tables. */
function crowded(table) {
  const rows = [];
  visit(table, 'element', node => { if (node.tagName === 'tr') rows.push(node.children.filter(cell => /^t[hd]$/.test(cell.tagName))); });
  const columns = rows[0]?.length ?? 0;
  if (columns < 3 || rows.some((row, i) => row.length !== columns || (i && row.some(cell => cell.tagName === 'th')))) return false;
  const words = rows.map(row => row.map(cell => textOf(cell).trim())), longest = Math.max(...words.slice(1).flatMap(row => row.slice(1)).map(cell => cell.length));
  const width = words[0].reduce((sum, _, i) => sum + Math.max(80, 29 + 8.5 * Math.max(...words.flatMap(row => row[i].split(/\s+/)).map(word => word.length))), 0);
  return longest > 24 && (width > 350 || columns > 3 || longest > 60);
}

/** A web address shown as text: undoes the typographic dash and lets the line break at its parts, not inside a word. */
function address(link) {
  visit(link, 'text', text => { text.value = text.value.replace(/—/g, '--'); });
  if (link.children.length !== 1 || link.children[0].type !== 'text') return;
  const parts = link.children[0].value.split(/(?<=[_?&=]|(?<![:/])\/)(?=.)|(?<=\w)(?=\.\w)/);
  link.children = parts.flatMap((value, i) => [...(i ? [{ type: 'element', tagName: 'wbr', properties: {}, children: [] }] : []), { type: 'text', value }]);
}

const element = (tagName, properties, children = []) => ({ type: 'element', tagName, properties, children });
const text = value => ({ type: 'text', value });

/** The drawings of a post live in src/lib/figures/<file>.ts, and `data-draw="<file>/<name>"` puts one in a figure. */
async function drawing(address) {
  const [file, name] = address.split('/');
  const [{ render }, drawings] = await Promise.all([import('./figures/kit.ts'), import(`./figures/${file}.ts`)]);
  if (!drawings[name]) throw new Error(`src/lib/figures/${file}.ts has no drawing called "${name}".`);
  return render(drawings[name], address);
}

const clock = seconds => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
/** The videos of a post are made by videos/kit, and `data-video="<post>/<name>"` puts one in a figure, with its steps and its text. */
async function film(address) {
  const { alt, title, seconds, steps } = JSON.parse(await readFile(`videos/${address}.json`, 'utf8')), file = `/videos/${address}`;
  const source = (name, media) => element('source', { src: `${file}${name}.mp4`, type: 'video/mp4', ...(media && { media }) });
  return [
    wrap('screen', [element('video', { controls: true, preload: 'none', playsInline: true, width: 1120, height: 630, ariaLabel: `Video: ${title}. ${alt}`, dataPoster: `${file}.jpg`, dataTall: `${file}-tall.jpg`, dataSeconds: seconds, dataTitle: title }, [source('-tall', '(max-width: 40rem)'), source('')])]),
    element('ol', { className: ['steps'], ariaLabel: 'Steps of the video' }, steps.map(({ at, name }) => element('li', {}, [element('button', { type: 'button', dataAt: at }, [element('span', {}, [text(clock(at))]), text(name)])]))),
    element('details', { className: ['numbers', 'words'] }, [element('summary', {}, [text('Read it instead')]), element('ol', {}, steps.map(({ name, text: said }) => element('li', {}, [element('b', {}, [text(/[.?!]$/.test(name) ? name : `${name}.`)]), text(` ${said}`)])))]),
  ];
}

/** A caption can end in {#fig-name}, which becomes the id of its figure. {#table-name .stack} also shows each row of a table as a block on a phone. */
function takeId(caption) {
  const last = caption.at(-1), id = /\s*\{#([\w-]+)(?: \.(stack))?\}$/.exec(last.value ?? '');
  if (!id) return {};
  last.value = last.value.slice(0, id.index);
  return { id: id[1], ...(id[2] && { stack: true }) };
}

/**
 * Numbers the figures, tables and videos of a post and puts each caption beside its picture:
 * <figure class="figure"> becomes a panel and a caption. So does an image with a title, ![alt](./x.png "Caption"),
 * or with a paragraph in italics right under it.
 * A link with no text, [](#fig-name), is filled with the number of the figure it points to.
 */
async function figures(tree) {
  visit(tree, 'element', (node, index, parent) => {
    if (has(node, 'output')) return SKIP;
    if (node.tagName !== 'p') return;
    const inside = node.children.filter(child => child.type !== 'text' || child.value.trim());
    if (inside.length !== 1 || inside[0].tagName !== 'img') return;
    const [img] = inside;
    // The caption is the image's title, or a paragraph in italics right under it.
    let after = index + 1;
    while (parent.children[after]?.type === 'text') after++;
    const under = parent.children[after], italics = under?.tagName === 'p' && under.children.length === 1 && under.children[0].tagName === 'em' && !/^Table: /.test(textOf(under)) ? under.children[0] : undefined;
    const caption = img.properties.title ? [text(img.properties.title)] : italics?.children;
    if (!caption) return;
    if (!img.properties.title) parent.children.splice(index + 1, after - index);
    delete img.properties.title;
    const id = takeId(caption);
    parent.children[index] = element('figure', { className: ['figure', 'shot'], ...id }, [img, element('figcaption', {}, caption)]);
    return SKIP;
  });
  // A paragraph such as *Table: What each cache keeps* after a table is that table's caption.
  visit(tree, 'element', (node, index, parent) => {
    if (node.tagName !== 'p') return;
    const [only, ...rest] = node.children;
    if (rest.length || only?.tagName !== 'em' || !/^Table: /.test(textOf(only))) return;
    let before = index - 1;
    while (parent.children[before]?.type === 'text') before--;
    const table = parent.children[before];
    if (table?.tagName !== 'table') throw new Error(`The caption "${textOf(only)}" does not follow a table.`);
    only.children[0].value = only.children[0].value.replace(/^Table: /, '');
    const { stack, ...id } = takeId(only.children);
    if (stack) labelCells(table);
    parent.children.splice(before, index - before + 1, element('figure', { className: ['figure', 'tabular', ...(stack ? ['stack'] : [])], ...id }, [table, element('figcaption', {}, only.children)]));
    return before + 1;
  });
  const names = new Map(), jobs = [];
  let pictures = 0, tables = 0, videos = 0;
  visit(tree, 'element', node => {
    if (node.tagName !== 'figure' || !has(node, 'figure')) return;
    const name = has(node, 'tabular') ? `Table ${++tables}` : has(node, 'video') ? `Video ${++videos}` : `Figure ${++pictures}`;
    if (node.properties.id) names.set(node.properties.id, name);
    const caption = node.children.find(child => child.tagName === 'figcaption'), panel = wrap('panel', node.children.filter(child => child !== caption));
    if (node.properties.dataDraw) jobs.push(drawing(node.properties.dataDraw).then(value => { const first = panel.children.findIndex(child => child.tagName === 'details'); panel.children.splice(first < 0 ? panel.children.length : first, 0, { type: 'raw', value }); }));
    if (node.properties.dataVideo) jobs.push(film(node.properties.dataVideo).then(parts => { panel.children = parts; }));
    caption?.children.unshift(element('b', { className: ['no'] }, [text(name)]), text(' '));
    node.children = caption ? [panel, caption] : [panel];
    return SKIP;
  });
  visit(tree, 'element', node => {
    if (node.tagName !== 'a' || textOf(node).trim() || !/^#(fig|table|video)-/.test(node.properties.href ?? '')) return;
    const name = names.get(node.properties.href.slice(1));
    if (!name) throw new Error(`A link points to "${node.properties.href}", but no figure, table or video has that id.`);
    node.properties.className = ['ref'];
    node.children = [text(name.replace(' ', '\u00a0'))];
  });
  await Promise.all(jobs);
}

/**
 * A link that leaves the page opens in a new tab, so the reader keeps their place. Links within the page and mail addresses do not.
 * A notebook kept on this site is a download, which needs no tab: a new one would stay empty.
 */
function newTabs(tree) {
  visit(tree, 'element', node => {
    const { href } = node.properties;
    if (node.tagName !== 'a' || !href || /^(#|mailto:|tel:)/.test(href)) return;
    Object.assign(node.properties, /^\/.+\.ipynb$/.test(href) ? { download: true } : { target: '_blank', rel: ['noopener'] });
  });
}

/** Tidies a post: marks saved output, numbers figures, keeps wide tables scrollable, loads outside images late and opens links in a new tab. */
export function rehypePost() {
  return async tree => {
    // Headings printed by a program are not sections of the post, so they stay out of the contents list.
    visit(tree, 'element', node => {
      if (!has(node, 'cell-output')) return;
      visit(node, 'element', child => {
        if (/^h[1-6]$/.test(child.tagName)) child.properties = { ...child.properties, className: ['output-heading'] }, (child.tagName = 'p');
      });
      node.properties = { className: ['output', ...classes(node).filter(c => c.startsWith('cell-output-')).map(c => c.replace('cell-', ''))], role: 'group', ariaLabel: 'Output' };
      visit(node, 'element', child => { if (child.tagName === 'pre' && inColumns(textOf(child))) child.properties.className = [...classes(child), 'columns']; });
      node.children = [wrap('output-body', node.children)];
      return SKIP;
    });
    // ```text printed: what the code above it printed.
    visit(tree, 'element', (node, index, parent) => {
      if (!has(node, 'printed')) return;
      parent.children[index] = wrap('output', [wrap('output-body', [node])], { role: 'group', ariaLabel: 'Output' });
      return SKIP;
    });
    // The page title is the only main heading, so a post that uses # for its sections moves down one level.
    let top = false;
    visit(tree, 'element', node => { if (node.tagName === 'h1') top = true; });
    if (top) visit(tree, 'element', node => { if (/^h[1-5]$/.test(node.tagName)) node.tagName = `h${+node.tagName[1] + 1}`; });
    await figures(tree);
    newTabs(tree);
    // Before the tables are wrapped, because their contents are skipped below.
    visit(tree, 'element', node => { if (node.tagName === 'img' && /^https?:/.test(node.properties.src ?? '')) Object.assign(node.properties, { loading: 'lazy', decoding: 'async', referrerPolicy: 'no-referrer' }); });
    // A table in the text that is too wide for a phone shows its rows as blocks there. One with a caption says so itself, and saved output stays as it was printed.
    const rows = new Set();
    visit(tree, 'element', node => {
      if (has(node, 'output') || node.tagName === 'figure') return SKIP;
      if (node.tagName === 'table' && crowded(node)) { labelCells(node); rows.add(node); }
    });
    visit(tree, 'element', node => { if (node.tagName === 'th' && !textOf(node).trim()) { node.tagName = 'td'; delete node.properties.scope; } }); // the empty corner of a table heads nothing
    visit(tree, 'element', (node, index, parent) => {
      if (node.tagName === 'table' && !(parent.type === 'element' && has(parent, 'table'))) {
        // A table of short values, such as df.head(), stays compact with one line per row.
        let short = true;
        visit(node, 'element', cell => { if (/^t[hd]$/.test(cell.tagName) && textOf(cell).length > 60) short = false; });
        if (short) markNumbers(node);
        parent.children[index] = wrap(`table${short && node.children.length ? ' data' : ''}${rows.has(node) ? ' rows' : ''}`, [node], { tabIndex: 0, role: 'group', ariaLabel: 'Table' });
        return SKIP;
      }
      if (node.tagName === 'a' && /^https?:\/\//.test(textOf(node))) { address(node); return SKIP; }
      if (/^h[2-6]$/.test(node.tagName)) {
        // A space before an empty anchor, as in `## Title <span id="old"></span>`, would end up in the heading's address.
        for (let i = node.children.length - 1; i > 0 && !textOf(node.children[i]).trim(); i--) if (node.children[i - 1].type === 'text') { node.children[i - 1].value = node.children[i - 1].value.trimEnd(); break; }
        const text = textOf(node), old = oldId(text);
        if (old && old !== newId(text)) node.children.unshift({ type: 'element', tagName: 'span', properties: { id: old }, children: [] });
      }
      if (node.tagName === 'p') {
        const inside = node.children.filter(child => child.type !== 'text' || child.value.trim());
        if (inside.length === 1 && inside[0].tagName === 'em') node.properties.className = ['caption'];
        if (inside.length === 2 && inside.every(child => child.tagName === 'img')) node.properties.className = ['pair'];
      }
      if (has(node, 'map')) {
        // The names are listed under the map, numbered like its pins.
        const places = JSON.parse(node.properties.dataPoints);
        parent.children.splice(index + 1, 0, { type: 'element', tagName: 'ol', properties: { className: ['places'] }, children: places.map(({ name }) => ({ type: 'element', tagName: 'li', properties: {}, children: [{ type: 'text', value: name }] })) });
      }
      // The width of the text column, so the browser can pick the right file.
      if (node.tagName === 'img' && !/^(https?:|\/)/.test(node.properties.src ?? '')) node.properties.sizes = '(min-width: 49rem) 42rem, calc(100vw - 2.5rem)';
      if (node.tagName === 'img' && node.properties.src === 'None') { parent.children[index] = { type: 'text', value: '' }; return SKIP; }
    });
    frame(tree);
  };
}
