import { visit, SKIP } from 'unist-util-visit';

const classes = node => [].concat(node.properties?.className ?? node.properties?.class ?? []).join(' ').split(' ');
const has = (node, name) => node.type === 'element' && classes(node).includes(name);
const wrap = (className, children, extra = {}) => ({ type: 'element', tagName: 'div', properties: { className: [className], ...extra }, children });

const LANGUAGES = { python: 'Python', bash: 'Terminal', sh: 'Terminal', js: 'JavaScript', javascript: 'JavaScript', ts: 'TypeScript', typescript: 'TypeScript', json: 'JSON', yaml: 'YAML', html: 'HTML', css: 'CSS', sql: 'SQL' };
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
/** Output that lines up in columns, such as df.info(), must not wrap. */
const inColumns = text => text.split('\n').filter(line => /\S {3,}\S/.test(line)).length > 2;

/** Tidies a post: marks saved output, keeps wide tables scrollable and loads outside images late. */
export function rehypePost() {
  return tree => {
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
    // The page title is the only main heading, so a post that uses # for its sections moves down one level.
    let top = false;
    visit(tree, 'element', node => { if (node.tagName === 'h1') top = true; });
    if (top) visit(tree, 'element', node => { if (/^h[1-5]$/.test(node.tagName)) node.tagName = `h${+node.tagName[1] + 1}`; });
    visit(tree, 'element', (node, index, parent) => {
      if (node.tagName === 'table' && !(parent.type === 'element' && has(parent, 'table'))) {
        // A table of short values, such as df.head(), stays compact with one line per row.
        let short = true;
        visit(node, 'element', cell => { if (/^t[hd]$/.test(cell.tagName) && textOf(cell).length > 60) short = false; });
        parent.children[index] = wrap(short && node.children.length ? 'table data' : 'table', [node], { tabIndex: 0, role: 'region', ariaLabel: 'Table' });
        return SKIP;
      }
      if (/^h[2-6]$/.test(node.tagName)) {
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
      if (node.tagName === 'img' && /^https?:/.test(node.properties.src ?? '')) Object.assign(node.properties, { loading: 'lazy', decoding: 'async', referrerPolicy: 'no-referrer' });
      if (node.tagName === 'img' && node.properties.src === 'None') { parent.children[index] = { type: 'text', value: '' }; return SKIP; }
    });
    frame(tree);
  };
}
