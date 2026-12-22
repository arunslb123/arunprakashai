import { visit, SKIP } from 'unist-util-visit';

const classes = node => [].concat(node.properties?.className ?? node.properties?.class ?? []).join(' ').split(' ');
const has = (node, name) => node.type === 'element' && classes(node).includes(name);
const wrap = (className, children, extra = {}) => ({ type: 'element', tagName: 'div', properties: { className: [className], ...extra }, children });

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
      node.children = [wrap('output-body', node.children)];
      return SKIP;
    });
    // The page title is the only main heading, so a post that uses # for its sections moves down one level.
    let top = false;
    visit(tree, 'element', node => { if (node.tagName === 'h1') top = true; });
    if (top) visit(tree, 'element', node => { if (/^h[1-5]$/.test(node.tagName)) node.tagName = `h${+node.tagName[1] + 1}`; });
    visit(tree, 'element', (node, index, parent) => {
      if (node.tagName === 'table' && !(parent.type === 'element' && has(parent, 'table'))) {
        parent.children[index] = wrap('table', [node], { tabIndex: 0, role: 'region', ariaLabel: 'Table' });
        return SKIP;
      }
      if (node.tagName === 'img' && /^https?:/.test(node.properties.src ?? '')) Object.assign(node.properties, { loading: 'lazy', decoding: 'async', referrerPolicy: 'no-referrer' });
      if (node.tagName === 'img' && node.properties.src === 'None') { parent.children[index] = { type: 'text', value: '' }; return SKIP; }
    });
  };
}
