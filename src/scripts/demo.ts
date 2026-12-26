// Small helpers for the figures that a reader works. Their look is in src/styles/article.css, under [data-demo].
// Each such figure is a still example in the post, so that it also makes sense without scripts. Its script puts the working one in its place.

/** An element with a class and a text. */
export function make<K extends keyof HTMLElementTagNameMap>(tag: K, className = '', text = '') {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.textContent = text;
  if (element instanceof HTMLButtonElement) element.type = 'button';
  return element;
}

/** A row of buttons of which one is pressed. */
export function choices<T extends string>(label: string, options: readonly (readonly [value: T, name: string, ...unknown[]])[], start: T, pick: (value: T) => void) {
  const row = make('div', 'choices');
  row.setAttribute('role', 'group');
  row.setAttribute('aria-label', label);
  const buttons = options.map(([value, name]) => {
    const button = make('button', '', name);
    button.setAttribute('aria-pressed', String(value === start));
    button.addEventListener('click', () => {
      for (const other of buttons) other.setAttribute('aria-pressed', String(other === button));
      pick(value);
    });
    return button;
  });
  row.append(...buttons);
  return row;
}

/** A slider over a list of values, with the chosen one beside it. */
export function slider<T>(label: string, values: readonly T[], start: number, say: (value: T) => string, pick: (value: T, index: number) => void) {
  const row = make('div', 'slide'), input = make('input'), output = make('output');
  Object.assign(input, { type: 'range', min: '0', max: String(values.length - 1), step: '1', value: String(start) });
  input.setAttribute('aria-label', label);
  const show = () => {
    const index = Number(input.value);
    input.setAttribute('aria-valuetext', (output.textContent = say(values[index])));
    return index;
  };
  input.addEventListener('input', () => { const index = show(); pick(values[index], index); });
  show();
  row.append(input, output);
  return row;
}

/** The lines of controls at the top of a figure: a name and what the reader sets. */
export function settings(...rows: [name: string, control: HTMLElement][]) {
  const grid = make('div', 'settings');
  for (const [text, control] of rows) {
    const name = make('span', 'name', text);
    name.setAttribute('aria-hidden', 'true'); // the control has the same name for a screen reader
    grid.append(name, control);
  }
  return grid;
}

/** Runs `then` once, when the element comes near the screen. */
export function near(target: Element, then: () => void, options: IntersectionObserverInit = { rootMargin: '600px' }) {
  const watch = new IntersectionObserver(entries => { if (entries.some(entry => entry.isIntersecting)) { watch.disconnect(); then(); } }, options);
  watch.observe(target);
}

/** Whether the reader has asked for less movement. */
export const calm = matchMedia('(prefers-reduced-motion: reduce)');
export const wait = (time: number) => new Promise(done => setTimeout(done, time));
