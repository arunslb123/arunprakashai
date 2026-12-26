// Small helpers for a post. The page reads fine without any of them.

const COPY = '<svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M5.5 5.5h8v8h-8z"/><path d="M10.5 5.5v-3h-8v8h3"/></svg>';

/** A button under long code or output that shows the rest of it, or folds it again. */
function foldable(box: HTMLElement, body: HTMLElement, more: string, less: string) {
  const button = document.createElement('button');
  button.className = 'fold';
  button.type = 'button';
  const set = (open: boolean) => {
    box.classList.toggle('open', open);
    button.textContent = open ? less : more;
    button.setAttribute('aria-expanded', String(open));
  };
  button.addEventListener('click', () => {
    const open = !box.classList.contains('open');
    body.scrollTop = 0;
    set(open);
    if (!open && box.getBoundingClientRect().top < 0) box.scrollIntoView({ block: 'start' });
  });
  // "Find in page" and the keyboard can move folded text, so open it when that happens.
  body.addEventListener('scroll', () => { if (body.scrollTop > 0) set(true); });
  box.classList.add('folds');
  set(false);
  box.append(button);
}

for (const box of document.querySelectorAll<HTMLElement>('.code')) {
  const pre = box.querySelector<HTMLElement>('pre')!, button = document.createElement('button');
  button.className = 'copy';
  button.type = 'button';
  const label = (text: string) => { button.innerHTML = COPY; button.append(text); button.classList.toggle('idle', text === 'Copy'); };
  label('Copy');
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(pre.textContent!);
      label('Copied');
    } catch {
      label('Press Ctrl or Cmd + C');
      getSelection()?.selectAllChildren(pre);
    }
    setTimeout(() => label('Copy'), 2000);
  });
  box.querySelector('.code-bar')!.append(button);
  if (box.classList.contains('long')) foldable(box, pre, `Show all ${box.dataset.lines} lines`, 'Show fewer lines');
}

for (const output of document.querySelectorAll<HTMLElement>('.output')) {
  const body = output.querySelector<HTMLElement>('.output-body')!;
  // Output that does not scroll sideways needs no Tab stop, and must not be a scroller: the browser gives those one too.
  for (const pre of output.querySelectorAll<HTMLElement>('pre')) if (pre.scrollWidth <= pre.clientWidth + 1) { pre.removeAttribute('tabindex'); pre.style.overflow = 'visible'; }
  // Folding is only worth a button when it hides a fair amount.
  if (body.scrollHeight <= body.clientHeight + 160) output.classList.add('open');
  else foldable(output, body, 'Show all output', 'Show less output');
}

/** A link to something folded, such as one episode, opens it. */
const unfold = () => {
  const target = document.getElementById(decodeURIComponent(location.hash.slice(1))), folded = target?.closest('details');
  if (folded && !folded.open) { folded.open = true; target!.scrollIntoView(); }
};
addEventListener('hashchange', unfold);
unfold();

const contents = document.querySelector<HTMLElement>('.contents');
if (contents) {
  // On a wide screen the list is always open; on a small one it starts closed.
  const small = matchMedia('(max-width: 64rem)'), fit = () => { contents.querySelector('details')!.open = !small.matches; };
  fit();
  small.addEventListener('change', fit);
  const list = contents.querySelector<HTMLElement>('details > ol')!, sections = [...list.children] as HTMLElement[];
  const links = [...contents.querySelectorAll<HTMLAnchorElement>('a')];
  const places = links.map(link => document.getElementById(decodeURIComponent(link.hash.slice(1)))!);
  let current: HTMLAnchorElement | undefined, waiting = false;
  /** Marks the section on screen, and fills the line beside the list down to it. */
  const mark = () => {
    waiting = false;
    const line = innerHeight * 0.25, tops = places.map(place => place.getBoundingClientRect().top);
    const passed = tops.filter(top => top < line).length;
    const next = passed ? links[passed - 1] : undefined; // nothing is marked before the first section
    if (next !== current) {
      current?.removeAttribute('aria-current');
      current = next;
      next?.setAttribute('aria-current', 'true');
      const here = sections.findIndex(section => section.contains(next ?? null));
      sections.forEach((section, i) => { section.classList.toggle('here', i === here); section.classList.toggle('past', i < here); });
      if (next && contents.scrollHeight > contents.clientHeight) contents.scrollTo({ top: next.getBoundingClientRect().top - list.getBoundingClientRect().top - contents.clientHeight / 2 });
    }
    const here = sections.findIndex(section => section.classList.contains('here'));
    if (here < 0) { list.style.setProperty('--read', '0px'); return; }
    const top = (section?: HTMLElement) => document.getElementById(decodeURIComponent(section?.querySelector('a')?.hash.slice(1) ?? ''))?.getBoundingClientRect().top;
    const from = top(sections[here])!, to = top(sections[here + 1]) ?? document.querySelector('.prose')!.getBoundingClientRect().bottom;
    const start = sections[here].offsetTop, height = sections[here + 1] ? sections[here].offsetHeight : 0;
    list.style.setProperty('--read', `${Math.round(start + height * Math.max(0, Math.min(1, (line - from) / (to - from))))}px`);
  };
  list.classList.add('tracked');
  addEventListener('scroll', () => { if (!waiting) { waiting = true; requestAnimationFrame(mark); } }, { passive: true });
  mark();
}

// Drawings that move.
const moving = document.querySelectorAll<HTMLElement>('.drawing.moving');
if (moving.length) import('./play').then(({ playDrawings }) => playDrawings(moving));

// Maps load only when a reader gets near one.
const maps = document.querySelectorAll<HTMLElement>('.map');
if (maps.length) {
  const near = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      near.unobserve(entry.target);
      import('./map').then(({ drawMap }) => drawMap(entry.target as HTMLElement));
    }
  }, { rootMargin: '400px' });
  maps.forEach(map => near.observe(map));
}

// A wide picture is hard to read on a phone, so it opens at full size. This runs last: folding looks for pictures that stand on their own.
for (const img of document.querySelectorAll<HTMLImageElement>('.prose img[srcset]')) {
  if (img.closest('a, .pair, .panel:has(.drawing)') || Number(img.getAttribute('width')) <= 2.5 * img.clientWidth) continue;
  const link = document.createElement('a');
  link.href = img.src;
  link.target = '_blank';
  img.replaceWith(link);
  link.append(img);
}
