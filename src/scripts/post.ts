// Small helpers for a post. The page reads fine without any of them.

for (const block of document.querySelectorAll<HTMLElement>('.prose > .astro-code')) {
  const box = document.createElement('div'), button = document.createElement('button');
  box.className = 'code';
  button.className = 'copy';
  button.type = 'button';
  button.textContent = 'Copy';
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(block.innerText);
      button.textContent = 'Copied';
    } catch {
      button.textContent = 'Press Ctrl or Cmd + C';
      getSelection()?.selectAllChildren(block);
    }
    setTimeout(() => (button.textContent = 'Copy'), 2000);
  });
  block.replaceWith(box);
  box.append(block, button);
}

for (const output of document.querySelectorAll<HTMLElement>('.output')) {
  const body = output.querySelector<HTMLElement>('.output-body')!;
  if (body.scrollHeight <= body.clientHeight + 40) {
    output.classList.add('open');
    continue;
  }
  body.tabIndex = 0;
  const button = document.createElement('button');
  button.className = 'more-output';
  button.type = 'button';
  const label = () => {
    const open = output.classList.contains('open');
    button.textContent = open ? 'Show less output' : 'Show all output';
    button.setAttribute('aria-expanded', String(open));
  };
  button.addEventListener('click', () => {
    const closing = output.classList.contains('open');
    output.classList.toggle('open');
    label();
    if (closing) output.scrollIntoView({ block: 'nearest' });
  });
  label();
  output.append(button);
}

const contents = document.querySelector<HTMLElement>('.contents');
if (contents) {
  if (matchMedia('(max-width: 60rem)').matches) contents.querySelector('details')!.open = false;
  const links = [...contents.querySelectorAll<HTMLAnchorElement>('a')];
  const places = links.map(link => document.getElementById(decodeURIComponent(link.hash.slice(1)))!);
  let current: HTMLAnchorElement | undefined, waiting = false;
  const mark = () => {
    waiting = false;
    const passed = places.filter(place => place.getBoundingClientRect().top < innerHeight * 0.25).length;
    const next = links[Math.max(0, passed - 1)];
    if (next === current) return;
    current?.removeAttribute('aria-current');
    (current = next).setAttribute('aria-current', 'true');
    const top = next.offsetTop - contents.clientHeight / 2;
    if (contents.scrollHeight > contents.clientHeight) contents.scrollTo({ top });
  };
  addEventListener('scroll', () => { if (!waiting) { waiting = true; requestAnimationFrame(mark); } }, { passive: true });
  mark();
}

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
