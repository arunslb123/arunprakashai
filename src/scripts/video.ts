// Videos in a post, made with videos/kit. They play with the browser's own controls. This adds a large play button, loads the
// first picture only when it is near, lets a reader go to a step, offers the next video at the end, and plays one at a time.

const narrow = matchMedia('(max-width: 40rem)');
const videos = [...document.querySelectorAll<HTMLVideoElement>('.figure.video video')];

const poster = (video: HTMLVideoElement) => { video.poster = (narrow.matches ? video.dataset.tall : video.dataset.poster)!; };
const near = new IntersectionObserver(entries => {
  for (const { target, isIntersecting } of entries) if (isIntersecting) { poster(target as HTMLVideoElement); near.unobserve(target); }
}, { rootMargin: '800px 0px' });

/** The pressed button is gone or far away now, so the keyboard goes to the video, where Space stops it. */
const play = (video: HTMLVideoElement) => { video.controls = true; video.focus({ preventScroll: true }); void video.play(); };

for (const [i, video] of videos.entries()) {
  const panel = video.closest('.panel')!, steps = [...panel.querySelectorAll<HTMLButtonElement>('.steps button')], starts = steps.map(step => Number(step.dataset.at));
  const seconds = Number(video.dataset.seconds), start = document.createElement('button');
  start.type = 'button';
  start.className = 'start';
  start.textContent = `Play “${video.dataset.title}”, ${seconds} seconds`;
  start.addEventListener('click', () => play(video));
  video.after(start);
  video.controls = false; // they come with the first play, so they don't cover the picture
  near.observe(video);

  const next = videos[i + 1], onward = document.createElement('button');
  if (next) {
    onward.type = 'button';
    onward.className = 'next';
    onward.textContent = `Next video: ${next.dataset.title}`;
    onward.addEventListener('click', () => { next.scrollIntoView({ block: 'center', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' }); play(next); });
    video.addEventListener('ended', () => video.after(onward));
  }

  const mark = () => {
    const now = video.currentTime + 0.15, at = video.paused && !video.currentTime ? -1 : Math.max(0, starts.findLastIndex(time => time <= now));
    steps.forEach((step, i) => { if (i === at) step.setAttribute('aria-current', 'step'); else step.removeAttribute('aria-current'); });
  };
  steps.forEach((step, i) => step.addEventListener('click', () => {
    const go = () => { video.currentTime = i ? starts[i] : 0; };
    // a video that has not been loaded yet can't jump: play first, then go there
    if (video.readyState) go(); else video.addEventListener('loadedmetadata', go, { once: true });
    void video.play();
  }));
  video.addEventListener('play', () => { start.remove(); onward.remove(); video.controls = true; for (const other of videos) if (other !== video) other.pause(); mark(); });
  for (const event of ['timeupdate', 'seeked', 'pause'] as const) video.addEventListener(event, mark);
}

// A phone that is turned gets the film for its new width, unless this one is already playing.
narrow.addEventListener('change', () => { for (const video of videos) { if (video.poster) poster(video); if (!video.readyState) video.load(); } });
