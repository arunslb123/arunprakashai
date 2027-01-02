// data-demo="imagenet:look": the reader shows a photo to the small network that we trained on ImageNet. It runs here in the browser, and the photo stays on the device.
// The post holds a still example, and this puts the working one in its place. The network is fetched when the reader picks a first picture.
import { make } from '../demo';

const NET = '/data/imagenet/small.bin', SIDE = 160, SHARE = 0.875;
type Told = { id: number; top?: { name: string; share: number }[]; time?: number };
const percent = (share: number) => (share >= 0.995 ? 'over 99%' : share < 0.005 ? 'under 1%' : `${Math.round(share * 100)}%`);

/** The middle square of a picture as SIDE × SIDE dots. Halving it step by step keeps thin lines. */
function dots(picture: ImageBitmap | HTMLImageElement) {
  const wide = 'naturalWidth' in picture ? picture.naturalWidth : picture.width, high = 'naturalHeight' in picture ? picture.naturalHeight : picture.height;
  let size = Math.min(wide, high) * SHARE, from: CanvasImageSource = picture, x = (wide - size) / 2, y = (high - size) / 2;
  for (;;) {
    const next = size / 2 > SIDE ? Math.round(size / 2) : SIDE, sheet = make('canvas'), pen = (sheet.width = sheet.height = next, sheet.getContext('2d', { willReadFrequently: true })!);
    pen.imageSmoothingQuality = 'high';
    pen.drawImage(from, x, y, size, size, 0, 0, next, next);
    if (next === SIDE) return pen.getImageData(0, 0, SIDE, SIDE);
    from = sheet; size = next; x = y = 0;
  }
}

export function look(figure: HTMLElement) {
  const panel = figure.querySelector<HTMLElement>('.panel') ?? figure;
  const still = [...panel.querySelectorAll<HTMLImageElement>('.ready img')], sight = panel.querySelector<HTMLElement>('.sight')!, rows = [...panel.querySelectorAll('.bars li')];
  const note = panel.querySelector<HTMLElement>('.note')!, sheet = make('canvas');
  let worker: Worker | undefined, last = 0;

  sheet.width = sheet.height = SIDE;
  sheet.setAttribute('role', 'img');
  note.setAttribute('aria-live', 'polite');

  function told({ data }: MessageEvent<Told>) {
    if (data.id !== last) return;
    panel.classList.remove('busy');
    if (!data.top) { note.textContent = 'The network did not load. Please try again.'; return; }
    data.top.forEach(({ name, share }, i) => {
      rows[i].querySelector('p')!.textContent = name;
      rows[i].querySelector('.value')!.textContent = percent(share);
      rows[i].querySelector<HTMLElement>('.track i')!.style.width = `${(100 * share).toFixed(1)}%`;
    });
    note.textContent = `First guess: ${data.top[0].name}. That took ${(data.time! / 1000).toFixed(1)} seconds on your device.`;
  }

  function ask(picture: ImageBitmap | HTMLImageElement, name: string) {
    const seen = dots(picture);
    sheet.getContext('2d')!.putImageData(seen, 0, 0);
    sheet.setAttribute('aria-label', `${name}, as the network gets it: ${SIDE} by ${SIDE} dots`);
    if (!sheet.isConnected) sight.replaceChildren(sheet);
    if (!worker) {
      worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
      worker.addEventListener('message', told);
      worker.addEventListener('error', () => { worker = undefined; panel.classList.remove('busy'); note.textContent = 'The network did not load. Please try again.'; });
      note.textContent = 'Getting the network (3 MB) …';
    } else note.textContent = 'Looking …';
    panel.classList.add('busy');
    worker.postMessage({ id: ++last, from: NET, dots: seen.data, side: SIDE });
  }

  /* the ready pictures, and one of the reader's own */
  const row = panel.querySelector<HTMLElement>('.ready')!, press = (on?: Element) => { for (const b of row.querySelectorAll('button')) b.setAttribute('aria-pressed', String(b === on)); };
  still.forEach((image, i) => {
    const button = make('button');
    button.setAttribute('aria-pressed', String(!i));
    button.addEventListener('click', async () => { press(button); await image.decode().catch(() => {}); ask(image, image.alt); });
    image.replaceWith(button);
    button.append(image);
  });
  const own = make('label', 'act own', 'Your own photo'), file = make('input', 'unseen');
  Object.assign(file, { type: 'file', accept: 'image/*' });
  own.append(file);
  file.addEventListener('change', async () => {
    const photo = file.files?.[0];
    file.value = '';
    if (!photo) return;
    press();
    try { ask(await createImageBitmap(photo, { imageOrientation: 'from-image' }), 'Your photo'); } catch { note.textContent = 'Your browser can’t open this file. A JPEG or PNG works.'; }
  });
  row.append(own);
}
