// A square to draw a digit in, and what a network gets to see of it: a picture of 28 × 28 grey values, made the way the MNIST digits were made.
// Used by torch2:draw and torch3:draw. The arithmetic (picture, middle, moved) runs without a page, so that it can be checked in node.
//
//   const square = pad('Draw a digit', () => {
//     const grey = square.picture({ middle: true });   // 784 numbers, row by row: 0 is empty paper, 1 is full ink. This is what the network gets.
//     paint(canvas, grey);                             // shows them as 28 × 28 squares
//   });
//   box.append(square.element);                        // a <canvas>. It fills the width of its parent and stays square.
//   square.show(grey);                                 // puts a ready picture on the square. The first new stroke wipes it.
//   moved(grey, 4, 0);                                 // the same picture 4 squares further right. What leaves the picture is lost.

/** The pictures have 28 rows of 28 grey values. */
export const SIDE = 28;
/** The digit itself fits into a box of 20 × 20, and its centre of mass lies in the middle of square 14 (counted from 0), as in MNIST. */
const BOX = 20, MIDDLE = 14.5;
/** How thick the pen is, and how wide its soft edge, in squares of the picture. Chosen so that a drawn digit holds about as much ink as one of MNIST. */
const PEN = 2.5, SOFT = 1.5;

/** One stroke: the points that the pen went through, from 0 to 28 in both directions. */
export type Stroke = [x: number, y: number][];
/** 784 grey values, row by row. 0 is empty paper, 1 is full ink. */
export type Picture = Float32Array;

/** How dark each of the 28 × 28 squares gets when a pen with a soft edge goes through these points. */
function ink(strokes: readonly Stroke[]): Picture {
  const grey: Picture = new Float32Array(SIDE * SIDE), reach = (PEN + SOFT) / 2;
  for (const stroke of strokes) {
    for (let i = 0; i < stroke.length; i++) {
      const [ax, ay] = stroke[Math.max(0, i - 1)], [bx, by] = stroke[i], dx = bx - ax, dy = by - ay, long = dx * dx + dy * dy;
      if (i === 0 && stroke.length > 1) continue;
      const left = Math.max(0, Math.floor(Math.min(ax, bx) - reach)), right = Math.min(SIDE - 1, Math.ceil(Math.max(ax, bx) + reach));
      const top = Math.max(0, Math.floor(Math.min(ay, by) - reach)), bottom = Math.min(SIDE - 1, Math.ceil(Math.max(ay, by) + reach));
      for (let row = top; row <= bottom; row++) {
        for (let column = left; column <= right; column++) {
          // how far the middle of this square is from the line between the two points
          const px = column + 0.5 - ax, py = row + 0.5 - ay, along = long ? Math.min(1, Math.max(0, (px * dx + py * dy) / long)) : 0;
          const away = Math.hypot(px - along * dx, py - along * dy), dark = Math.min(1, Math.max(0, (reach - away) / SOFT));
          if (dark > grey[row * SIDE + column]) grey[row * SIDE + column] = dark;
        }
      }
    }
  }
  return grey;
}

/** The centre of mass of a picture: the point on which it would balance if ink had weight. */
export function balance(grey: Picture): [x: number, y: number] {
  let sum = 0, x = 0, y = 0;
  grey.forEach((dark, i) => { sum += dark; x += dark * ((i % SIDE) + 0.5); y += dark * (Math.floor(i / SIDE) + 0.5); });
  return sum ? [x / sum, y / sum] : [MIDDLE, MIDDLE];
}

/** The strokes as a picture: where they were drawn, or (`middle`) made as large as the digits of MNIST and put where those are. The pen stays as thick as it was. */
export function picture(strokes: readonly Stroke[], { middle = true } = {}): Picture {
  const points = strokes.flat();
  if (!points.length) return new Float32Array(SIDE * SIDE);
  if (!middle) return ink(strokes);
  const xs = points.map(([x]) => x), ys = points.map(([, y]) => y), left = Math.min(...xs), top = Math.min(...ys), long = Math.max(Math.max(...xs) - left, Math.max(...ys) - top);
  const size = long > 1 ? Math.min(8, (BOX - PEN) / long) : 1; // a single dot stays a dot
  const place = (dx: number, dy: number) => strokes.map(stroke => stroke.map(([x, y]): [number, number] => [(x - left) * size + dx, (y - top) * size + dy]));
  const start = (SIDE - long * size) / 2, [x, y] = balance(ink(place(start, start)));
  return ink(place(start + MIDDLE - x, start + MIDDLE - y));
}

/** The picture moved by whole squares. What comes in is empty, what leaves is lost. */
export function moved(grey: Picture, right: number, down = 0): Picture {
  const out: Picture = new Float32Array(SIDE * SIDE);
  for (let row = 0; row < SIDE; row++) for (let column = 0; column < SIDE; column++) {
    const fromRow = row - down, from = column - right;
    if (fromRow >= 0 && fromRow < SIDE && from >= 0 && from < SIDE) out[row * SIDE + column] = grey[fromRow * SIDE + from];
  }
  return out;
}

/** A ready picture, moved by whole squares until it balances in the middle. */
export function middled(grey: Picture): Picture {
  const [x, y] = balance(grey);
  return moved(grey, Math.round(MIDDLE - x), Math.round(MIDDLE - y));
}

const INK = [20, 32, 74] as const; // --ink
/** Shows grey values as squares on a canvas: white for 0, the full colour for 1. Any square picture will do, such as one map of a convolution. */
export function paint(canvas: HTMLCanvasElement, values: ArrayLike<number>, colour: readonly [number, number, number] = INK, side = Math.round(Math.sqrt(values.length))) {
  const context = canvas.getContext('2d')!;
  if (canvas.width !== side || canvas.height !== side) canvas.width = canvas.height = side;
  canvas.style.imageRendering = 'pixelated';
  const image = context.createImageData(side, side);
  for (let i = 0; i < side * side; i++) {
    const dark = Math.min(1, Math.max(0, values[i]));
    for (let c = 0; c < 3; c++) image.data[i * 4 + c] = 255 + (colour[c] - 255) * dark;
    image.data[i * 4 + 3] = 255;
  }
  context.putImageData(image, 0, 0);
}

export interface Pad {
  /** The square to draw in, a <canvas>. Put it into a box that has the width you want. */
  element: HTMLCanvasElement;
  /** What the network gets. With `middle` it is made as large as an MNIST digit and put in the middle; without, it stays where it was drawn. */
  picture(options?: { middle?: boolean }): Picture;
  /** Puts a ready picture on the square instead of the strokes. */
  show(grey: Picture): void;
  /** Puts ready strokes on the square. */
  draw(strokes: Stroke[]): void;
  /** Empties the square. */
  clear(): void;
  /** Whether there is anything on it. */
  readonly empty: boolean;
  /** Whether the reader drew what is on it. */
  readonly drawn: boolean;
}

/**
 * A square to draw in with a mouse, a finger or a pen, and with the keyboard: the arrows move the pen, the space bar sets it down and lifts it.
 * `change` is called at every new point, at most once for each frame, and also after show(), draw() and clear().
 */
export function pad(label: string, change: () => void): Pad {
  const element = document.createElement('canvas'), context = element.getContext('2d')!;
  Object.assign(element.style, { display: 'block', width: '100%', aspectRatio: '1', background: '#fff', border: '1px solid var(--ink)', borderRadius: '3px', cursor: 'crosshair', touchAction: 'none', userSelect: 'none', webkitUserSelect: 'none' });
  element.tabIndex = 0;
  element.setAttribute('role', 'application');
  element.setAttribute('aria-label', `${label}. With the keyboard: the arrows move the pen, the space bar sets it down and lifts it.`);

  let strokes: Stroke[] = [], ready: Picture | undefined, frame = 0;
  let pointer: number | undefined, pen: [number, number] | undefined, down = false; // `pen` is where the keyboard holds the pen

  const strip = document.createElement('canvas'); // the ready picture, one pixel for each square
  function redraw() {
    frame = 0;
    const wide = element.clientWidth || 280, dots = Math.min(3, globalThis.devicePixelRatio || 1), size = Math.round(wide * dots), unit = size / SIDE;
    if (element.width !== size) element.width = element.height = size;
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, size, size);
    if (ready) {
      paint(strip, ready);
      context.imageSmoothingEnabled = false;
      context.drawImage(strip, 0, 0, size, size);
    }
    context.setTransform(unit, 0, 0, unit, 0, 0);
    Object.assign(context, { lineCap: 'round', lineJoin: 'round', lineWidth: PEN, strokeStyle: `rgb(${INK})`, fillStyle: `rgb(${INK})` });
    for (const stroke of strokes) {
      context.beginPath();
      context.moveTo(...stroke[0]);
      for (let i = 1; i < stroke.length; i++) { // round corners, for a line that looks drawn
        const [x, y] = stroke[i], [nextX, nextY] = stroke[i + 1] ?? stroke[i];
        context.quadraticCurveTo(x, y, (x + nextX) / 2, (y + nextY) / 2);
      }
      if (stroke.length === 1) context.lineTo(stroke[0][0] + 0.01, stroke[0][1]);
      context.stroke();
    }
    if (pen && document.activeElement === element) {
      context.beginPath();
      context.arc(...pen, PEN / 2 + 0.4, 0, Math.PI * 2);
      context.lineWidth = 0.35;
      context.stroke();
    }
  }
  const later = () => { frame ||= requestAnimationFrame(() => { redraw(); change(); }); };

  const begin = (point: [number, number]) => { ready = undefined; strokes.push([point]); later(); };
  const go = (point: [number, number]) => {
    const stroke = strokes.at(-1)!, [x, y] = stroke.at(-1)!;
    if (Math.hypot(point[0] - x, point[1] - y) > 0.2) { stroke.push(point); later(); }
  };
  const at = (event: PointerEvent): [number, number] => {
    const box = element.getBoundingClientRect(), inside = (value: number) => Math.min(SIDE, Math.max(0, value * SIDE));
    return [inside((event.clientX - box.left) / box.width), inside((event.clientY - box.top) / box.height)];
  };
  element.addEventListener('pointerdown', event => {
    if (pointer !== undefined || event.button) return;
    pointer = event.pointerId;
    pen = undefined;
    down = false;
    element.setPointerCapture(pointer);
    begin(at(event));
  });
  element.addEventListener('pointermove', event => {
    if (event.pointerId !== pointer) return;
    const all = event.getCoalescedEvents?.() ?? [];
    for (const one of all.length ? all : [event]) go(at(one));
  });
  for (const name of ['pointerup', 'pointercancel'] as const) element.addEventListener(name, event => { if (event.pointerId === pointer) pointer = undefined; });

  const steps: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  element.addEventListener('keydown', event => {
    const step = steps[event.key];
    if (!step && event.key !== ' ') return;
    event.preventDefault();
    pen ??= [SIDE / 2, SIDE / 2];
    if (step) {
      const inside = (value: number) => Math.min(SIDE - 2, Math.max(2, value));
      pen = [inside(pen[0] + step[0]), inside(pen[1] + step[1])];
      if (down) go(pen);
    } else if ((down = !down)) begin(pen);
    later();
  });
  for (const name of ['focus', 'blur'] as const) element.addEventListener(name, () => { frame ||= requestAnimationFrame(redraw); });
  new ResizeObserver(() => { if (!frame) redraw(); }).observe(element);

  const set = (next: Stroke[], grey?: Picture) => { strokes = next; ready = grey; down = false; pen = undefined; redraw(); change(); };
  return {
    element,
    picture: ({ middle = true } = {}) => ready ? (middle ? middled(ready) : ready) : picture(strokes, { middle }),
    show: grey => set([], grey),
    draw: next => set(next),
    clear: () => set([]),
    get empty() { return !ready && !strokes.length; },
    get drawn() { return strokes.length > 0; },
  };
}
