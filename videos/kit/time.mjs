import { clamp } from './sheet.mjs';

const ease = p => (p < 0.5 ? 2 * p * p : 1 - 2 * (1 - p) ** 2);

/** What a scene asks about the time. Steps and cues are counted from 0; cue 0 is where the step starts, and each "|" in its text is the next one. */
export class Clock {
  constructor(steps, t) { this.steps = steps; this.t = t; }
  /** The step that is on now. */
  get step() { let now = 0; this.steps.forEach((step, i) => { if (this.t >= step.at) now = i; }); return now; }
  time(step, cue = 0) {
    const { cues } = this.steps[step] ?? {};
    if (!cues || cues[cue] === undefined) throw new Error(`There is no cue ${cue} in step ${step}.`);
    return cues[cue];
  }
  /** Goes from 0 to 1 in `seconds`, starting `late` seconds after a cue, and stays at 1. */
  on(step, cue = 0, seconds = 0.5, late = 0) { return ease(clamp((this.t - this.time(step, cue) - late) / seconds)); }
  /** The same, from 1 to 0. */
  off(step, cue = 0, seconds = 0.4, late = 0) { return 1 - this.on(step, cue, seconds, late); }
  /** There between two cues: show([0, 1], [2, 0]). */
  show(from, to, seconds = 0.4) { return this.on(from[0], from[1], seconds) * this.off(to[0], to[1], seconds); }
}
