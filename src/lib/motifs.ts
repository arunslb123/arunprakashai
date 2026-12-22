// Cover drawings. Each motif fills the band y 60 to 460 of a 1200 x 630 canvas and
// returns the points of a line that starts on the ONE yellow part and leaves the drawing
// at the bottom, where the caption sits. Nothing else in a cover may be yellow.
import { charts } from './motifs/charts';
import { code } from './motifs/code';
import { learning } from './motifs/learning';
import { models } from './motifs/models';
import { shelves } from './motifs/shelves';

export { INK, WHITE, YELLOW } from './motifs/pen';
export const MOTIFS = { ...models, ...code, ...charts, ...learning, ...shelves };
export type MotifName = keyof typeof MOTIFS;
export const MOTIF_NAMES = Object.keys(MOTIFS) as [MotifName, ...MotifName[]];
