// The figures that a reader works in "PyTorch from zero, 2". The post holds a still example of each, and these put the working one in its place.
import { bump } from './bump';
import { draw } from './draw';
import { penalty } from './penalty';
import { scores } from './scores';

for (const [name, work] of Object.entries({ penalty, bump, scores, draw })) {
  for (const figure of document.querySelectorAll<HTMLElement>(`[data-demo="torch2:${name}"]`)) work(figure);
}
