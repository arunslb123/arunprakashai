// The figures that a reader works in "PyTorch from zero, 3". The post holds a still example of each, and these put the working one in its place.
import { draw } from './draw';
import { filter } from './filter';
import { town } from './town';

for (const [name, work] of Object.entries({ filter, draw, town })) {
  for (const figure of document.querySelectorAll<HTMLElement>(`[data-demo="torch3:${name}"]`)) work(figure);
}
