// The figures that a reader works in "ImageNet in 2027". The post holds a still example of each, and these put the working one in its place.
import { budget } from './budget';
import { grow } from './grow';
import { look } from './look';

for (const [name, work] of Object.entries({ budget, grow, look })) {
  for (const figure of document.querySelectorAll<HTMLElement>(`[data-demo="imagenet:${name}"]`)) work(figure);
}
