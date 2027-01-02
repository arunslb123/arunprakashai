// The figures that a reader works in "ImageNet in 2027". The post holds a still example of each, and these put the working one in its place.
import { look } from './look';

for (const [name, work] of Object.entries({ look })) {
  for (const figure of document.querySelectorAll<HTMLElement>(`[data-demo="imagenet:${name}"]`)) work(figure);
}
