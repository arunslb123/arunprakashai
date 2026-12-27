// The three figures of "glm-5-4-loop" that a reader works. The post holds a still example of each, and these put the working one in its place.
import { answers } from './answers';
import { knob } from './knob';
import { look } from './look';

for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="loop"]')) answers(figure);
for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="loop:toy"]')) look(figure);
for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="loop:knob"]')) knob(figure);
