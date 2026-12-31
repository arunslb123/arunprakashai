// The three figures of "PyTorch from zero, 1" that a reader works. The post holds a still example of each, and these put the working one in its place.
import { chain } from './chain';
import { dial } from './dial';
import { roll } from './roll';

for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="torch1:dial"]')) dial(figure);
for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="torch1:roll"]')) roll(figure);
for (const figure of document.querySelectorAll<HTMLElement>('[data-demo="torch1:chain"]')) chain(figure);
