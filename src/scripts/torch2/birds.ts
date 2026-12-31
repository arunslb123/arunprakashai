// The heads of the three kinds of penguins, by what tells them apart: the ring around the eye of an Adelie, the line under the chin of a chinstrap,
// the white patch over the eye of a gentoo and its orange bill.
export const KINDS = ['Adelie', 'Chinstrap', 'Gentoo'] as const;
export type Bird = (typeof KINDS)[number];

const BODY = 'M9 48C7 40 9 34 9 25C9 12 17 5 26 5C35 5 41 11 42 19C43 27 37 31 36 37C35.4 41 36.5 45 37.5 48Z';
const HEADS: Record<Bird, string> = {
  Adelie: `<path class="dark" d="${BODY}"/><path class="white" d="M35.6 36C29 38 25 43 24.500 48H37.500C36.500 45 35.200 41 35.600 36Z"/><path class="dark" d="M40.500 14.500L50 19.500C47 22 44 23 41.500 23Z"/><circle class="white" cx="32" cy="16.500" r="4"/><circle class="dark" cx="32" cy="16.500" r="2.100"/>`,
  Chinstrap: `<path class="white" d="${BODY}"/><path class="dark" d="M9 48C7 40 9 34 9 25C9 12 17 5 26 5C34 5 39.500 9 41.500 15C36 12.500 29 13 24 17C18.500 21.500 17.500 33 19 48Z"/><path class="thin" d="M20 24C24 32 32 32.500 38.500 29.500"/><path class="dark" d="M41 15L50 19.500C47 22 44 23 42 23Z"/><circle class="dark" cx="32" cy="18.500" r="2.200"/><path class="outline" d="${BODY}"/>`,
  Gentoo: `<path class="dark" d="${BODY}"/><path class="white" d="M35.600 36C29 38 25 43 24.500 48H37.500C36.500 45 35.200 41 35.600 36Z"/><path class="white" d="M20 6.300C25 4.500 31.500 5.500 34 9.500C35.500 12 34.500 14.500 31.500 14.500C28 14.500 24.500 12 20 6.300Z"/><path class="bill" d="M40.500 14.500L50.500 19.500C47 22 44 23 41.500 23Z"/><circle class="white" cx="32" cy="17.500" r="2.600"/><circle class="dark" cx="32" cy="17.500" r="1.700"/>`,
};
export const head = (bird: Bird) => `<svg class="bird" viewBox="4 2 48 46" width="42" height="40" aria-hidden="true">${HEADS[bird].replace(/(\.\d)00/g, '$1')}</svg>`;
