/** The same tidy-up for post text and for what a reader types: no capitals, accents or curly quotes. */
export const searchable = (text: string) => text.toLowerCase().normalize('NFD').replace(/\p{M}/gu, '').replace(/[\u2018\u2019]/g, "'").replace(/["\u201C\u201D]/g, '');
