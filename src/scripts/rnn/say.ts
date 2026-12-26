// A number in words, one word per item, exactly like say() in the notebook of the post, which uses num2words.
// Works for whole numbers from 0 to 999,999,999,999.
export type Lang = 'en' | 'de' | 'fr';

const list = (words: string) => words.split(' ');
const EN = list('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen');
const EN_TENS = list('_ _ twenty thirty forty fifty sixty seventy eighty ninety');
const DE = list('null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn');
const DE_TENS = list('_ _ zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig');
const FR = list('zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize');
const FR_TENS = list('_ _ vingt trente quarante cinquante soixante');

/** The numbers 1 to 999. */
const SMALL: Record<Lang, (n: number) => string[]> = {
  en(n) {
    const rest = n % 100, one = rest % 10;
    return [
      ...(n > 99 ? [EN[Math.floor(n / 100)], 'hundred'] : []),
      ...(rest === 0 ? [] : rest < 20 ? [EN[rest]] : [EN_TENS[Math.floor(rest / 10)], ...(one ? [EN[one]] : [])]),
    ];
  },
  de(n) {
    const rest = n % 100, one = rest % 10, short = (digit: number) => (digit === 1 ? 'ein' : DE[digit]);
    return [
      ...(n > 99 ? [short(Math.floor(n / 100)), 'hundert'] : []),
      ...(rest === 0 ? [] : rest < 20 ? [DE[rest]] : [...(one ? [short(one), 'und'] : []), DE_TENS[Math.floor(rest / 10)]]),
    ];
  },
  fr(n) {
    const hundreds = Math.floor(n / 100), rest = n % 100;
    const teen = (k: number) => (k > 16 ? ['dix', FR[k - 10]] : [FR[k]]);
    const pair = () => {
      if (rest === 0) return [];
      if (rest < 20) return teen(rest);
      if (rest === 80) return ['quatre', 'vingts'];
      if (rest > 80) return ['quatre', 'vingt', ...teen(rest - 80)];
      const tens = Math.min(6, Math.floor(rest / 10)), more = rest - tens * 10; // 70 to 79 is 60 and 10 to 19
      return [FR_TENS[tens], ...(more === 0 ? [] : [...(more % 10 === 1 ? ['et'] : []), ...teen(more)])];
    };
    return [...(hundreds > 1 ? [FR[hundreds]] : []), ...(hundreds ? [hundreds > 1 && rest === 0 ? 'cents' : 'cent'] : []), ...pair()];
  },
};

/** The name of a thousand, a million and a billion, with the count in front of it. */
const BIG: Record<Lang, (count: number, power: 1 | 2 | 3) => string[]> = {
  en: (count, power) => [...SMALL.en(count), ['thousand', 'million', 'billion'][power - 1]],
  de(count, power) {
    if (power === 1) return [...(count === 1 ? ['ein'] : SMALL.de(count)), 'tausend'];
    return count === 1 ? ['eine', ['million', 'milliarde'][power - 2]] : [...SMALL.de(count), ['millionen', 'milliarden'][power - 2]];
  },
  fr(count, power) {
    if (power === 1) return [...(count === 1 ? [] : SMALL.fr(count).map((word, i, all) => (i === all.length - 1 && /^(cents|vingts)$/.test(word) ? word.slice(0, -1) : word))), 'mille'];
    return [...SMALL.fr(count), ['million', 'milliard'][power - 2] + (count > 1 ? 's' : '')];
  },
};

export function say(n: number, lang: Lang): string[] {
  if (n === 0) return [{ en: EN, de: DE, fr: FR }[lang][0]];
  const words: string[] = [];
  for (const power of [3, 2, 1] as const) {
    const count = Math.floor(n / 1000 ** power) % 1000;
    if (count) words.push(...BIG[lang](count, power));
  }
  return [...words, ...SMALL[lang](n % 1000)];
}
