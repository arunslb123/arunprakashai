import type { Drawing, Fill, Sheet } from './kit.ts';

// The drawings of "MoodCast": violet is your code, amber is the model, blue is the weather call.

export const moodcast: Drawing = {
  alt: 'Three requests to the model. After the first it asks for get_current_weather, and your code calls OpenWeather. After the second it asks for search_song five times, and your code calls Spotify. The third gives the playlist as JSON.',
  draw(s) {
    const rows: [string, string, string, string][] = [
      ['get_current_weather', 'city: Nagercoil', 'OpenWeather', '26 °C, Clouds'],
      ['search_song, five times', 'one call for each song', 'Spotify', 'artist, album, cover, preview'],
    ];
    const stack = (x: number, y: number, w: number, h: number) => { for (const k of [2, 1]) s.box(x + k * 4, y - k * 4, w, h, { fill: 'white' }); };
    // It plays in the order of the program: each part is lit when its turn comes, and what the model or a service gives back arrives then.
    // The light stays on until what it sends is on its way.
    let time = 0;
    const lit = (seconds: number, draw: () => ReturnType<Sheet['box']>) => s.lit(draw(), time, (time += seconds) + 0.25);
    const arrives = (seconds: number, draw: () => ReturnType<Sheet['box']>) => s.at(time - 0.1, () => lit(seconds, draw), { faint: true });
    /** One thing travels along an arrow, or five things, one after another. */
    const go = (points: [number, number][], seconds: number, count = 1) => {
      s.arrow(points);
      for (let k = 0; k < count; k++) s.move(points, { at: time + k * 0.22, seconds });
      time += seconds + (count - 1) * 0.22;
    };
    if (s.narrow) {
      const w = 104, x = 132, wide = s.W - x - 8, h = 46, step = 172;
      rows.forEach(([ask, detail, service, gives], i) => {
        const y = 9 + i * step;
        lit(0.4, () => s.box(0, y, w, h, { fill: 'amber', label: `request ${i + 1}`, sub: 'to the model' }));
        go([[w + 4, y + h / 2], [x - 5, y + h / 2]], 0.4);
        arrives(0.7, () => { if (i) stack(x, y, wide, h); return s.box(x, y, wide, h, { label: ask, sub: detail, size: 13.5 }); });
        go([[x + wide / 2, y + h + 4], [x + wide / 2, y + h + 20]], i ? 0.3 : 0.4, i ? 5 : 1);
        const low = y + h + 26, mid = low + h / 2;
        arrives(0.7, () => s.box(x, low, wide, h, { fill: 'violet', label: service, sub: gives, size: 13.5 }));
        go([[x - 4, mid], [w / 2, mid], [w / 2, y + step - 6]], 0.7);
        s.text(w / 2 + 10, mid + 40, 'results go into messages', { size: 12.5, anchor: 'start' });
      });
      const y = 9 + 2 * step;
      lit(0.4, () => s.box(0, y, w, h, { fill: 'amber', label: 'request 3', sub: 'to the model' }));
      go([[w + 4, y + h / 2], [x - 5, y + h / 2]], 0.4);
      arrives(0.55, () => s.box(x, y, wide, h, { fill: 'green', label: 'playlist as JSON', sub: 'five songs with reasons', size: 13.5 }));
      return y + h + 2;
    }
    const w = 124, x2 = 168, w2 = 220, x3 = 436, w3 = 228, h = 48, step = 106, top = 30;
    for (const [x, name] of [[0, 'your code sends'], [x2, 'the model replies with'], [x3, 'your code calls']] as const) s.text(x, 8, name, { anchor: 'start', size: 13, tone: 'soft' });
    rows.forEach(([ask, detail, service, gives], i) => {
      const y = top + i * step, mid = y + h / 2;
      lit(0.4, () => s.box(0, y, w, h, { fill: 'amber', label: `request ${i + 1}` }));
      go([[w + 5, mid], [x2 - 6, mid]], 0.4);
      arrives(0.7, () => { if (i) stack(x2, y, w2, h); return s.box(x2, y, w2, h, { label: ask, sub: detail }); });
      go([[x2 + w2 + (i ? 13 : 5), mid], [x3 - 6, mid]], i ? 0.3 : 0.4, i ? 5 : 1);
      arrives(0.7, () => s.box(x3, y, w3, h, { fill: 'violet', label: service, sub: gives }));
      const low = y + h + 31;
      go([[x3 + w3 / 2, y + h + 4], [x3 + w3 / 2, low], [w / 2, low], [w / 2, y + step - 6]], 0.7);
      s.text((x3 + w3 / 2 + w / 2) / 2, low - 13, i ? 'the results go into messages, one for each call' : 'the result goes into messages', { size: 12.5 });
    });
    const y = top + 2 * step;
    lit(0.4, () => s.box(0, y, w, h, { fill: 'amber', label: 'request 3' }));
    go([[w + 5, y + h / 2], [x2 - 6, y + h / 2]], 0.4);
    arrives(0.55, () => s.box(x2, y, w2, h, { fill: 'green', label: 'the playlist as JSON', sub: 'five songs, each with a reason' }));
    return y + h + 2;
  },
};

export const turns: Drawing = {
  alt: 'Three timelines. With one call in each reply, MoodCast needs seven requests to the model. With five calls in one reply it needs three. If the five searches also run at the same time, it ends sooner still.',
  draw(s) {
    const model = s.pick(55, 24), call = s.pick(38, 17), gap = s.pick(4, 2), h = s.pick(32, 26);
    // The three rows grow side by side at one speed, so the one with the least to do is ready first.
    const row = (y: number, title: string, note: string, parts: (Fill | 'five')[]) => {
      s.text(0, y, title, { anchor: 'start', size: 13.5, weight: 600 });
      s.text(0, y + 18, note, { anchor: 'start', size: 13, tone: 'soft' });
      const thin = s.pick(16, 14), low = parts.includes('five') ? 5 * thin + 12 : h, top = y + 34, level = top + (low - h) / 2;
      let x = 0, n = 0;
      s.wipe(0, 7, { x: 0, y: top, w: s.W, h: low }, () => {
        for (const part of parts) {
          if (part === 'five') {
            for (let k = 0; k < 5; k++) s.box(x, top + k * (thin + 3), call, thin, { fill: 'violet', radius: 1 });
            x += call + gap;
          } else if (part === 'amber') { s.box(x, level, model, h, { fill: 'amber', label: String(++n), radius: 1 }); x += model + gap; }
          else { s.box(x, level, call, h, { fill: part, radius: 1 }); x += call + gap; }
        }
      });
      return top + low;
    };
    const songs = Array.from({ length: 5 }, () => 'violet' as const);
    let y = row(8, 'One call in each reply', 'seven requests to the model', ['amber', 'blue', ...songs.flatMap(song => ['amber', song] as const), 'amber']);
    y = row(y + 30, 'Five calls in one reply, run one after another', 'three requests, as in this post', ['amber', 'blue', 'amber', ...songs, 'amber']);
    y = row(y + 30, 'Five calls in one reply, run at the same time', 'three requests, and less waiting', ['amber', 'blue', 'amber', 'five', 'amber']);
    s.arrow([[0, y + 18], [s.W - 44, y + 18]]);
    s.text(s.W, y + 18, 'time', { size: 13, anchor: 'end' });
    return y + 44 + s.key(0, y + 44, [['amber', 'request to the model'], ['blue', 'weather'], ['violet', 'song search']], { gap: s.pick(20, 14) }) - 4;
  },
};

export const ids: Drawing = {
  alt: 'The model asks in one assistant message that can hold several calls, each with its own id. Your code answers with one tool message for each call, and each carries the id of the call it answers.',
  draw(s) {
    const [w1, x2] = s.pick([246, 432], [116, 202]), w2 = s.W - x2, h = 30, step = 38;
    const calls = [
      ['Mazhai Kuruvi', 'UEVy', 'A.R. Rahman'], ['Nenjukulle', 'XKVJ', 'Ashbel Peter, Theertha'], ['Uyire Uyire', 'I5Gn', 'Saagar, Na.Muthukumar'],
      ['Vaseegara', 'KrUY', 'Bombay Jayashri'], ['Aaromale', 'w724', 'A.R. Rahman, Alphons Joseph'],
    ] as const;
    const size = s.pick(13.5, 12.5);
    const pair = (y: number, ask: string, id: string, answer: string) => {
      s.box(8, y, w1 - 16, h, { fill: 'white', label: ask, size });
      s.box(x2, y, w2, h, { fill: 'violet', label: answer, size });
      s.arrow([[w1 + 5, y + h / 2], [x2 - 6, y + h / 2]]);
      s.text((w1 + x2) / 2, y + h / 2 - 9, `${s.pick('call_', '')}${id}…`, { size: 12, mono: true });
    };
    s.text(0, 8, s.pick('The model asks', 'Model asks'), { anchor: 'start', size: 13.5, weight: 600 });
    s.text(x2, 8, s.pick('Your code answers', 'You answer'), { anchor: 'start', size: 13.5, weight: 600 });
    const said = (y: number, left: string, right: string) => {
      s.text(0, y, left, { anchor: 'start', size: 12.5, tone: 'soft' });
      s.text(x2, y, right, { anchor: 'start', size: 12.5, tone: 'soft' });
    };
    said(32, s.pick('assistant message, one call', '1 message, 1 call'), s.pick('one tool message', '1 message'));
    s.box(0, 45, w1, h + 16, { fill: 'amber' });
    pair(53, s.pick('get_current_weather', 'weather'), 'FmoM', '26 °C, Clouds');
    const top = 45 + h + 16 + 24;
    said(top, s.pick('assistant message, five calls', '1 message, 5 calls'), s.pick('five tool messages', '5 messages'));
    s.box(0, top + 13, w1, 4 * step + h + 16, { fill: 'amber' });
    calls.forEach(([song, id, artist], i) => pair(top + 21 + i * step, s.pick(`search_song “${song}”`, song), id, s.pick(artist, artist.split(', ')[0] === 'Ashbel Peter' ? 'Ashbel Peter…' : artist.split(', ')[0] + (artist.includes(',') ? '…' : ''))));
    return top + 13 + 4 * step + h + 18;
  },
};
