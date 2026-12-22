// The five topics. Each has a deep and a light cover colour, and a default cover motif.
export const TOPICS = {
  tools: { name: 'Tools and agents', deep: '#2F4FE6', light: '#C3CEFF', mark: '#2F4FE6', tint: '#8FA3FF', motif: 'slots' },
  api: { name: 'API basics', deep: '#0F7B63', light: '#A6E8D2', mark: '#0F7B63', tint: '#6FD3B4', motif: 'stream' },
  models: { name: 'How models work', deep: '#5A37C8', light: '#D3C4FF', mark: '#5A37C8', tint: '#A78BF5', motif: 'curve' },
  podcasts: { name: 'Podcast analysis', deep: '#C2185F', light: '#FFB3D1', mark: '#C2185F', tint: '#FF7FB2', motif: 'wave' },
  applied: { name: 'AI at work', deep: '#14204A', light: '#A9DCFF', mark: '#0A6FB8', tint: '#5DB4EE', motif: 'gather' },
} as const;

export type Topic = keyof typeof TOPICS;
export const TOPIC_KEYS = Object.keys(TOPICS) as [Topic, ...Topic[]];
