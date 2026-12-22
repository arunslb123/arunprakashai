// The topics. Each has a deep and a light cover colour, and a default cover motif.
export const TOPICS = {
  tools: { name: 'Tools and agents', deep: '#2F4FE6', light: '#C3CEFF', tint: '#8FA3FF', motif: 'slots' },
  api: { name: 'API basics', deep: '#0F7B63', light: '#A6E8D2', tint: '#6FD3B4', motif: 'stream' },
  models: { name: 'How models work', deep: '#5A37C8', light: '#D3C4FF', tint: '#A78BF5', motif: 'curve' },
  podcasts: { name: 'Podcast analysis', deep: '#C2185F', light: '#FFB3D1', tint: '#FF7FB2', motif: 'wave' },
  applied: { name: 'AI at work', deep: '#14204A', light: '#A9DCFF', tint: '#5DB4EE', motif: 'gather' },
  ml: { name: 'Machine learning', deep: '#A8261C', light: '#FFC3B8', tint: '#FF9180', motif: 'network' },
  data: { name: 'Data and charts', deep: '#0A6478', light: '#A5E3EE', tint: '#5CC3D6', motif: 'table' },
  python: { name: 'Python', deep: '#9C430C', light: '#FFD0AD', tint: '#FFA765', motif: 'list' },
  reading: { name: 'Books and courses', deep: '#465270', light: '#D3DAE8', tint: '#9DABC8', motif: 'shelf' },
} as const;

export type Topic = keyof typeof TOPICS;
export const TOPIC_KEYS = Object.keys(TOPICS) as [Topic, ...Topic[]];
