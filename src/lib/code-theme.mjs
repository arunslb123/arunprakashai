// Code in the site's own colours. Yellow stays reserved for "the one idea".
const c = (scope, foreground) => ({ scope, settings: { foreground } });

export const codeTheme = {
  name: 'explained',
  type: 'light',
  colors: { 'editor.background': '#F7F9FF', 'editor.foreground': '#14204A' },
  settings: [
    { settings: { background: '#F7F9FF', foreground: '#14204A' } },
    c(['comment', 'punctuation.definition.comment'], '#5B6891'),
    c(['string', 'string.quoted', 'punctuation.definition.string', 'constant.character'], '#0B6B4F'),
    c(['keyword', 'storage', 'storage.type', 'keyword.control'], '#B0125B'),
    c(['constant.numeric', 'constant.language', 'support.constant'], '#6A3BC9'),
    c(['entity.name.function', 'support.function', 'meta.function-call.generic'], '#1D4FC4'),
    c(['entity.name.type', 'entity.name.class', 'support.type', 'support.class'], '#6A3BC9'),
  ],
};
