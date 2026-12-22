// Dark ink code blocks in the site's own colours. Yellow stays reserved for "the one idea".
const c = (scope, foreground, fontStyle) => ({ scope, settings: { foreground, ...(fontStyle && { fontStyle }) } });

export const codeTheme = {
  name: 'explained',
  type: 'dark',
  colors: { 'editor.background': '#14204A', 'editor.foreground': '#EEF2FF' },
  settings: [
    { settings: { background: '#14204A', foreground: '#EEF2FF' } },
    c(['comment', 'punctuation.definition.comment'], '#9DAAD6'),
    c(['string', 'string.quoted', 'punctuation.definition.string', 'constant.character'], '#8FE3C6'),
    c(['keyword', 'storage', 'storage.type', 'keyword.control'], '#FFA3CB'),
    c(['constant.numeric', 'constant.language', 'support.constant'], '#C9B8FF'),
    c(['entity.name.function', 'support.function', 'meta.function-call.generic'], '#A9DCFF'),
    c(['entity.name.type', 'entity.name.class', 'support.type', 'support.class'], '#C9B8FF'),
  ],
};
