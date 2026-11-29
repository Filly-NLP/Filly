const EXACT_GEC_TAG_LABELS = new Map([
  ['$KEEP', 'No correction'],
  ['$DELETE', 'Unnecessary word'],
  ['$TRANSFORM_CASE_CAPITAL', 'Capitalization correction'],
  ['$TRANSFORM_CASE_LOWER', 'Capitalization correction'],
  ['$MERGE_HYPHEN', 'Hyphenation correction'],
  ['$TRANSFORM_SPLIT_HYPHEN', 'Hyphenation correction'],
  ['$MERGE_SPACE', 'Word spacing correction'],
  ['$TRANSFORM_VERB_BASE', 'Verb form correction'],
  ['$TRANSFORM_VERB_COMPACT', 'Verb form correction'],
  ['$TRANSFORM_VERB_COMPOBJ', 'Verb form correction'],
  ['$TRANSFORM_VERB_CONTACT', 'Verb form correction'],
  ['$TRANSFORM_VERB_CONTOBJ', 'Verb form correction'],
  ['$TRANSFORM_VERB_INCACT', 'Verb form correction'],
  ['$TRANSFORM_VERB_INCOBJ', 'Verb form correction'],
  ['$TRANSFORM_VERB_RECCOMP', 'Verb form correction'],
  ['$REPLACE_nang', 'ng/nang correction'],
  ['$REPLACE_ng', 'ng/nang correction'],
  ['$REPLACE_daw', 'Word choice correction'],
  ['$REPLACE_din', 'Word choice correction'],
  ['$REPLACE_dito', 'Word choice correction'],
  ['$REPLACE_diyan', 'Word choice correction'],
  ['$REPLACE_doon', 'Word choice correction'],
  ['$REPLACE_raw', 'Word choice correction'],
  ['$REPLACE_rin', 'Word choice correction'],
  ['$REPLACE_roon', 'Word choice correction'],
  ['$REPLACE_rito', 'Word choice correction'],
  ['$REPLACE_riyan', 'Word choice correction'],
  ['$REPLACE_nila', 'Pronoun correction'],
  ['$REPLACE_niya', 'Pronoun correction'],
  ['$REPLACE_sila', 'Pronoun correction'],
  ['$REPLACE_siya', 'Pronoun correction'],
  ['$ADD_PUNC_EMARK', 'Punctuation correction'],
  ['$ADD_PUNC_PERIOD', 'Punctuation correction'],
  ['$ADD_PUNC_QMARK', 'Punctuation correction'],
  ['$CHANGE_PUNC_EMARK', 'Punctuation correction'],
  ['$CHANGE_PUNC_PERIOD', 'Punctuation correction'],
  ['$CHANGE_PUNC_QMARK', 'Punctuation correction'],
  ['$APPEND_t1', 'Missing word'],
  ['GRAMMAR', 'Grammar correction'],
  ['NORMALIZATION', 'Normalization correction'],
])

export function formatGecTagForUser(tag) {
  const rawTag = String(tag || '').trim()
  if (!rawTag) return 'Grammar correction'

  const exactLabel = EXACT_GEC_TAG_LABELS.get(rawTag)
  if (exactLabel) return exactLabel
  if (rawTag.startsWith('$TRANSFORM_VERB_')) return 'Verb form correction'
  if (/^\$TRANSFORM_INSERT_HYPHEN(?:@.*)?$/.test(rawTag)
    || /^\$MERGE_HYPHEN(?:@.*)?$/.test(rawTag)) return 'Hyphenation correction'
  if (/^\$TRANSFORM_SPLIT_SPACE(?:@.*)?$/.test(rawTag)
    || /^\$MERGE_SPACE(?:@.*)?$/.test(rawTag)) return 'Word spacing correction'
  if (/^\$(?:ADD|CHANGE)_PUNC_/.test(rawTag)) return 'Punctuation correction'
  if (rawTag.startsWith('$APPEND_')) return 'Missing word'
  if (rawTag.startsWith('$REPLACE_')) return 'Word replacement'
  return 'Grammar correction'
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

export function buildFinalOutputMarkup(result, stale = false) {
  const staleNote = stale
    ? '<p class="output-stale-note" role="status">Showing the result from the last Check Text request.</p>'
    : ''
  return staleNote + '<div class="output-text">' + escapeHtml(result.corrected_text) + '</div>'
}

export function formatSuggestionSource(source) {
  if (source === 'combined') return 'Normalization + Grammar'
  if (source === 'normalization') return 'Normalization'
  return 'Grammar'
}
