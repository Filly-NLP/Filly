import test from 'node:test'
import assert from 'node:assert/strict'
import {
  applyAcceptedSuggestionsSafely,
  applySuggestionsSafely,
  codePointOffsetToUtf16,
  normalizeSuggestions,
  rebasePendingSuggestionsAfterAcceptance,
} from '../src/suggestions.js'

test('converts Python code-point offsets to UTF-16 offsets after astral characters', () => {
  assert.equal(codePointOffsetToUtf16('🙂aq', 1), 2)
  assert.equal(codePointOffsetToUtf16('🙂aq', 3), 4)
  assert.equal(codePointOffsetToUtf16('🙂aq', 4), null)
})

test('keeps suggestions only when the original surface matches at the converted range', () => {
  const suggestions = normalizeSuggestions('🙂 aq', [
    { id: 'valid', start: 2, end: 4, original: 'aq', replacement: 'ako', source: 'normalization', tag: 'NORMALIZATION' },
    { id: 'stale', start: 2, end: 4, original: 'q', replacement: 'ako', source: 'normalization' },
    { id: 'invalid', start: -1, end: 1, original: '🙂', replacement: 'hi', source: 'gec' },
  ])

  assert.equal(suggestions.length, 1)
  assert.equal(suggestions[0].start, 3)
  assert.equal(suggestions[0].type, 'norm')
  assert.equal(suggestions[0].tag, 'NORMALIZATION')
})

test('distinguishes normalization, GEC, and combined alignment sources', () => {
  const suggestions = normalizeSuggestions('abc', [
    { id: 'norm', start: 0, end: 1, original: 'a', replacement: 'A', source: 'normalization' },
    { id: 'gec', start: 1, end: 2, original: 'b', replacement: 'B', source: 'gec' },
    { id: 'combined', start: 2, end: 3, original: 'c', replacement: 'C', source: 'combined' },
  ])
  assert.deepEqual(suggestions.map(({ type }) => type), ['norm', 'gram', 'combined'])
})

test('accepts multiple current suggestions from the end of the text safely', () => {
  const result = applySuggestionsSafely('aq nsa', [
    { start: 0, end: 2, original: 'aq', replacement: 'ako', status: 'pending' },
    { start: 3, end: 6, original: 'nsa', replacement: 'nasa', status: 'pending' },
  ])
  assert.deepEqual(result, { ok: true, text: 'ako nasa' })
})

test('exportable text applies only accepted suggestions after partial review', () => {
  const suggestions = [
    { start: 0, end: 2, original: 'aq', replacement: 'ako', status: 'accepted' },
    { start: 3, end: 6, original: 'nsa', replacement: 'nasa', status: 'ignored' },
    { start: 7, end: 9, original: 'kc', replacement: 'kasi', status: 'pending' },
  ]

  assert.deepEqual(applyAcceptedSuggestionsSafely('aq nsa kc', suggestions), {
    ok: true,
    text: 'ako nsa kc',
  })
})

test('accept all applies every suggestion together from the analyzed source', () => {
  const suggestions = [
    { start: 0, end: 2, original: 'aq', replacement: 'ako', status: 'accepted' },
    { start: 3, end: 6, original: 'nsa', replacement: 'nasa', status: 'accepted' },
  ]

  assert.deepEqual(applyAcceptedSuggestionsSafely('aq nsa', suggestions), {
    ok: true,
    text: 'ako nasa',
  })
})

test('accepting one correction keeps later pending corrections usable at shifted offsets', () => {
  const suggestions = [
    { id: 'first', start: 0, end: 2, original: 'aq', replacement: 'ako', status: 'accepted' },
    { id: 'second', start: 3, end: 6, original: 'nsa', replacement: 'nasa', status: 'pending' },
    { id: 'third', start: 7, end: 10, original: 'kse', replacement: 'kasi', status: 'pending' },
  ]
  const rebased = rebasePendingSuggestionsAfterAcceptance(suggestions)
  assert.deepEqual(rebased.map(({ id, start, end }) => ({ id, start, end })), [
    { id: 'second', start: 4, end: 7 },
    { id: 'third', start: 8, end: 11 },
  ])
  assert.deepEqual(applySuggestionsSafely('ako nsa kse', rebased), {
    ok: true,
    text: 'ako nasa kasi',
  })
})

test('rebasing keeps an adjacent insertion outside the pending correction span', () => {
  const pending = { id: 'pending', start: 0, end: 2, original: 'ab', replacement: 'AB', status: 'pending' }
  const acceptedInsertion = { id: 'insert', start: 2, end: 2, original: '', replacement: 'X', status: 'accepted' }
  const rebased = rebasePendingSuggestionsAfterAcceptance([pending, acceptedInsertion])

  assert.deepEqual(rebased.map(({ start, end }) => ({ start, end })), [{ start: 0, end: 2 }])
  assert.deepEqual(applySuggestionsSafely('abXc', rebased), { ok: true, text: 'ABXc' })
})

test('rebasing handles deletions and Unicode replacement lengths', () => {
  const deletion = { id: 'delete', start: 0, end: 2, original: '旧', replacement: '', status: 'accepted' }
  const pendingAfterDeletion = { id: 'later', start: 3, end: 5, original: '猫狗', replacement: '動物', status: 'pending' }
  const rebasedDeletion = rebasePendingSuggestionsAfterAcceptance([deletion, pendingAfterDeletion])
  assert.deepEqual(rebasedDeletion.map(({ start, end }) => ({ start, end })), [{ start: 1, end: 3 }])

  const unicodeExpansion = { id: 'expand', start: 0, end: 1, original: 'a', replacement: '🙂🙂', status: 'accepted' }
  const pending = { id: 'after', start: 2, end: 3, original: 'b', replacement: 'B', status: 'pending' }
  const rebasedExpansion = rebasePendingSuggestionsAfterAcceptance([unicodeExpansion, pending])
  assert.deepEqual(rebasedExpansion.map(({ start, end }) => ({ start, end })), [{ start: 5, end: 6 }])
  assert.deepEqual(applySuggestionsSafely('🙂🙂 b', rebasedExpansion), {
    ok: true,
    text: '🙂🙂 B',
  })
})

test('rejects accept operations when an offset is stale or suggestions overlap', () => {
  assert.equal(applySuggestionsSafely('changed', [
    { start: 0, end: 2, original: 'aq', replacement: 'ako', status: 'pending' },
  ]).ok, false)
  assert.equal(applySuggestionsSafely('abcd', [
    { start: 0, end: 3, original: 'abc', replacement: 'x', status: 'pending' },
    { start: 2, end: 4, original: 'cd', replacement: 'y', status: 'pending' },
  ]).ok, false)
})
