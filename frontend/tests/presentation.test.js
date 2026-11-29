import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  buildFinalOutputMarkup,
  formatGecTagForUser,
} from '../src/presentation.js'
import {
  createAnalysisUiState,
  transitionAnalysisUiState,
} from '../src/analysisUiState.js'

test('an edited input stays unchecked until a successful Check Text response', () => {
  let state = createAnalysisUiState()
  assert.equal(state.result, null)

  state = transitionAnalysisUiState(state, { type: 'input-edited' })
  assert.equal(state.result, null)
  assert.equal(state.loading, false)

  state = transitionAnalysisUiState(state, { type: 'check-started' })
  assert.equal(state.result, null)
  assert.equal(state.loading, true)

  const result = {
    normalized_text: 'ako ay umuwi.',
    corrected_text: 'Ako ay umuwi.',
  }
  state = transitionAnalysisUiState(state, {
    type: 'check-succeeded',
    text: 'ako ay umuwi.',
    result,
  })
  assert.equal(state.loading, false)
  assert.equal(state.result, result)
  assert.equal(state.submittedText, 'ako ay umuwi.')
})

test('editing after a successful check keeps the old result marked stale', () => {
  const checkedResult = { corrected_text: 'Ako ay umuwi.' }
  const checked = transitionAnalysisUiState(createAnalysisUiState(), {
    type: 'check-succeeded',
    text: 'ako ay umuwi.',
    result: checkedResult,
  })
  const edited = transitionAnalysisUiState(checked, { type: 'input-edited' })

  assert.equal(edited.result, checkedResult)
  assert.equal(edited.submittedText, 'ako ay umuwi.')
  assert.equal(edited.stale, true)
  assert.equal(edited.loading, false)
})

test('a failed check does not publish a processed result', () => {
  const loading = transitionAnalysisUiState(createAnalysisUiState(), { type: 'check-started' })
  const failed = transitionAnalysisUiState(loading, { type: 'check-failed' })
  assert.equal(failed.result, null)
  assert.equal(failed.loading, false)
})

test('final output renders one corrected text compartment and never shows normalized text', () => {
  const markup = buildFinalOutputMarkup({
    normalized_text: 'ako ay umuwi.',
    corrected_text: 'Ako ay umuwi.',
  })

  assert.equal((markup.match(/class="output-text"/g) || []).length, 1)
  assert.match(markup, /Ako ay umuwi\./)
  assert.doesNotMatch(markup, /ako ay umuwi\./)
  assert.doesNotMatch(markup, /normalization-stage|grammar-stage|result-stage/)
})

test('output and recommendation presentation no longer defines the colored left accents', () => {
  const css = readFileSync(new URL('../src/index.css', import.meta.url), 'utf8')
  const app = readFileSync(new URL('../src/fillyApp.js', import.meta.url), 'utf8')
  assert.doesNotMatch(css, /\.(?:normalization-stage|grammar-stage)\s*\{|border-left:\s*2px\s+solid\s+var\(--(?:yellow|blue)-400\)/)
  assert.doesNotMatch(app, /normalization-stage|grammar-stage|class="sug-label"/)
})

test('stale final output is identified and user text is HTML escaped', () => {
  const markup = buildFinalOutputMarkup({ corrected_text: '<script>alert(1)</script>' }, true)
  assert.match(markup, /output-stale-note/)
  assert.match(markup, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/)
  assert.doesNotMatch(markup, /<script>/)
})

test('GEC tags map to ordinary correction labels with a safe unknown fallback', () => {
  const cases = [
    ['$TRANSFORM_VERB_INCACT', 'Verb form correction'],
    ['$REPLACE_ng', 'ng/nang correction'],
    ['$REPLACE_siya', 'Pronoun correction'],
    ['$TRANSFORM_INSERT_HYPHEN@3', 'Hyphenation correction'],
    ['$TRANSFORM_SPLIT_SPACE@ako%20ay', 'Word spacing correction'],
    ['$DELETE', 'Unnecessary word'],
    ['$ADD_PUNC_PERIOD', 'Punctuation correction'],
    ['$TRANSFORM_CASE_CAPITAL', 'Capitalization correction'],
    ['$APPEND_kumain', 'Missing word'],
    ['$REPLACE_ng%20nang', 'Word replacement'],
    ['NORMALIZATION', 'Normalization correction'],
  ]
  cases.forEach(([tag, label]) => assert.equal(formatGecTagForUser(tag), label))
  assert.equal(formatGecTagForUser('$UNKNOWN_INTERNAL_OPERATION'), 'Grammar correction')
})
