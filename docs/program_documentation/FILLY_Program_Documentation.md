# FILLY - Program Documentation

COMP 022 | 26 October 2026

Scope: Item 6 and Source Code only. Branch `main`, commit `f16d0fbb4866c624267fe6b4a8b6c1b66870b7b3`, plus existing working-tree changes.

## Contents

- 1. Main FILLY Pipeline
- 2. Evaluation
- 3. Frontend
- 4. Backend

All excerpts are verbatim; everything outside the stated ranges is omitted. No functional source changes were made.

## 1. Main FILLY Pipeline

FastAPI startup in backend/app/main.py loads the normalizer, checkpoint-backed GEC service, and FillyPipeline once. The /api/analyze and /api/v1/analyze routes resolve that shared pipeline and call analyze(text). FillyPipeline.analyze calls normalize_text(raw), then GECService.correct_iteratively(normalized_text, iterations=N), then compose_suggestions(...). GECService segments the text, predicts and replays labels sentence by sentence, preserves sentence gaps, and repeats the current output for configured passes.

### Function Name: app.services.filly_pipeline.FillyPipeline.analyze

**Source:** `backend/app/services/filly_pipeline.py` | **Location:** 94-107 | **Module:** Main FILLY Pipeline

#### 6. Data Structures, Algorithms, and Control

**Data Structures** Stage response dataclasses hold normalized text, pass-local GEC edits, and original-relative suggestions.

**Algorithms** Normalize the raw text, run iterative GEC on exactly the normalized string, then call compose_suggestions to map the stage traces back to edits on the original input.

**Control** The assignment into _run_gec is the ordering boundary; standalone normalize and gec methods support isolated calls.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`backend/app/services/filly_pipeline.py:94-107`

```python
        normalization = self.normalize(text)

        # This assignment is the ordering boundary: GEC receives exactly the
        # string returned by the normalizer, never the original input.
        gec = self._run_gec(normalization.normalized_text)
        corrected_text = gec.passes[-1].output_text if gec.passes else normalization.normalized_text

        suggestions = compose_suggestions(
            original_text=text,
            normalized_text=normalization.normalized_text,
            corrected_text=corrected_text,
            normalization_changes=normalization.changes,
            gec_passes=gec.passes,
        )
```

### Function Name: app.services.normalizer.FilipinoNormalizer._normalize_automatic

**Source:** `backend/app/services/normalizer.py` | **Location:** 259-294 | **Module:** Main FILLY Pipeline

#### 6. Data Structures, Algorithms, and Control

**Data Structures** N-gram rules map fragments to weighted replacements; a memoized recursive generator returns weighted whole-word candidates.

**Algorithms** Generate and cutoff candidates, keep those whose whitespace-separated parts all occur in the vocabulary, then choose the candidate with minimum Damerau-Levenshtein distance.

**Control** Known words and tokens outside length 2–128 are left intact; unsupported candidates and edits beyond the configured distance cap are rejected. Ties keep candidate insertion order. Whole-form curated mappings are applied separately by normalize_text.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`backend/app/services/normalizer.py:259-294`

```python
    def _normalize_automatic(self, word: str) -> tuple[str, Optional[int]]:
        lowered = word.lower()
        if len(lowered) < 2 or len(lowered) > 128 or lowered in self.vocabulary:
            return word, None

        candidates = self._collect_candidates(
            lowered,
            self.rules,
            self.max_ngram,
            self.candidate_cutoff,
        )
        matches = [
            candidate
            for candidate in candidates
            if candidate.strip()
            and all(part.lower() in self.vocabulary for part in candidate.strip().split())
        ]
        if not matches:
            # The research implementation falls back to the entire vocabulary
            # here. For production text, that can rewrite unrelated unknowns;
            # an unsupported token therefore stays unchanged.
            return word, None

        # ``min`` is stable, so tied distances keep candidate insertion order
        # while each candidate's distance is computed only once.
        best = matches[0]
        distance = damerau_levenshtein_distance(lowered, best)
        for candidate in matches[1:]:
            candidate_distance = damerau_levenshtein_distance(lowered, candidate)
            if candidate_distance < distance:
                best, distance = candidate, candidate_distance
        if best == lowered or (
            self.max_edit_distance is not None and distance > self.max_edit_distance
        ):
            return word, None
        return best.strip(), distance
```

### Function Name: app.services.gec.GECService._correct_sentence_parts; app.services.gec.GECService.correct_iteratively

**Source:** `backend/app/services/gec.py` | **Location:** 569-606, 662-680 | **Module:** Main FILLY Pipeline

#### 6. Data Structures, Algorithms, and Control

**Data Structures** Each nonempty sentence becomes one token batch item. GECIteration stores pass inputs, outputs, labels, and changes; GECChange offsets are local to that pass input until alignment remaps them.

**Algorithms** Call TokenLabelPredictor per sentence batch, replay each sentence's labels into its source text, shift sentence-local edit spans into paragraph coordinates, reassemble exact sentence gaps, and feed each pass output into the next iteration.

**Control** Sentence slots are predicted and replayed independently, so a tag cannot consume tokens across a sentence boundary; original inter-sentence gaps are retained. The service refuses model-input truncation and checks prediction counts. Empty input runs zero passes; nonempty input records each scheduled pass, including identity passes.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`backend/app/services/gec.py:569-606`

```python
        try:
            predictions = self.predictor.predict(
                [tokens for _index, tokens in model_inputs],
                batch_size=32,
            )
        except ValueError as exc:
            if "input exceeds max_subword_tokens" in str(exc):
                raise GECInputTooLong(
                    "Text exceeds the GEC model's token limit. Shorten or split the text and try again."
                ) from exc
            raise
        if len(predictions) != len(model_inputs):
            raise RuntimeError("GEC predictor did not return one result per sentence")

        output_sentences = list(sentence_texts)
        labels: list[str] = []
        changes: list[GECChange] = []
        for (sentence_index, tokens), prediction in zip(model_inputs, predictions):
            sentence = sentence_texts[sentence_index]
            output_sentences[sentence_index] = apply_labels_to_text(sentence, prediction.labels)
            labels.extend(prediction.labels)
            local_changes = _change_records(
                sentence,
                prediction.labels,
                prediction.detection_error_probabilities,
                iteration=iteration,
            )
            sentence_offset = sentence_offsets[sentence_index]
            changes.extend(
                replace(
                    change,
                    start=sentence_offset + change.start,
                    end=sentence_offset + change.end,
                )
                for change in local_changes
            )

        output_text = reassemble_sentences(output_sentences, gaps)
```

`backend/app/services/gec.py:662-680`

```python
        for iteration in range(1, pass_count + 1):
            result, sentence_texts = self._correct_sentence_parts(
                current,
                sentence_texts,
                gaps,
                iteration=iteration,
            )
            passes.append(result)
            current = result.output_text

        return GECResult(
            original_text=text,
            corrected_text=current,
            iterations=len(passes),
            iteration_outputs=tuple(result.output_text for result in passes),
            passes=tuple(passes),
            changes=tuple(change for result in passes for change in result.changes),
            metadata=dict(self.metadata),
        )
```

### Function Name: app.services.gec_checkpoint.predictor.TokenLabelPredictor.predict

**Source:** `backend/app/services/gec_checkpoint/predictor.py` | **Location:** 97-125 | **Module:** Main FILLY Pipeline

#### 6. Data Structures, Algorithms, and Control

**Data Structures** A fast tokenizer's word_ids map subword positions back to correction tokens; each result stores one label and detection probability per source token.

**Algorithms** Softmax correction and detection heads, add the configured KEEP bonus to correction probabilities, and use the correction class only when detection probability meets the error threshold.

**Control** Requires every source token to map to exactly one first subword position and every selected class to exist in the label vocabulary; otherwise raises instead of silently misaligning or dropping a token.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`backend/app/services/gec_checkpoint/predictor.py:97-125`

```python
                correction_probs = torch.softmax(output.correction_logits, dim=-1)
                correction_probs[..., self.keep_id] += self.additional_confidence
                predicted_ids = correction_probs.argmax(dim=-1)
                error_probs = torch.softmax(output.detection_logits, dim=-1)[..., 1]
                for row, original_words in enumerate(words):
                    word_ids = encoded.word_ids(row)
                    first_piece: dict[int, int] = {}
                    for position, word_id in enumerate(word_ids):
                        if word_id is not None and word_id not in first_piece:
                            first_piece[word_id] = position
                    if sorted(first_piece) != list(range(len(original_words))):
                        raise ValueError("tokenizer word_ids do not map every correction token exactly once")
                    positions = [first_piece[index] for index in range(len(original_words))]
                    row_error_probs = [float(error_probs[row, pos].item()) for pos in positions]
                    row_error_flags = tuple(
                        probability >= self.min_error_probability
                        for probability in row_error_probs
                    )
                    labels: list[str] = []
                    for pos, error_probability in zip(positions, row_error_probs):
                        class_id = (
                            self.keep_id
                            if error_probability < self.min_error_probability
                            else int(predicted_ids[row, pos].item())
                        )
                        try:
                            labels.append(self.id_to_label[class_id])
                        except KeyError as exc:
                            raise ValueError(f"model emitted class id absent from label vocabulary: {class_id}") from exc
```

### Function Name: app.services.alignment.compose_suggestions

**Source:** `backend/app/services/alignment.py` | **Location:** 290-294, 339-350 | **Module:** Main FILLY Pipeline

#### 6. Data Structures, Algorithms, and Control

**Data Structures** _TextAlignment tracks each current character and boundary back to its original source span; provenance groups overlapping normalization and GEC edits.

**Algorithms** Map a group's original span into the final output with target_span, slice the original and replacement strings, then create a SuggestionResponse using the group's original-text start and end offsets.

**Control** The full function verifies normalization and each GEC pass by replay; if GEC replay cannot be proven, it discards GEC suggestions while retaining a verified normalization trace. Groups with no current text change are skipped.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`backend/app/services/alignment.py:290-294`

```python
            replacement_start, replacement_end = alignment.target_span(start, end)
        except _AlignmentError:
            continue
        original = original_text[start:end]
        replacement = alignment.text[replacement_start:replacement_end]
```

`backend/app/services/alignment.py:339-350`

```python
        suggestions.append(
            SuggestionResponse(
                id=f"{source}-{counters[source]}",
                start=start,
                end=end,
                original=original,
                replacement=replacement,
                source=source,
                tag=source_tag,
                confidence=confidence,
                gec_iteration=gec_iteration,
            )
```

**Implementation boundaries:** FILLY contains inference and artifact loading; model training is in the separate Grammar-Error-Correction project and normalizer training is in backend/scripts/train_normalizer.py. GEC inference fails closed when the selected checkpoint, pinned encoder/tokenizer assets, or compatible Transformers runtime are unavailable; there is no rule-based or randomly initialized fallback. The excerpts omit normalizer text scanning and protected-span handling, checkpoint hash/schema validation, sentence segmentation implementation, and the full executable tag-replay implementation; the relevant helper ranges are cited under context_sources.

## 2. Evaluation

filly_cli.py:9-17 adds Filly/backend to sys.path, imports app.evaluation.cli.main, and dispatches command-line execution. cli.main parses the evaluate subcommand and calls _evaluate; _evaluate first calls load_dataset, validates the full CSV, then applies --limit. _evaluate resolves scorer provenance before loading GECService, loads the normalizer only for on/both, and adapts the services into callables. _evaluate calls engine.evaluate, always renders a console report, and calls reporting.write_reports only when --output-dir is set.

### Function Name: load_dataset row materialization

**Source:** `backend/app/evaluation/dataset.py` | **Location:** 166-194 | **Module:** Evaluation

#### 6. Data Structures, Algorithms, and Control

**Data Structures** load_dataset resolves CSV columns into a Dataset with immutable header and row tuples. Each row is a dictionary with a sequential row_id, input, target, optional correction tag, zero-or-one normalized type tuple, and metadata containing every original CSV column.

**Algorithms** The loader resolves case-insensitive aliases or explicit column overrides, reads strict CSV records, checks record width and required nonblank text, canonicalizes a single category, and materializes the normalized row while preserving the source record.

**Control** Malformed, empty, ambiguous, multi-category, or reserved-label input raises DatasetError instead of being skipped or guessed. The CLI calls this loader before applying --limit or loading the scorer and models, so later CSV rows are validated too.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`backend/app/evaluation/dataset.py:166-194`

```python
                raw_type = record[columns["type"]] if columns["type"] else ""
                normalized_type = canonical_type(raw_type) if raw_type.strip() else ""
                if ";" in raw_type:
                    raise DatasetError(
                        f"CSV record {record_number} has multiple normalization types. "
                        "Use the single dominant category for each sample."
                    )
                if normalized_type == "overall":
                    raise DatasetError(
                        f"CSV record {record_number} uses reserved type label 'overall'"
                    )

                # Keep the complete source record separately so aliases with
                # distinct meanings (for example generation_tag and
                # expected_gec_tag) survive prediction export unchanged.
                source_metadata = {header: record[header] for header in headers}
                rows.append(
                    {
                        "row_id": len(rows) + 1,
                        "input": input_value,
                        "target": target_value,
                        "gec_correction": (
                            record[columns["correction"]]
                            if columns["correction"] is not None else None
                        ),
                        "unnormalized_type": raw_type if raw_type.strip() else None,
                        "types": (normalized_type,) if normalized_type else (),
                        "metadata": source_metadata,
                    }
```

### Function Name: evaluate and pooled metric aggregation

**Source:** `backend/app/evaluation/engine.py` | **Location:** 140-175, 204-208, 226-256 | **Module:** Evaluation

#### 6. Data Structures, Algorithms, and Control

**Data Structures** The engine validates row dictionaries, chooses one or two mode labels, and stores per-row scores and edit-count triples in dictionaries keyed by mode and row_id. _metric_row receives row-level TP/FP/FN dictionaries and (before, after, final) error-count tuples, then returns one aggregate metric dictionary.

**Algorithms** For each selected mode and row, normalization-on calls the normalizer before GEC; normalization-off sends raw input directly to GEC. The authoritative scorer compares source-relative edits from raw input to target against raw input to final output. Stage error counts compare raw, normalized, or final output text with the same target. _metric_row sums counts before computing precision, recall, F0.5, normalization-stage ERR as a percent, and final-system ERR as a fraction.

**Control** off runs one mode, on runs one mode with a required normalizer, and both traverses the same validated rows twice. Non-string stage outputs fail immediately. Later code groups rows by their exclusive category, creates per-mode metric rows, and computes with-minus-without deltas when both modes are requested.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`backend/app/evaluation/engine.py:140-175`

```python
def _metric_row(
    mode: str,
    group: str,
    row_scores: list[dict[str, int]],
    row_errors: list[tuple[int, int, int]],
) -> dict[str, Any]:
    _, prf = _load_edit_metrics()
    tp = sum(score["tp"] for score in row_scores)
    fp = sum(score["fp"] for score in row_scores)
    fn = sum(score["fn"] for score in row_scores)
    scores = prf(tp, fp, fn)
    errors_before = sum(item[0] for item in row_errors)
    errors_after = sum(item[1] for item in row_errors)
    final_errors_after = sum(item[2] for item in row_errors)
    error_reduction_rate = (
        (errors_before - errors_after) / errors_before * 100.0 if errors_before else None
    )
    final_system_error_reduction_rate = (
        (errors_before - final_errors_after) / errors_before if errors_before else None
    )
    return {
        "mode": mode,
        "group": group,
        "n": len(row_scores),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(scores["precision"]),
        "recall": float(scores["recall"]),
        "f05": float(scores["f0_5"]),
        "errors_before": errors_before,
        "errors_after": errors_after,
        "error_reduction_rate": error_reduction_rate,
        "final_errors_after": final_errors_after,
        "final_system_error_reduction_rate": final_system_error_reduction_rate,
    }
```

`backend/app/evaluation/engine.py:204-208`

```python
    checked_rows = _validate_rows(rows)
    modes = [_MODE_OFF] if normalization == "off" else [_MODE_ON]
    if normalization == "both":
        modes = [_MODE_OFF, _MODE_ON]
    total = len(checked_rows) * len(modes)
```

`backend/app/evaluation/engine.py:226-256`

```python
    for mode in modes:
        for row in checked_rows:
            raw_input = row["input"]
            target = row["target"]
            normalized_input: str | None = None
            gec_input = raw_input
            if mode == _MODE_ON:
                normalized_result = normalizer(raw_input)  # type: ignore[misc]
                if not isinstance(normalized_result, str):
                    raise TypeError(
                        f"Normalizer returned {type(normalized_result).__name__} for row "
                        f"{row['row_id']}; expected str."
                    )
                normalized_input = normalized_result
                gec_input = normalized_input

            output = gec(gec_input)
            if not isinstance(output, str):
                raise TypeError(
                    f"GEC returned {type(output).__name__} for row {row['row_id']}; expected str."
                )

            final_output_edit_counts, _ = _load_edit_metrics()
            quality = final_output_edit_counts(raw_input, target, output)
            errors_before = _error_count(raw_input, target)
            errors_after = (
                _error_count(normalized_input, target)
                if normalized_input is not None
                else errors_before
            )
            final_errors_after = _error_count(output, target)
```

### Function Name: write_reports

**Source:** `backend/app/evaluation/reporting.py` | **Location:** 80-92, 109-117 | **Module:** Evaluation

#### 6. Data Structures, Algorithms, and Control

**Data Structures** Reporting consumes the engine's metrics, comparison, and prediction lists. Prediction dictionaries retain normalized and final text plus original metadata, which is serialized into original_columns_json; output paths are returned in a name-to-Path dictionary.

**Algorithms** Write metric and prediction CSVs, stringify type tuples, serialize original columns as JSON, and write the summary JSON with provenance, metrics, comparison, and explicit units. The comparison CSV is written for both mode.

**Control** The destination directory is created first. The requested mode determines prediction fields; both mode conditionally adds the comparison CSV. JSON serialization rejects non-finite numbers through allow_nan=False.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`backend/app/evaluation/reporting.py:80-92`

```python
    _write_csv(metrics_path, METRIC_FIELDS, metrics)
    prediction_rows: list[dict[str, Any]] = []
    for row in predictions:
        prediction_rows.append(
            {
                **row,
                "types": ";".join(row.get("types", ())),
                "original_columns_json": json.dumps(
                    row.get("metadata", {}), ensure_ascii=False, sort_keys=True,
                ),
            }
        )
    _write_csv(predictions_path, _prediction_fields(normalization), prediction_rows)
```

`backend/app/evaluation/reporting.py:109-117`

```python
    if normalization == "both":
        comparison_path = destination / "evaluation_comparison.csv"
        _write_csv(comparison_path, COMPARISON_FIELDS, comparison)
        outputs["evaluation_comparison"] = comparison_path
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return outputs
```

### Function Name: CLI evaluation and report callsites

**Source:** `backend/app/evaluation/cli.py` | **Location:** 339-339, 370-375 | **Module:** Evaluation

#### 6. Data Structures, Algorithms, and Control

**Data Structures** The CLI passes the selected list of row dictionaries and callable GEC/normalizer adapters to evaluate, then passes the result and provenance dictionary to write_reports when --output-dir is set.

**Algorithms** Call evaluate with the selected normalization mode and progress callback, render the console summary, and optionally build provenance and write JSON/CSV artifacts.

**Control** Console output is unconditional after successful evaluation; provenance and files are conditional on --output-dir. Earlier in _evaluate, the complete dataset is validated before limiting rows, scorer availability is checked before GEC checkpoint initialization, and the normalizer is loaded only for on or both. The top-level filly_cli.py entry point adds backend to sys.path and dispatches to cli.main.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`backend/app/evaluation/cli.py:339-339`

```python
    result = evaluate(rows, args.normalization, gec, normalizer=normalizer, progress=progress)
```

`backend/app/evaluation/cli.py:370-375`

```python
        outputs = write_reports(
            args.output_dir,
            normalization=args.normalization,
            result=result,
            provenance=provenance,
        )
```

**Implementation boundaries:** FILLY delegates final-output edit matching and _prf to the adjacent Grammar-Error-Correction/src/filly_gec/evaluation/edit_metrics.py checkout. FILLY uses final_output_edit_counts(source, target, output) and aggregates its returned counts; the edit-alignment algorithm itself is external to this repository. The evaluation CSV supplies one shared final target and no independent normalization-only gold. Normalization-stage ERR therefore compares raw and normalized text against that shared target; it is an operational stage comparison, not standalone normalization accuracy. A zero baseline yields None/N/A. P/R/F0.5 uses pooled TP/FP/FN counts. Final-system ERR is a separate fraction from raw input to final GEC output. The optional correction-tag column is retained as metadata and does not replace the target or participate in scoring. The selected excerpts omit the evaluator's category aggregation and paired delta construction, report field declarations, CLI parser/setup, and provenance implementation; their enclosing function ranges and omitted spans are recorded above.

## 3. Frontend

index.html provides the root element; main.jsx renders App; App injects fillyTemplate.html and calls initFillyApp; initFillyApp wires Check Text to processText; processText calls analyzeText; the API adapter posts to /api/v1/analyze by default or to VITE_API_BASE_URL; processApiResponse normalizes suggestions and segments the captured text. renderEditor turns pending segments into highlighted spans. acceptSuggestions and ignoreSuggestion change suggestion status; deriveResolvedOutput applies pending and accepted edits to the submitted text, and renderOutputDisplay sends that result to the final-output markup helper.

### Function Name: postText, analyzeText

**Source:** `frontend/src/api/fillyApi.js` | **Location:** 37-47 | **Module:** Frontend

#### 6. Data Structures, Algorithms, and Control

**Data Structures** postText packages the editor text as a JSON object; analyzeText supplies the endpoint path.

**Algorithms** POST the captured text to the shared request helper and return its promise.

**Control** The request helper handles response parsing and errors; this adapter chooses the analyze route used by Check Text.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`frontend/src/api/fillyApi.js:37-47`

```javascript

function postText(path, text) {
  return requestJson(path, {
    method: 'POST',
    body: JSON.stringify({ text }),
  })
}

export function analyzeText(text) {
  return postText('/analyze', text)
}
```

### Function Name: processText

**Source:** `frontend/src/fillyApp.js` | **Location:** 365-415 | **Module:** Frontend

#### 6. Data Structures, Algorithms, and Control

**Data Structures** A request ID, captured editor text, and shared analysis state identify whether an asynchronous result still belongs to the current editor contents.

**Algorithms** Await analysis, ignore responses made stale by a later request or text edit, normalize the valid response, store result and suggestion state, then rerender.

**Control** Current errors update the failure state and message. Stale success and failure responses return without replacing newer state.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`frontend/src/fillyApp.js:365-415`

```javascript
async function processText() {
  const editor = document.getElementById('editorTextarea');
  const text = editor.value;
  if (!text.trim()) {
    showToast('Please enter some text to check.');
    editor.focus();
    return;
  }

  const requestId = ++analysisRequestId;
  updateAnalysisUiState({ type: 'check-started' });
  currentAnalysisText = null;
  window.segments = [];
  window.suggestions = {};
  activeSuggestionId = null;
  removeActiveTooltip();
  clearEditorHighlights();
  setAnalyzeLoading(true);
  document.getElementById('outputDisplay').innerHTML =
    '<div class="processing-state"><div class="spinner"></div><span>Analyzing your Filipino text…</span></div>';
  document.getElementById('recsBody').innerHTML =
    '<div class="recs-empty"><div class="spinner"></div><p>Analyzing…</p></div>';
  document.getElementById('recsCount').textContent = 'Suggestions (…)';
  const bulkActions = document.querySelector('.recs-bulk-actions');
  if (bulkActions) bulkActions.style.display = 'none';

  try {
    const data = await analyzeText(text);
    if (requestId !== analysisRequestId || editor.value !== text) return;

    const analysis = processApiResponse(text, data);
    currentAnalysisText = text;
    window.segments = analysis.segments;
    window.suggestions = analysis.suggestions;
    updateAnalysisUiState({ type: 'check-succeeded', text, result: analysis.result });
    trackAnalytics(Object.values(analysis.suggestions));
    reRenderAll();
  } catch (error) {
    if (requestId !== analysisRequestId || editor.value !== text) return;
    updateAnalysisUiState({ type: 'check-failed' });
    showAnalysisError(error);
  } finally {
    if (requestId === analysisRequestId) {
      if (analysisUiState.loading) {
        updateAnalysisUiState({ type: 'check-failed' });
        renderOutputDisplay();
        renderRecs();
      }
      setAnalyzeLoading(false);
    }
  }
```

### Function Name: ignoreSuggestion, acceptSuggestions

**Source:** `frontend/src/fillyApp.js` | **Location:** 564-574, 582-602 | **Module:** Frontend

#### 6. Data Structures, Algorithms, and Control

**Data Structures** Each suggestion object has a status; the full suggestion map is passed to output derivation, while accepted and ignored counts are tracked separately.

**Algorithms** Ignoring marks one pending item ignored. Accepting marks selected items accepted, derives the output against the analyzed text, then rerenders the editor and output.

**Control** Both paths reject missing or resolved items; text mismatch marks the analysis stale. Failed safe application also invalidates the analysis, while successful changes update analytics and rerender.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`frontend/src/fillyApp.js:564-574`

```javascript
function ignoreSuggestion(id) {
  const suggestion = window.suggestions[id];
  if (!suggestion || suggestion.status !== 'pending') return;
  if (currentAnalysisText !== document.getElementById('editorTextarea').value) { markAnalysisStale(); return; }
  suggestion.status = 'ignored';
  removeActiveTooltip();
  activeSuggestionId = null;
  ANALYTICS.ignoredSuggestions++;
  updateAnalytics();
  reRenderAll();
}
```

`frontend/src/fillyApp.js:582-602`

```javascript
function acceptSuggestions(selectedSuggestions) {
  const editor = document.getElementById('editorTextarea');
  const suggestions = Object.values(window.suggestions);
  const current = currentAnalysisText === editor.value;
  selectedSuggestions.forEach((suggestion) => { suggestion.status = 'accepted'; });
  const applied = current
    ? deriveResolvedOutput(currentAnalysisText, suggestions)
    : { ok: false, reason: 'The editor text changed after analysis.' };

  if (!applied.ok) {
    markAnalysisStale();
    showToast('Suggestions were stale. Analyze the current text again.');
    return;
  }

  activeSuggestionId = null;
  removeActiveTooltip();
  ANALYTICS.acceptedSuggestions += selectedSuggestions.length;
  updateAnalytics();
  reRenderAll();
}
```

### Function Name: renderEditor, renderOutputDisplay

**Source:** `frontend/src/fillyApp.js` | **Location:** 433-483 | **Module:** Frontend

#### 6. Data Structures, Algorithms, and Control

**Data Structures** window.segments contains plain-text or suggestion-linked slices; window.suggestions maps IDs to status and replacement metadata. HTML parts are accumulated before one editor update.

**Algorithms** Escape unchanged text; wrap pending non-empty spans in source-specific highlight elements, and render zero-width suggestions as insertion markers. For output, derive corrected text from the submitted text and current suggestion statuses, then pass it to the markup builder.

**Control** Resolved or missing suggestions render as plain text. If there is no result, show the placeholder; stale results keep the last resolved output and display a stale notice through the markup helper.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`frontend/src/fillyApp.js:433-483`

```javascript
function renderEditor() {
  const editor = document.getElementById('editorTextarea');
  if (currentAnalysisText === null) {
    const plainText = editor.value;
    editor.textContent = plainText;
    return;
  }

  const htmlParts = [];
  window.segments.forEach((segment) => {
    if (!segment.suggestionId) {
      htmlParts.push(escH(segment.text));
      return;
    }

    const suggestion = window.suggestions[segment.suggestionId];
    if (!suggestion || suggestion.status !== 'pending') {
      htmlParts.push(escH(segment.text));
      return;
    }

    const className = 'underline-' + suggestionClass(suggestion);
    if (segment.insertion) {
      htmlParts.push('<span class="original-highlight insertion-marker ' + className
        + '" data-sug-id="' + escH(suggestion.id) + '" aria-label="Suggested insertion"></span>');
    } else {
      htmlParts.push('<span class="original-highlight ' + className
        + '" data-sug-id="' + escH(suggestion.id) + '">' + escH(segment.text) + '</span>');
    }
  });

  editor.innerHTML = htmlParts.join('');
  attachEditorListeners();
}
function renderOutputDisplay() {
  const out = document.getElementById('outputDisplay');
  const result = analysisUiState.result;
  if (!result) {
    renderOutputPlaceholder();
    return;
  }

  if (!analysisUiState.stale) {
    const resolved = deriveResolvedOutput(analysisUiState.submittedText, Object.values(window.suggestions));
    if (!resolved.ok) { showToast(resolved.reason); return; }
    resolvedOutputText = resolved.text;
  }
  out.innerHTML = buildFinalOutputMarkup({ ...result, corrected_text: resolvedOutputText }, analysisUiState.stale);
  document.getElementById('outputChars').textContent =
    Array.from(resolvedOutputText).length + ' characters';
}
```

### Function Name: applySelectedSuggestionsSafely, deriveResolvedOutput

**Source:** `frontend/src/suggestions.js` | **Location:** 90-115, 150-154 | **Module:** Frontend

#### 6. Data Structures, Algorithms, and Control

**Data Structures** A copied, ordered list of non-overlapping source spans is applied to a captured original string; accepted and pending items participate in the final preview, while ignored items do not.

**Algorithms** Validate every offset and original-text match before mutation, then apply edits from right to left so earlier offsets remain stable as replacement lengths change.

**Control** Invalid, overlapping, duplicate-start, or stale spans return a failure result without partial output. deriveResolvedOutput filters by status before delegating to the safe applicator.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`frontend/src/suggestions.js:90-115`

```javascript
function applySelectedSuggestionsSafely(text, suggestions) {
  const selected = suggestions
    .slice()
    .sort((left, right) => left.start - right.start || left.end - right.end)

  let previousEnd = -1
  let previousStart = -1
  for (const suggestion of selected) {
    if (!Number.isSafeInteger(suggestion.start) || !Number.isSafeInteger(suggestion.end)
      || suggestion.start < 0 || suggestion.end < suggestion.start || suggestion.end > text.length
      || suggestion.start < previousEnd || suggestion.start === previousStart
      || text.slice(suggestion.start, suggestion.end) !== suggestion.original) {
      return { ok: false, text, reason: 'Suggestions no longer match the editor text.' }
    }
    previousStart = suggestion.start
    previousEnd = suggestion.end
  }

  let updatedText = text
  for (const suggestion of selected.reverse()) {
    updatedText = updatedText.slice(0, suggestion.start)
      + suggestion.replacement
      + updatedText.slice(suggestion.end)
  }
  return { ok: true, text: updatedText }
}
```

`frontend/src/suggestions.js:150-154`

```javascript
export function deriveResolvedOutput(originalText, suggestions) {
  return applySelectedSuggestionsSafely(originalText, suggestions.filter(
    (suggestion) => suggestion.status === 'pending' || suggestion.status === 'accepted',
  ))
}
```

**Implementation boundaries:** These excerpts document browser orchestration and suggestion decisions; they do not show backend analysis algorithms. The browser expects a response containing the original, normalized, and corrected text plus suggestion offsets and replacements. normalizeSuggestions converts Unicode code-point offsets to JavaScript UTF-16 indices and verifies source spans; the backend schema and offset convention remain interface dependencies. Small setup, bulk-action, and rendering helpers are omitted for brevity; exact source spans appear below. The generic requestJson implementation is also omitted, while its postText and analyzeText call site is included.

## 4. Backend

main lifespan -> request validation -> get_filly_pipeline -> analyze_pipeline -> FillyPipeline.analyze -> PipelineAnalyzeResponse

### Function Name: lifespan

**Source:** `backend/app/main.py` | **Location:** 26-77 | **Module:** Backend

#### 6. Data Structures, Algorithms, and Control

**Data Structures** Application state stores one loaded normalizer, GEC service and FillyPipeline. Settings supply artifact paths, device and iteration count.

**Algorithms** Initialize the database, load normalization resources and GEC checkpoint, then publish the shared pipeline. App setup separately registers CORS and the /api/v1 router.

**Control** Readiness stays false until loading succeeds; a startup exception prevents readiness. The finally clause clears readiness at shutdown.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`backend/app/main.py:26-77`

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ──
    logger.info("=" * 60)
    logger.info("  FILLY v%s starting up", settings.APP_VERSION)
    logger.info("  Database: %s", settings.DATABASE_URL)
    logger.info("=" * 60)

    app.state.filly_ready = False

    # Initialize database tables
    init_db()
    logger.info("Database tables initialized")

    # The GEC loader reads its checkpoint path from the process environment.
    # Resolve the configured path once at startup so resources are not loaded
    # for individual requests.
    os.environ["GECTOR_MODEL_PATH"] = str(settings.GECTOR_MODEL_PATH)

    from app.services.normalizer import get_normalizer
    from app.services.gec import get_gec_service
    from app.services.filly_pipeline import FillyPipeline

    normalizer = get_normalizer(
        rules_path=settings.NORMALIZER_RULES_PATH,
        vocabulary_path=settings.NORMALIZER_VOCAB_PATH,
    )
    requested_device = None if settings.DEVICE.lower() == "auto" else settings.DEVICE.lower()
    gec_service = get_gec_service(device=requested_device)
    app.state.filly_pipeline = FillyPipeline(
        normalizer,
        gec_service,
        iterations=settings.GECTOR_ITERATIONS,
    )
    app.state.filly_device = str(getattr(gec_service, "device", settings.DEVICE))
    app.state.filly_ready = True
    logger.info(
        "FILLY services ready (normalizer automatic rules=%d, curated rules=%d, vocabulary=%d, GEC device=%s, iterations=%d)",
        len(normalizer.rules),
        len(normalizer.curated_mappings),
        len(normalizer.vocabulary),
        app.state.filly_device,
        settings.GECTOR_ITERATIONS,
    )

    try:
        yield
    finally:
        app.state.filly_ready = False

    # ── Shutdown ──
    logger.info("FILLY shutting down")
```

### Function Name: TextRequest

**Source:** `backend/app/schemas/schemas.py` | **Location:** 11-12 | **Module:** Backend

#### 6. Data Structures, Algorithms, and Control

**Data Structures** Pydantic request model requires a string text field bounded by MAX_INPUT_LENGTH (default 5000 characters).

**Algorithms** FastAPI validates the JSON body before the endpoint executes. PipelineAnalyzeResponse serializes original, normalized and corrected text, original-relative suggestions, normalization details and GEC passes.

**Control** Missing, invalid or overlong input receives validation errors; empty strings are allowed. No language validation is imposed.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`backend/app/schemas/schemas.py:11-12`

```python
class TextRequest(BaseModel):
    text: str = Field(..., max_length=settings.MAX_INPUT_LENGTH)
```

### Function Name: get_filly_pipeline

**Source:** `backend/app/api/endpoints.py` | **Location:** 36-41 | **Module:** Backend

#### 6. Data Structures, Algorithms, and Control

**Data Structures** The request references app.state and returns the startup-loaded FillyPipeline.

**Algorithms** Dependency injection retrieves the shared resource rather than loading models per request.

**Control** Missing pipeline or false readiness raises HTTP 503.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`backend/app/api/endpoints.py:36-41`

```python
def get_filly_pipeline(request: Request) -> FillyPipeline:
    """Return the startup-loaded pipeline; never initialize models per request."""
    pipeline = getattr(request.app.state, "filly_pipeline", None)
    if pipeline is None or not getattr(request.app.state, "filly_ready", False):
        raise HTTPException(status_code=503, detail="FILLY services are not ready")
    return pipeline
```

### Function Name: analyze_pipeline

**Source:** `backend/app/api/endpoints.py` | **Location:** 106-116 | **Module:** Backend

#### 6. Data Structures, Algorithms, and Control

**Data Structures** TextRequest feeds a typed PipelineAnalyzeResponse containing stage details and suggestions.

**Algorithms** POST /api/v1/analyze passes request.text to pipeline.analyze; FastAPI serializes the returned result. The browser API client posts JSON and surfaces backend error details.

**Control** GECInputTooLong becomes HTTP 422. Other exceptions propagate to the framework; this handler has no catch-all recovery. Configured iterations apply despite its older five-pass docstring.

#### Source Code

Only the stated ranges are reproduced; other statements are omitted.

`backend/app/api/endpoints.py:106-116`

```python
@v1_router.post("/analyze", response_model=PipelineAnalyzeResponse)
def analyze_pipeline(
    request: TextRequest,
    pipeline: FillyPipeline = Depends(get_filly_pipeline),
):
    """Run normalization followed by five dependent GEC passes."""
    logger.info("Running FILLY pipeline (%d chars)", len(request.text))
    try:
        return pipeline.analyze(request.text)
    except GECInputTooLong as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
```

**Implementation boundaries:** Settings currently default to one GEC iteration; environment overrides can change this. Older five-pass comments and tests do not define current runtime configuration. Document persistence, upload and analytics endpoints are outside the active versioned text-analysis path.
