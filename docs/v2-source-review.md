# V2 milestone 2: source-grounded specification review

> Historical milestone description: see the [source-anchor follow-up](v2-source-anchors.md) for the current text-first, source-ID contract.

## Motivation

In the V1 pRMSNorm experiment, the ceiling-based subset calculation was
already present in the extracted specification. Its self-generated tensor shape
test did not distinguish rounding conventions. The original floor-based
comparator was later corrected: ceiling matches the paper, whereas the authors'
PyTorch code uses floor. See [baseline findings](v2-baseline.md).

Milestone 1 was confirmed locally on Windows: 20/20 tests passed, all five
component checks passed, and a real Gemini 3.8 Flash run created an explicitly
unverified RMSNorm candidate. Those are reliability results, not numerical
correctness results.

## Milestone 2 flow

- Supply full extractable text with one-based PDF page labels, rather than the
  original first 10,000 characters; a 160,000-character budget fails closed.
  The first three page renders supplement text. Scanned-only papers require
  OCR, which is not yet implemented.
- Require identifiable source-grounded facts for mathematical formulations,
  architecture and implementation constraints. Require explicit assumptions for
  choices the paper does not prescribe.
- Check exact contiguous quote anchors (Unicode NFC and whitespace normalization
  only). A valid quote does **not** prove the model interpreted it correctly.
- A separate reviewer model call evaluates every fact, audits specification
  coverage, and raises contradictions or missing implementation details. The
  gate accepts only a complete review with all facts supported and no material
  issues. The reviewer currently uses the same configured model, so correlated
  mistakes remain possible.
- Allow one re-extraction after a source-contract rejection or substantive
  model review rejection; retain attempt files. Invalid provider responses or
  dependency failures stop rather than continuing with fabricated fallbacks.
- On acceptance, require every fact ID in a blueprint coverage mapping to real
  classes, and attach a copy of the original reviewed contract for the code
  generator. This is traceability, not verification that code obeys facts.
- Leave the candidate unexecuted and mathematically unverified. A blocked
  specification produces no candidate.

## Local validation

Run the unit tests and then the same public RMSNorm PDF used for V1:

```powershell
& ".\.venv\Scripts\python.exe" -m unittest discover -s tests -v
& ".\.venv\Scripts\python.exe" main.py output\rmsnorm.pdf
```

Inspect `report.json`, `specs.json`, `spec-review.json` and the candidate
as text. If blocked, inspect the attempt files. Compare the partial subset
rule and epsilon convention to the actual paper and the retained baseline.
Do not execute unreviewed code; no independent isolated execution backend is
included in this milestone.

## Limitations and next steps

Exact quotation matching may reject valid paraphrases or equations that PDF
text extraction cannot represent faithfully. The initial three page images do
not cover all later diagrams. The model's source review may still be wrong,
and the coverage mapping cannot prove code correctness. For a meaningful
quality claim, implement independent reference tests (including the pRMSNorm
non-integer subset case), run them in genuinely isolated execution, report
before/after results across multiple papers, and only then enable bounded
repair. No numerical gain is claimed for milestone 2.
