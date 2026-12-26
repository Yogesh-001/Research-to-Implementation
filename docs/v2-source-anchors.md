# Source anchors and text-first ingestion

## Observed local behavior

The first milestone-2 live calls to the configured Gemini 3.8 Flash endpoint
returned HTTP 503, then HTTP 429. A minimal text request succeeded. A full
text-only RMSNorm extraction subsequently returned eight facts from 14 pages
(46,390 extracted characters), but the exact-quotation gate rejected the first
fact because the returned quote did not match its claimed page. These observations
do not establish the precise quota condition, why F1 mismatched, or whether the
eight facts were mathematically correct.

## Revision

- Chunk each extracted PDF page into contiguous source segments of at most
  450 characters, preferring nearby whitespace boundaries. Assign stable IDs
  such as `P003-S004` (PDF page 3, segment 4). Preserve original excerpt text.
- Supply all indexed text, subject to the existing explicit labelled-text
  budget. The analyst selects one to three source IDs per fact; it does not
  generate quotations. Resolve selected IDs to the actual excerpts locally.
  Unknown or duplicate IDs, missing anchors and conflicting supplied evidence
  are rejected. The model reviewer independently evaluates the **interpretation**
  and can cite the same IDs for contradictions or coverage issues.
- Default to zero rendered page images. Use `--image-pages 3,7` to selectively
  provide up to three explicit PDF pages if text is inadequate. The page numbers
  refer to PDF positions, not printed page labels. This reduces unnecessary
  multimodal input for the default path, but does not guarantee avoidance of
  provider quotas. The document is still sent in full as indexed text; these
  source segments are **not** separate LLM requests.
- Preserve `source-index.json`, attempt-specific outputs, resolved facts, review,
  and input-mode metadata in the local run directory. No generated code executes.

## Limits

Exact source IDs prove that an excerpt exists in the parsed PDF, not that it
supports the model's claim. The reviewer uses the configured model in a second
call and can make correlated mistakes. Text extraction may lose equations or
diagrams; choose visual pages as necessary. OCR, multi-request document batching,
automatic quota-aware scheduling and resume beyond extraction, and independent numerical validation are
not implemented here. No accuracy improvement is claimed until measured.

See [review recovery](v2-review-recovery.md) for extraction-checkpoint resumption and saved raw review responses.
