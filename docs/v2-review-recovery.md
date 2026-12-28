# Recovering from reviewer response errors and API interruptions

## Observed failure

A live text-only run using Gemini Helium indexed 119 segments across the
14-page RMSNorm paper, produced 24 facts and passed local source-ID validation.
The next model call stopped with `Specification Reviewer: invalid source ID
list`. The old reviewer validated its response before it could be saved, so
the exact offending value is not known. This is not evidence that the
24 grounded fact interpretations were correct.

## Recovery

- The extraction contract still requires one to three existing source IDs.
  For reviewer responses only, allow an unambiguous singleton ID string or
  comma-separated ID string to normalize to a list, and allow up to twelve
  actual source anchors for a review finding. Do not use fuzzy matching,
  fabricate citations, discard invalid IDs, or accept a contradiction without
  evidence. Validation identifies the offending fact or issue.
- Save raw reviewer responses as text before JSON and contract validation.
  One format-correction request is allowed; it does not repeat research
  extraction. A provider error ends the application-level attempt immediately.
  A substantive rejection follows the existing one-re-extraction policy.
- Use `--resume RUN_DIR` to reuse the last locally valid extraction from a
  failed or interrupted run. The program re-ingests the PDF with the same
  selected visual pages, checks its SHA-256 hash, exact source index, configured
  model and source-contract version, checks the previous fact count, and
  revalidates every source ID. Resume preserves the extraction attempt number
  and creates a new run; it cannot bypass the source review gate. The old
  directory is untouched. If a completed first review requested a revision
  and the revision was interrupted, resume verifies that saved review and
  continues directly with attempt two. Both prior artifacts are copied into
  the new run and the revised extraction must pass a new review.
- Resume now also supports accepted reviews and completed blueprints. It
  checks artifact digests where recorded, then revalidates the saved research
  contract and review before continuing. It does not bypass service quotas
  or manage billing. See the [README](../README.md) for the current commands.

## Local example

```powershell
& ".\.venv\Scripts\python.exe" main.py output/rmsnorm.pdf --resume output/FAILED_RUN_ID
```

Replace `FAILED_RUN_ID` with the actual failed run directory. Keep the same
model and image selection. A completed generated candidate is still not
mathematically verified. Numerical verification in an isolated execution
environment remains the next substantive milestone.

## Observed follow-up

The resumed Helium reviewer returned supported verdicts for all 24 facts but
raised one coverage/consistency issue: the scale-invariance analysis needed
positive-scale qualifications, including the gradient claims. This was a
theoretical caveat, not a numerical test. The original pRMSNorm rounding
comparison was later corrected (ceiling matches the paper). The next extraction request returned HTTP 503. Pending-
revision recovery now preserves that completed review and does not spend
another reviewer request on the same first extraction. Revision feedback
includes supported IDs, rejected checks and material issues, with source IDs
rather than repeated source excerpts. Prompts distinguish theorem conditions
from actual implementation input constraints. The existing strict gate and
one remaining revision are preserved.
