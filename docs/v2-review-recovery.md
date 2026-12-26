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
  and creates a new run; it cannot bypass a rejected extraction or the source
  review gate. The old directory is untouched.
- The current resume feature starts at the extraction checkpoint. It does not
  resume directly from a later approved review or a generated blueprint, and
  does not attempt to bypass service quotas or manage billing.

## Local example

```powershell
& ".\.venv\Scripts\python.exe" main.py output/rmsnorm.pdf --resume output/FAILED_RUN_ID
```

Replace `FAILED_RUN_ID` with the actual failed run directory. Keep the same
model and image selection. A completed generated candidate is still not
mathematically verified. Numerical verification in an isolated execution
environment remains the next substantive milestone.
