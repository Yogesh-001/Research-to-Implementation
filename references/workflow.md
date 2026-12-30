# Host workflow

Run from the skill root with your configured Python interpreter. Use absolute paths for PDF, RUN and proposals. All commands are local. The same host can perform each reasoning stage; a separate review pass is not independent mathematical verification.

```text
python -m pipeline.host_workflow ingest PAPER.pdf --run RUN --image-pages 3
python -m pipeline.host_workflow specification --run RUN --input specs-proposal.json
python -m pipeline.host_workflow review --run RUN --input review-proposal.json
python -m pipeline.host_workflow blueprint --run RUN --input blueprint-proposal.json
python -m pipeline.host_workflow candidate --run RUN --input candidate.py.txt
python -m pipeline.host_workflow status --run RUN
```

Use proposal filenames outside the committed run artifacts. Ingest creates RUN; do not pre-create it. A rejected proposal does not advance the checkpoint. A valid negative review advances to specification attempt 2 or blocks the run. Numbered specs and reviews remain available. Read state.json for current stage and artifact checksums; the hashes detect accidental changes, not malicious rewriting of the checkpoint. Avoid simultaneous writers and keep artifacts private unless the user authorizes disclosure.

## Specification

Read the source IDs in paper.txt. Use distinct F1, F2, etc. IDs. Every fact has kind math, architecture or implementation, and one to three existing source_ids. Keep mathematical_formulations entries linked to math facts and architectural_components entries linked to architecture facts. Never invent a quote or reference. The tool resolves excerpts directly from original text. Visual evidence supplements textual anchors; if an image-only equation cannot be grounded, disclose it and stop or narrow scope with approval. Cover all essential equations and architecture relevant to the requested component. Do not include claims about unrelated experiments unless needed for implementation.

Illustrative schema (replace ALL content and IDs with the actual paper):
```json
{
  "model_name": "Example",
  "summary": "Scoped operation from the paper",
  "facts": [
    {"id":"F1","kind":"math","statement":"Output is twice the input.","source_ids":["P001-S001"]},
    {"id":"F2","kind":"architecture","statement":"A single scale layer computes the output.","source_ids":["P001-S001"]}
  ],
  "mathematical_formulations":[{"fact_id":"F1","description":"Scaling","math_notation":"y = 2x"}],
  "architectural_components":[{"fact_id":"F2","name":"Scale","description":"One scale layer"}],
  "assumptions":["Tensor dtype is chosen by the caller."]
}
```

## Review

Use the current specs-N.json; inspect paper.txt and relevant images again. Check all facts, assumptions, omissions and conflicts. Use supported, contradicted or insufficient_evidence. Cite valid source_ids; contradictions require evidence. Put coverage defects in issues. A review with all facts supported and no issues is accepted by the gate.

```json
{
  "fact_checks":[
    {"id":"F1","status":"supported","reason":"The equation states this.","source_ids":["P001-S001"]},
    {"id":"F2","status":"supported","reason":"The architecture description states this.","source_ids":["P001-S001"]}
  ],
  "issues":[]
}
```

For an issue use {"description":"Missing required equation or qualification","source_ids":["P001-S002"]}. Do not change verdicts to satisfy the script. If a second valid review fails, explain the block to the user. A malformed format can be corrected once, without changing technical findings.

## Blueprint

Read approved specs-N.json, review-N.json and retrieval.json (offline lexical retrieval of PyTorch hints, not vector RAG). Every fact must have a class mapping. State interfaces, shapes and engineering choices. Keep the scope agreed with the user. If a missing dependency or equation blocks implementation, stop instead of fabricating.

```json
{
  "model_name":"Example",
  "classes":[{"name":"Scale","constructor_signature":"__init__(self)","forward_signature":"forward(self, x)","forward_logic":"Return 2*x; preserve input shape."}],
  "fact_coverage":{"F1":{"classes":["Scale"],"implementation":"Multiply input by two."},"F2":{"classes":["Scale"],"implementation":"Use a single torch.nn.Module."}},
  "engineering_assumptions":["Preserve dtype and device."]
}
```

## Candidate

Read blueprint.json including the bound research contract. Generate plain Python, not fenced Markdown. Document assumptions and edge cases; avoid unrelated components, downloads or network calls. Structural checking parses and compiles the text and checks class names, never runs it. Use a single format correction if necessary. Save the accepted candidate from RUN/implementation.py.txt, not an unchecked proposal.
