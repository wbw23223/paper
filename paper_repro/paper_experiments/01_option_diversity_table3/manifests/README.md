# Manifests

Generated manifests are JSONL with `workflow_id`, `problem`, `gold`,
`arrival_s`, `quality_target`, and `dataset`. Formal target counts are MATH 152,
HumanEval 84, and PubMedQA 152. Keep development IDs disjoint from formal IDs.
Full text manifests are generated on the server and ignored by Git; only this
schema and optional ID lists belong in the repository.
