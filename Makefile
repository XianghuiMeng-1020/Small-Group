PY      ?= python
WORKERS ?= 4
SHARDS  ?= 3
WORK    ?= work

.PHONY: install test reproduce figures data-verify tables rebuild resume clean

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

# Regenerate every headline table from the archived solved releases and check
# that each CSV is byte-identical to the committed result (minutes, no raw data).
reproduce:
	$(PY) -m smallgroup.check
	$(PY) -m pytest -q
	$(PY) -m smallgroup.pipeline.verify_reproduction

figures:
	$(PY) -m smallgroup.pipeline.make_figures

data-verify:
	$(PY) -m smallgroup.get_data verify

tables:
	$(PY) -m smallgroup.data.build_tables
	$(PY) -m smallgroup.data.validate_tables

# Full rebuild from raw data. Multi-day, solver-time dependent.
rebuild: tables
	$(PY) -m smallgroup.pipeline.solve_common_core --workers $(WORKERS)
	$(PY) -m smallgroup.pipeline.face_parallel --src $(WORK)/solve/checkpoint.sqlite --out $(WORK)/solve/face_recompute.sqlite --workers $(WORKERS)
	$(PY) -m smallgroup.pipeline.series_bounds --src $(WORK)/solve/checkpoint.sqlite --faces $(WORK)/solve/face_recompute.sqlite --out $(WORK)/solve/series_bounds.sqlite --workers $(WORKERS)
	$(PY) -m smallgroup.pipeline.apply_face
	$(MAKE) resume

# Later stages. Start here after unpacking the solver state (see README).
resume:
	$(PY) -m smallgroup.pipeline.export_results
	$(PY) -m smallgroup.pipeline.build_registry
	$(PY) -m smallgroup.pipeline.equivalence
	for s in $$(seq 0 $$(($(SHARDS)-1))); do SMALLGROUP_SHARD=$$s SMALLGROUP_NSHARDS=$(SHARDS) $(PY) -m smallgroup.pipeline.complete_releases; done
	for s in $$(seq 0 $$(($(SHARDS)-1))); do SMALLGROUP_SHARD=$$s SMALLGROUP_NSHARDS=$(SHARDS) $(PY) -m smallgroup.pipeline.recover_masks; done
	$(PY) -m smallgroup.pipeline.completion_face
	$(PY) -m smallgroup.pipeline.completion_summaries
	$(PY) -m smallgroup.pipeline.exact_continuation --phase regression
	$(PY) -m smallgroup.pipeline.exact_continuation --phase equiv
	$(PY) -m smallgroup.pipeline.exact_continuation --phase assist
	for s in 0 1; do $(PY) -m smallgroup.pipeline.exact_continuation --phase primary --shard $$s --nshards 2; done
	$(PY) -m smallgroup.pipeline.headline_face
	$(PY) -m smallgroup.pipeline.oulad_questions
	$(PY) -m smallgroup.pipeline.aggregate_results --out $(WORK)/rebuilt_evidence

clean:
	rm -rf $(WORK) .pytest_cache .ruff_cache
