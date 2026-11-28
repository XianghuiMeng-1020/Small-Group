"""Independent-enumeration and label-boundary checks used by the verification stage."""

from smallgroup.pipeline import verify_reproduction as vr


def test_synthetic_tables_match_enumeration():
    out = vr.synthetic()
    assert len(out["cases"]) == 12
    for case in out["cases"]:
        assert case.get("pass", True), case


def test_answerability_boundaries():
    results = vr.answerability_boundaries()
    assert results
    assert all(item["pass"] for item in results)
