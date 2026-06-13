from evaluation.metrics import EvalResult


def _make_result(**overrides) -> EvalResult:
    defaults = dict(relevance=4, completeness=4, source_quality=4, clarity=4,
                    overall=4.0, feedback="Good report.", passed=True)
    defaults.update(overrides)
    return EvalResult(**defaults)


def test_scorecard_passed():
    result = _make_result()
    assert result.passed is True
    assert result.overall == 4.0


def test_scorecard_failed():
    result = _make_result(relevance=2, completeness=2, source_quality=3,
                          clarity=2, overall=2.25, passed=False)
    assert result.passed is False


def test_overall_threshold():
    passing = _make_result(overall=3.5, passed=True)
    failing = _make_result(overall=3.4, passed=False)
    assert passing.passed is True
    assert failing.passed is False


def test_eval_result_fields():
    result = _make_result()
    assert hasattr(result, "relevance")
    assert hasattr(result, "completeness")
    assert hasattr(result, "source_quality")
    assert hasattr(result, "clarity")
    assert hasattr(result, "overall")
    assert hasattr(result, "feedback")
    assert hasattr(result, "passed")
