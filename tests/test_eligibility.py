"""Offline tests for the deterministic rule engine (no LLM/network required)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eligibility import Applicant, check_eligibility  # noqa: E402


def test_fully_eligible():
    d = check_eligibility(
        Applicant(name="John", age=30, salary=60000, loan_amount=500000, credit_score=750)
    )
    assert d.eligible is True
    assert all(c.passed for c in d.checks)
    assert d.recommendations == []


def test_low_credit_score_rejected():
    d = check_eligibility(
        Applicant(name="Amy", age=28, salary=40000, loan_amount=100000, credit_score=650)
    )
    assert d.eligible is False
    assert any("credit" in r.lower() for r in d.recommendations)
    assert any("Reapply after 3 months" in r for r in d.recommendations)


def test_loan_exceeds_limit():
    # monthly salary 60000 -> max loan 10 x 60000 = 600000
    d = check_eligibility(
        Applicant(name="Ravi", age=35, salary=60000, loan_amount=700000, credit_score=760)
    )
    loan_check = next(c for c in d.checks if c.name == "Loan Amount")
    assert loan_check.passed is False
    assert d.eligible is False


def test_underage_rejected():
    d = check_eligibility(
        Applicant(name="Teen", age=19, salary=50000, loan_amount=10000, credit_score=720)
    )
    assert d.eligible is False
    age_check = next(c for c in d.checks if c.name == "Age")
    assert age_check.passed is False


if __name__ == "__main__":
    for fn in [
        test_fully_eligible,
        test_low_credit_score_rejected,
        test_loan_exceeds_limit,
        test_underage_rejected,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")
    print("\nAll rule-engine tests passed.")
