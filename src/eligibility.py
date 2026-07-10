"""Feature 2 + 3: Deterministic rule engine and recommendations.

The rule engine is pure Python (no LLM) so decisions are auditable and
reproducible. The LLM layer (see tools.py / agent.py) explains these
deterministic results in natural language.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import config

RULES = config.RULES


@dataclass
class Applicant:
    name: str = "Applicant"
    age: Optional[int] = None
    salary: Optional[float] = None          # monthly salary
    loan_amount: Optional[float] = None
    credit_score: Optional[int] = None

    @property
    def monthly_salary(self) -> Optional[float]:
        # `salary` is captured as a monthly figure (per the case-study examples).
        return self.salary


@dataclass
class RuleResult:
    name: str
    passed: bool
    detail: str


@dataclass
class EligibilityDecision:
    eligible: bool
    applicant: Applicant
    checks: List[RuleResult] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)

    @property
    def reasons(self) -> List[str]:
        return [c.detail for c in self.checks]

    def to_dict(self) -> Dict:
        return {
            "eligible": self.eligible,
            "applicant": {
                "name": self.applicant.name,
                "age": self.applicant.age,
                "salary": self.applicant.salary,
                "loanAmount": self.applicant.loan_amount,
                "creditScore": self.applicant.credit_score,
            },
            "checks": [
                {"name": c.name, "passed": c.passed, "detail": c.detail}
                for c in self.checks
            ],
            "recommendations": self.recommendations,
        }


def _fmt(value: Optional[float]) -> str:
    return "N/A" if value is None else f"{value:,.0f}"


def check_eligibility(applicant: Applicant) -> EligibilityDecision:
    """Apply the four business rules and return a full decision."""
    checks: List[RuleResult] = []

    # Rule 1: Age >= 21
    if applicant.age is None:
        checks.append(RuleResult("Age", False, "Age not provided."))
    else:
        ok = applicant.age >= RULES["min_age"]
        checks.append(RuleResult(
            "Age", ok,
            f"Age criteria {'satisfied' if ok else 'not met'} "
            f"(provided {applicant.age}, required >= {RULES['min_age']})."
        ))

    # Rule 2: Salary >= 30,000
    if applicant.salary is None:
        checks.append(RuleResult("Salary", False, "Salary not provided."))
    else:
        ok = applicant.salary >= RULES["min_salary"]
        checks.append(RuleResult(
            "Salary", ok,
            f"Salary criteria {'satisfied' if ok else 'not met'} "
            f"(provided {_fmt(applicant.salary)}, required >= {_fmt(RULES['min_salary'])})."
        ))

    # Rule 3: Credit score >= 700
    if applicant.credit_score is None:
        checks.append(RuleResult("Credit Score", False, "Credit score not provided."))
    else:
        ok = applicant.credit_score >= RULES["min_credit_score"]
        checks.append(RuleResult(
            "Credit Score", ok,
            f"Credit score {'acceptable' if ok else 'too low'} "
            f"(provided {applicant.credit_score}, required >= {RULES['min_credit_score']})."
        ))

    # Rule 4: Loan amount <= 10 x monthly salary
    if applicant.loan_amount is None or applicant.salary is None:
        checks.append(RuleResult(
            "Loan Amount", False,
            "Loan amount check skipped (loan amount or salary not provided)."
        ))
    else:
        max_loan = RULES["loan_to_salary_multiple"] * applicant.monthly_salary
        ok = applicant.loan_amount <= max_loan
        checks.append(RuleResult(
            "Loan Amount", ok,
            f"Requested loan {_fmt(applicant.loan_amount)} "
            f"{'within' if ok else 'exceeds'} the maximum of {_fmt(max_loan)} "
            f"(= {RULES['loan_to_salary_multiple']} x monthly salary)."
        ))

    eligible = all(c.passed for c in checks)
    decision = EligibilityDecision(eligible=eligible, applicant=applicant, checks=checks)
    if not eligible:
        decision.recommendations = build_recommendations(applicant, checks)
    return decision


def build_recommendations(applicant: Applicant, checks: List[RuleResult]) -> List[str]:
    """Feature 3: actionable, personalized recommendations for rejected cases."""
    recs: List[str] = []
    failed = {c.name for c in checks if not c.passed}

    if "Credit Score" in failed:
        recs.append(
            f"Improve your credit score to at least {RULES['min_credit_score']} "
            "by paying EMIs and bills on time and keeping credit utilisation below 30%."
        )
        recs.append("Reduce existing liabilities and close unused loans or cards.")
    if "Salary" in failed:
        recs.append(
            f"Increase documented annual income to at least {_fmt(RULES['min_salary'])}, "
            "or add a co-applicant with qualifying income."
        )
    if "Age" in failed:
        recs.append(
            f"Applicants must be at least {RULES['min_age']} years old. "
            "Consider applying with an eligible co-applicant."
        )
    if "Loan Amount" in failed and applicant.salary is not None:
        max_loan = RULES["loan_to_salary_multiple"] * applicant.monthly_salary
        recs.append(
            f"Lower the requested loan amount to {_fmt(max_loan)} or below, "
            "or increase your income to raise the eligible amount."
        )

    recs.append("Reapply after 3 months once the above points are addressed.")
    return recs
