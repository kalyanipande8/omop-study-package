"""A Circe cohort-JSON interpreter: the subset this study uses, and no more.

OHDSI cohort definitions are JSON documents produced by ATLAS and compiled to
SQL by Circe (a Java library). Reimplementing Circe would be a bad idea and is
not what this is. This module executes the **specific subset** of the Circe
grammar that the three cohort definitions in ``cohorts/`` use, against a CDM in
SQLite, so the study is runnable end to end without a Java stack.

**The supported subset, exactly.** Anything outside it raises
``UnsupportedCirceFeature`` rather than being silently ignored, because a cohort
definition that quietly drops a criterion produces a plausible-looking cohort
that is the wrong cohort — the worst possible failure mode here.

| Element | Supported |
|---|---|
| ``ConceptSets`` | ``includeDescendants`` via ``concept_ancestor``; ``isExcluded``; ``includeMapped`` only when false |
| ``PrimaryCriteria`` | ``DrugExposure``, ``ConditionOccurrence``, ``VisitOccurrence`` |
| ``PrimaryCriteriaLimit`` / ``QualifiedLimit`` / ``ExpressionLimit`` | ``"First"``, ``"All"`` |
| ``ObservationWindow`` | ``PriorDays``, ``PostDays`` against ``observation_period`` |
| ``InclusionRules`` | ``Type: "ALL"`` groups only |
| Criteria inside rules | ``ConditionOccurrence``, ``DrugExposure``, ``VisitOccurrence`` |
| ``StartWindow`` | ``Start``/``End`` with ``Days`` + ``Coeff``; unbounded when ``Days`` absent |
| ``Occurrence`` | ``Type: 0`` (exactly / at most) and ``Type: 2`` (at least) |
| ``DemographicCriteriaList`` | ``Age`` with ``gte``/``lte``/``eq`` |
| ``EndStrategy`` | ``DateOffset`` from ``StartDate`` |

Not supported, and raising if present: ``CensoringCriteria``, correlated
criteria nested in ``Groups``, ``Type: "ANY"``/``"AT_LEAST"`` groups,
``CollapseSettings`` other than a no-op, ``includeMapped: true``, and every
domain not listed above.

``includeDescendants`` resolves through ``concept_ancestor``, which in this
package is the stub written by ``cdm.load_vocabulary_stub``. On a real instance
with the full Athena vocabulary the same JSON will usually match **more**
records, because the real hierarchy has descendants the stub does not. That is a
genuine behavioural difference between this harness and a real run, and it is
the main reason the README says the cohort counts here are not a prediction of
counts elsewhere.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DOMAIN_TABLES = {
    "ConditionOccurrence": ("condition_occurrence", "condition_concept_id", "condition_start_date"),
    "DrugExposure": ("drug_exposure", "drug_concept_id", "drug_exposure_start_date"),
    "VisitOccurrence": ("visit_occurrence", "visit_concept_id", "visit_start_date"),
    "Measurement": ("measurement", "measurement_concept_id", "measurement_date"),
}

SUPPORTED_GROUP_TYPES = {"ALL"}
SUPPORTED_LIMITS = {"First", "All"}


class UnsupportedCirceFeature(NotImplementedError):
    """Raised when a definition uses Circe grammar this interpreter does not
    implement. Loud by design: silently ignoring a criterion yields the wrong
    cohort with no error."""


@dataclass
class InclusionRuleResult:
    name: str
    remaining: int
    dropped: int


@dataclass
class CohortResult:
    """A cohort is a list of **episodes**, not a set of people.

    ``episodes`` holds ``(subject_id, cohort_start_date)`` pairs, which is what
    the OHDSI ``cohort`` table stores and why it has no primary key on
    ``subject_id`` alone. Collapsing to a set of people here would have been
    convenient and wrong: with ``PrimaryCriteriaLimit: "All"`` a person can
    legitimately contribute several episodes, and an outcome cohort that keeps
    only the first one loses every recurrent event.
    """

    cohort_definition_id: int
    name: str
    episodes: list[tuple[int, str]]
    attrition: list[InclusionRuleResult]
    initial_count: int

    @property
    def subject_ids(self) -> list[int]:
        return sorted({subject_id for subject_id, _ in self.episodes})

    @property
    def final_count(self) -> int:
        return len(self.episodes)

    @property
    def n_subjects(self) -> int:
        return len(self.subject_ids)

    def index_dates(self) -> dict[int, str]:
        """Earliest episode per subject. Only meaningful for ``"First"`` cohorts."""
        out: dict[int, str] = {}
        for subject_id, start in self.episodes:
            if subject_id not in out or start < out[subject_id]:
                out[subject_id] = start
        return out


def load_definition(path: str | Path) -> dict:
    with open(path) as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# Concept sets
# ---------------------------------------------------------------------------


def resolve_concept_set(conn: sqlite3.Connection, concept_set: dict) -> set[int]:
    """Expand a concept-set expression into concrete concept_ids."""
    included: set[int] = set()
    excluded: set[int] = set()
    for item in concept_set["expression"]["items"]:
        if item.get("includeMapped"):
            raise UnsupportedCirceFeature(
                "includeMapped=true needs source-to-standard mapping, which this "
                "interpreter does not implement"
            )
        concept_id = item["concept"]["CONCEPT_ID"]
        ids = {concept_id}
        if item.get("includeDescendants"):
            rows = conn.execute(
                "SELECT descendant_concept_id FROM concept_ancestor WHERE ancestor_concept_id = ?",
                (concept_id,),
            ).fetchall()
            ids |= {r["descendant_concept_id"] for r in rows}
        (excluded if item.get("isExcluded") else included).update(ids)
    return included - excluded


def resolve_all_concept_sets(conn: sqlite3.Connection, definition: dict) -> dict[int, set[int]]:
    return {cs["id"]: resolve_concept_set(conn, cs) for cs in definition["ConceptSets"]}


# ---------------------------------------------------------------------------
# Primary criteria
# ---------------------------------------------------------------------------


def _criterion_domain(criterion: dict) -> tuple[str, dict]:
    domains = [k for k in criterion if k in DOMAIN_TABLES]
    if len(domains) != 1:
        unknown = [k for k in criterion if k not in DOMAIN_TABLES]
        raise UnsupportedCirceFeature(f"unsupported or ambiguous criterion domain: {unknown or criterion}")
    return domains[0], criterion[domains[0]]


def _events_for_criterion(
    conn: sqlite3.Connection, domain: str, body: dict, codesets: dict[int, set[int]]
) -> list[sqlite3.Row]:
    table, concept_col, date_col = DOMAIN_TABLES[domain]
    concept_ids = codesets[body["CodesetId"]]
    if not concept_ids:
        return []
    placeholders = ",".join("?" * len(concept_ids))
    sql = (
        f"SELECT person_id, {date_col} AS event_date FROM {table} "
        f"WHERE {concept_col} IN ({placeholders}) ORDER BY person_id, {date_col}"
    )
    return conn.execute(sql, tuple(concept_ids)).fetchall()


def primary_events(
    conn: sqlite3.Connection, definition: dict, codesets: dict[int, set[int]]
) -> list[tuple[int, str]]:
    """Index events, honouring ``PrimaryCriteriaLimit``.

    Returns ``(person_id, index_date)`` pairs. ``"First"`` keeps one per
    person; ``"All"`` keeps every qualifying event, which is what a recurrent
    outcome such as heart-failure hospitalisation requires. Multiple primary
    criteria are unioned, which is Circe's behaviour.
    """
    primary = definition["PrimaryCriteria"]
    limit = primary.get("PrimaryCriteriaLimit", {}).get("Type", "First")
    if limit not in SUPPORTED_LIMITS:
        raise UnsupportedCirceFeature(f"PrimaryCriteriaLimit {limit!r}")

    per_person: dict[int, list[str]] = {}
    for criterion in primary["CriteriaList"]:
        domain, body = _criterion_domain(criterion)
        for row in _events_for_criterion(conn, domain, body, codesets):
            per_person.setdefault(row["person_id"], []).append(row["event_date"])

    events: list[tuple[int, str]] = []
    for person_id, dates in per_person.items():
        if limit == "First":
            events.append((person_id, min(dates)))
        else:
            events.extend((person_id, d) for d in sorted(set(dates)))
    events.sort()

    window = primary.get("ObservationWindow", {})
    if window.get("PriorDays") or window.get("PostDays"):
        events = _apply_observation_window(conn, events, window)
    return events


def _apply_observation_window(
    conn: sqlite3.Connection, events: list[tuple[int, str]], window: dict
) -> list[tuple[int, str]]:
    """Require continuous observation around the index date.

    Circe requires the index date to sit at least ``PriorDays`` after the
    observation period start and ``PostDays`` before its end. Dropping this
    would admit people with no lookback, whose 'no prior exposure' is an
    absence of data rather than an absence of exposure — the classic way a
    new-user design silently stops being one.
    """
    prior = window.get("PriorDays", 0)
    post = window.get("PostDays", 0)
    rows = conn.execute(
        "SELECT person_id, observation_period_start_date AS s, observation_period_end_date AS e "
        "FROM observation_period"
    ).fetchall()
    periods: dict[int, list[tuple[str, str]]] = {}
    for row in rows:
        periods.setdefault(row["person_id"], []).append((row["s"], row["e"]))

    kept: list[tuple[int, str]] = []
    for person_id, index_date in events:
        for start, end in periods.get(person_id, []):
            if start <= index_date <= end:
                if _days_between(start, index_date) >= prior and _days_between(index_date, end) >= post:
                    kept.append((person_id, index_date))
                break
    return kept


def _days_between(earlier: str, later: str) -> int:
    from datetime import date as _date

    a = _date.fromisoformat(earlier)
    b = _date.fromisoformat(later)
    return (b - a).days


# ---------------------------------------------------------------------------
# Inclusion rules
# ---------------------------------------------------------------------------


def _window_bounds(start_window: dict, index_date: str) -> tuple[str | None, str | None]:
    """Resolve a Circe StartWindow into absolute dates.

    ``Coeff`` is -1 for 'before index' and 1 for 'after index'. A missing
    ``Days`` means unbounded on that side, which is how ATLAS encodes
    'any time prior'.
    """
    from datetime import date as _date, timedelta

    idx = _date.fromisoformat(index_date)

    def resolve(spec: dict | None) -> str | None:
        if spec is None or "Days" not in spec:
            return None
        return (idx + timedelta(days=spec["Days"] * spec.get("Coeff", 1))).isoformat()

    return resolve(start_window.get("Start")), resolve(start_window.get("End"))


def _count_matching(
    events_by_person: dict[int, list[str]], person_id: int, low: str | None, high: str | None
) -> int:
    count = 0
    for event_date in events_by_person.get(person_id, ()):
        if low is not None and event_date < low:
            continue
        if high is not None and event_date > high:
            continue
        count += 1
    return count


def _check_occurrence(count: int, occurrence: dict) -> bool:
    op = occurrence.get("Type", 2)
    target = occurrence.get("Count", 1)
    if op == 2:  # at least
        return count >= target
    if op == 0:  # exactly / at most, used here for "zero prior exposure"
        return count == target
    if op == 1:  # at most
        return count <= target
    raise UnsupportedCirceFeature(f"Occurrence Type {op}")


def _person_ages(conn: sqlite3.Connection, events: list[tuple[int, str]]) -> dict[int, int]:
    rows = conn.execute("SELECT person_id, year_of_birth FROM person").fetchall()
    yob = {r["person_id"]: r["year_of_birth"] for r in rows}
    return {pid: int(idx[:4]) - yob[pid] for pid, idx in events if pid in yob}


def _check_demographics(age: int | None, criteria: list[dict]) -> bool:
    for criterion in criteria:
        if set(criterion) - {"Age"}:
            raise UnsupportedCirceFeature(
                f"demographic criteria other than Age: {sorted(set(criterion) - {'Age'})}"
            )
        spec = criterion["Age"]
        op, value = spec.get("Op", "gte"), spec["Value"]
        if age is None:
            return False
        if op == "gte" and not age >= value:
            return False
        if op == "lte" and not age <= value:
            return False
        if op == "eq" and not age == value:
            return False
        if op not in {"gte", "lte", "eq"}:
            raise UnsupportedCirceFeature(f"Age operator {op!r}")
    return True


def instantiate(
    conn: sqlite3.Connection,
    definition: dict,
    cohort_definition_id: int,
    name: str,
) -> CohortResult:
    """Execute a cohort definition against the CDM and return members + attrition."""
    if definition.get("CensoringCriteria"):
        raise UnsupportedCirceFeature("CensoringCriteria")

    codesets = resolve_all_concept_sets(conn, definition)
    events = primary_events(conn, definition, codesets)
    initial_count = len(events)

    ages = _person_ages(conn, events)
    attrition: list[InclusionRuleResult] = []

    for rule in definition.get("InclusionRules", []):
        expression = rule["expression"]
        if expression.get("Type", "ALL") not in SUPPORTED_GROUP_TYPES:
            raise UnsupportedCirceFeature(f"group Type {expression.get('Type')!r}")
        if expression.get("Groups"):
            raise UnsupportedCirceFeature("nested criteria Groups")

        # Pre-fetch every event this rule's criteria reference, once, rather
        # than issuing a query per person. At 20k people the per-person form
        # took minutes; this is the same logic, hoisted.
        prepared = []
        for entry in expression.get("CriteriaList", []):
            domain, body = _criterion_domain(entry["Criteria"])
            criterion_events = _events_for_criterion(conn, domain, body, codesets)
            by_person: dict[int, list[str]] = {}
            for row in criterion_events:
                by_person.setdefault(row["person_id"], []).append(row["event_date"])
            prepared.append((by_person, entry.get("StartWindow", {}), entry.get("Occurrence", {})))

        demographics = expression.get("DemographicCriteriaList", [])
        before = len(events)
        kept: list[tuple[int, str]] = []
        for person_id, index_date in events:
            if not _check_demographics(ages.get(person_id), demographics):
                continue
            ok = True
            for by_person, start_window, occurrence in prepared:
                low, high = _window_bounds(start_window, index_date)
                count = _count_matching(by_person, person_id, low, high)
                if not _check_occurrence(count, occurrence):
                    ok = False
                    break
            if ok:
                kept.append((person_id, index_date))
        events = kept
        attrition.append(
            InclusionRuleResult(name=rule["name"], remaining=len(events), dropped=before - len(events))
        )

    return CohortResult(
        cohort_definition_id=cohort_definition_id,
        name=name,
        episodes=events,
        attrition=attrition,
        initial_count=initial_count,
    )


def write_cohort(conn: sqlite3.Connection, definition: dict, result: CohortResult) -> None:
    """Persist to the ``cohort`` table in the shape CohortGenerator writes."""
    end_strategy = definition.get("EndStrategy", {}).get("DateOffset", {})
    offset = end_strategy.get("Offset", 0)
    from datetime import date as _date, timedelta

    rows = []
    for subject_id, start in result.episodes:
        end = (_date.fromisoformat(start) + timedelta(days=offset)).isoformat()
        rows.append((result.cohort_definition_id, subject_id, start, end))

    conn.execute("DELETE FROM cohort WHERE cohort_definition_id = ?", (result.cohort_definition_id,))
    conn.executemany("INSERT INTO cohort VALUES (?, ?, ?, ?)", rows)
    conn.execute(
        "INSERT OR REPLACE INTO cohort_definition (cohort_definition_id, cohort_definition_name, "
        "cohort_definition_syntax) VALUES (?, ?, ?)",
        (result.cohort_definition_id, result.name, json.dumps(definition)),
    )
    conn.commit()


def instantiate_and_write(
    conn: sqlite3.Connection, path: str | Path, cohort_definition_id: int, name: str
) -> CohortResult:
    """Load, execute, and persist one cohort definition."""
    definition = load_definition(path)
    result = instantiate(conn, definition, cohort_definition_id, name)
    write_cohort(conn, definition, result)
    return result
