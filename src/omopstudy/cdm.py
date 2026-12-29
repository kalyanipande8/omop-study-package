"""OMOP CDM v5.4 subset: DDL, connection handling, and the vocabulary stub.

Only the tables this study touches are created. The column names, types, and
primary keys follow the published v5.4 specification exactly, because the point
of building on the CDM is that analytic code written against it runs unchanged
somewhere else. A near-miss schema with ``person_id`` spelled ``patient_id``
gives up the entire benefit.

Two deviations from the full specification, both deliberate and both flagged
here rather than buried:

**No full vocabulary.** The real OMOP vocabulary is ~100 million CONCEPT rows
distributed by Athena and cannot be committed. ``load_vocabulary_stub`` inserts
only the concepts this study references, with their genuine OMOP ``concept_id``
values where those are stable and well known (e.g. 201826 for type 2 diabetes
mellitus, 8507/8532 for male/female). Descendant resolution therefore comes from
``concept_ancestor`` rows written by the generator rather than from the real
hierarchy, which is the one place a real instance will behave differently and
usually *better*, since it will find descendants this stub does not have.

**Dates are stored as ISO text.** SQLite has no date type. The CDM says DATE,
and every real backend (Postgres, Redshift, BigQuery, Databricks) has one. ISO
text sorts and compares correctly, so the SQL is portable; only the DDL differs.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

# ---------------------------------------------------------------------------
# DDL. Ordered so foreign-key targets exist first.
# ---------------------------------------------------------------------------

CDM_DDL: dict[str, str] = {
    "concept": """
        CREATE TABLE concept (
            concept_id        INTEGER PRIMARY KEY,
            concept_name      TEXT NOT NULL,
            domain_id         TEXT NOT NULL,
            vocabulary_id     TEXT NOT NULL,
            concept_class_id  TEXT NOT NULL,
            standard_concept  TEXT,
            concept_code      TEXT NOT NULL,
            valid_start_date  TEXT NOT NULL,
            valid_end_date    TEXT NOT NULL,
            invalid_reason    TEXT
        )
    """,
    "concept_ancestor": """
        CREATE TABLE concept_ancestor (
            ancestor_concept_id      INTEGER NOT NULL,
            descendant_concept_id    INTEGER NOT NULL,
            min_levels_of_separation INTEGER NOT NULL,
            max_levels_of_separation INTEGER NOT NULL
        )
    """,
    "person": """
        CREATE TABLE person (
            person_id                   INTEGER PRIMARY KEY,
            gender_concept_id           INTEGER NOT NULL,
            year_of_birth               INTEGER NOT NULL,
            month_of_birth              INTEGER,
            day_of_birth                INTEGER,
            birth_datetime              TEXT,
            race_concept_id             INTEGER NOT NULL,
            ethnicity_concept_id        INTEGER NOT NULL,
            location_id                 INTEGER,
            provider_id                 INTEGER,
            care_site_id                INTEGER,
            person_source_value         TEXT,
            gender_source_value         TEXT,
            gender_source_concept_id    INTEGER,
            race_source_value           TEXT,
            race_source_concept_id      INTEGER,
            ethnicity_source_value      TEXT,
            ethnicity_source_concept_id INTEGER
        )
    """,
    "observation_period": """
        CREATE TABLE observation_period (
            observation_period_id         INTEGER PRIMARY KEY,
            person_id                     INTEGER NOT NULL,
            observation_period_start_date TEXT NOT NULL,
            observation_period_end_date   TEXT NOT NULL,
            period_type_concept_id        INTEGER NOT NULL
        )
    """,
    "visit_occurrence": """
        CREATE TABLE visit_occurrence (
            visit_occurrence_id           INTEGER PRIMARY KEY,
            person_id                     INTEGER NOT NULL,
            visit_concept_id              INTEGER NOT NULL,
            visit_start_date              TEXT NOT NULL,
            visit_start_datetime          TEXT,
            visit_end_date                TEXT NOT NULL,
            visit_end_datetime            TEXT,
            visit_type_concept_id         INTEGER NOT NULL,
            provider_id                   INTEGER,
            care_site_id                  INTEGER,
            visit_source_value            TEXT,
            visit_source_concept_id       INTEGER,
            admitted_from_concept_id      INTEGER,
            admitted_from_source_value    TEXT,
            discharged_to_concept_id      INTEGER,
            discharged_to_source_value    TEXT,
            preceding_visit_occurrence_id INTEGER
        )
    """,
    "condition_occurrence": """
        CREATE TABLE condition_occurrence (
            condition_occurrence_id       INTEGER PRIMARY KEY,
            person_id                     INTEGER NOT NULL,
            condition_concept_id          INTEGER NOT NULL,
            condition_start_date          TEXT NOT NULL,
            condition_start_datetime      TEXT,
            condition_end_date            TEXT,
            condition_end_datetime        TEXT,
            condition_type_concept_id     INTEGER NOT NULL,
            condition_status_concept_id   INTEGER,
            stop_reason                   TEXT,
            provider_id                   INTEGER,
            visit_occurrence_id           INTEGER,
            visit_detail_id               INTEGER,
            condition_source_value        TEXT,
            condition_source_concept_id   INTEGER,
            condition_status_source_value TEXT
        )
    """,
    "drug_exposure": """
        CREATE TABLE drug_exposure (
            drug_exposure_id              INTEGER PRIMARY KEY,
            person_id                     INTEGER NOT NULL,
            drug_concept_id               INTEGER NOT NULL,
            drug_exposure_start_date      TEXT NOT NULL,
            drug_exposure_start_datetime  TEXT,
            drug_exposure_end_date        TEXT NOT NULL,
            drug_exposure_end_datetime    TEXT,
            verbatim_end_date             TEXT,
            drug_type_concept_id          INTEGER NOT NULL,
            stop_reason                   TEXT,
            refills                       INTEGER,
            quantity                      REAL,
            days_supply                   INTEGER,
            sig                           TEXT,
            route_concept_id              INTEGER,
            lot_number                    TEXT,
            provider_id                   INTEGER,
            visit_occurrence_id           INTEGER,
            visit_detail_id               INTEGER,
            drug_source_value             TEXT,
            drug_source_concept_id        INTEGER,
            route_source_value            TEXT,
            dose_unit_source_value        TEXT
        )
    """,
    "measurement": """
        CREATE TABLE measurement (
            measurement_id                INTEGER PRIMARY KEY,
            person_id                     INTEGER NOT NULL,
            measurement_concept_id        INTEGER NOT NULL,
            measurement_date              TEXT NOT NULL,
            measurement_datetime          TEXT,
            measurement_time              TEXT,
            measurement_type_concept_id   INTEGER NOT NULL,
            operator_concept_id           INTEGER,
            value_as_number               REAL,
            value_as_concept_id           INTEGER,
            unit_concept_id               INTEGER,
            range_low                     REAL,
            range_high                    REAL,
            provider_id                   INTEGER,
            visit_occurrence_id           INTEGER,
            visit_detail_id               INTEGER,
            measurement_source_value      TEXT,
            measurement_source_concept_id INTEGER,
            unit_source_value             TEXT,
            value_source_value            TEXT
        )
    """,
    "death": """
        CREATE TABLE death (
            person_id               INTEGER PRIMARY KEY,
            death_date              TEXT NOT NULL,
            death_datetime          TEXT,
            death_type_concept_id   INTEGER,
            cause_concept_id        INTEGER,
            cause_source_value      TEXT,
            cause_source_concept_id INTEGER
        )
    """,
    # Not CDM tables. CohortGenerator writes cohorts to a results schema with
    # exactly this shape, so the instantiator writes somewhere a real OHDSI
    # tool would recognise.
    "cohort": """
        CREATE TABLE cohort (
            cohort_definition_id INTEGER NOT NULL,
            subject_id           INTEGER NOT NULL,
            cohort_start_date    TEXT NOT NULL,
            cohort_end_date      TEXT NOT NULL
        )
    """,
    "cohort_definition": """
        CREATE TABLE cohort_definition (
            cohort_definition_id          INTEGER PRIMARY KEY,
            cohort_definition_name        TEXT NOT NULL,
            cohort_definition_description TEXT,
            definition_type_concept_id    INTEGER,
            cohort_definition_syntax      TEXT,
            subject_concept_id            INTEGER,
            cohort_initiation_date        TEXT
        )
    """,
}

INDEXES = [
    "CREATE INDEX idx_co_person ON condition_occurrence (person_id, condition_concept_id)",
    "CREATE INDEX idx_de_person ON drug_exposure (person_id, drug_concept_id)",
    "CREATE INDEX idx_meas_person ON measurement (person_id, measurement_concept_id)",
    "CREATE INDEX idx_vo_person ON visit_occurrence (person_id)",
    "CREATE INDEX idx_op_person ON observation_period (person_id)",
    "CREATE INDEX idx_ca_ancestor ON concept_ancestor (ancestor_concept_id)",
    "CREATE INDEX idx_cohort_def ON cohort (cohort_definition_id, subject_id)",
]


# ---------------------------------------------------------------------------
# Concepts. Real OMOP concept_ids where they are stable and widely cited.
# ---------------------------------------------------------------------------

GENDER_MALE = 8507
GENDER_FEMALE = 8532
RACE_UNKNOWN = 0
ETHNICITY_UNKNOWN = 0

# Conditions
T2DM = 201826  # Type 2 diabetes mellitus
MI = 4329847  # Myocardial infarction
HEART_FAILURE = 316139  # Heart failure
CKD = 46271022  # Chronic kidney disease
HYPERTENSION = 316866  # Hypertensive disorder
OBESITY = 433736  # Obesity

# Drug ingredients (RxNorm)
METFORMIN = 1503297
SULFONYLUREA = 1597756  # glimepiride, standing in for the class
SGLT2 = 1510202  # dapagliflozin
INSULIN = 1596977

# Measurements (LOINC)
HBA1C = 3004410
EGFR = 3029829
LDL = 3028288

# Visit / type concepts
VISIT_OUTPATIENT = 9202
VISIT_INPATIENT = 9201
TYPE_EHR = 32817
TYPE_PERIOD = 44814724

CONCEPTS: list[tuple[int, str, str, str, str, str, str]] = [
    # (concept_id, name, domain, vocabulary, class, standard, code)
    (GENDER_MALE, "MALE", "Gender", "Gender", "Gender", "S", "M"),
    (GENDER_FEMALE, "FEMALE", "Gender", "Gender", "Gender", "S", "F"),
    (T2DM, "Type 2 diabetes mellitus", "Condition", "SNOMED", "Clinical Finding", "S", "44054006"),
    (MI, "Myocardial infarction", "Condition", "SNOMED", "Clinical Finding", "S", "22298006"),
    (HEART_FAILURE, "Heart failure", "Condition", "SNOMED", "Clinical Finding", "S", "84114007"),
    (CKD, "Chronic kidney disease", "Condition", "SNOMED", "Clinical Finding", "S", "709044004"),
    (HYPERTENSION, "Hypertensive disorder", "Condition", "SNOMED", "Clinical Finding", "S", "38341003"),
    (OBESITY, "Obesity", "Condition", "SNOMED", "Clinical Finding", "S", "414916001"),
    (METFORMIN, "metformin", "Drug", "RxNorm", "Ingredient", "S", "6809"),
    (SULFONYLUREA, "glimepiride", "Drug", "RxNorm", "Ingredient", "S", "25789"),
    (SGLT2, "dapagliflozin", "Drug", "RxNorm", "Ingredient", "S", "1488564"),
    (INSULIN, "insulin human", "Drug", "RxNorm", "Ingredient", "S", "51428"),
    (HBA1C, "Hemoglobin A1c/Hemoglobin.total in Blood", "Measurement", "LOINC", "Lab Test", "S", "4548-4"),
    (EGFR, "Glomerular filtration rate", "Measurement", "LOINC", "Lab Test", "S", "33914-3"),
    (LDL, "Cholesterol in LDL [Mass/volume] in Serum", "Measurement", "LOINC", "Lab Test", "S", "13457-7"),
    (VISIT_OUTPATIENT, "Outpatient Visit", "Visit", "Visit", "Visit", "S", "OP"),
    (VISIT_INPATIENT, "Inpatient Visit", "Visit", "Visit", "Visit", "S", "IP"),
    (TYPE_EHR, "EHR", "Type Concept", "Type Concept", "Type Concept", "S", "EHR"),
    (TYPE_PERIOD, "Period covering healthcare", "Type Concept", "Type Concept", "Type Concept", "S", "OMOP4822459"),
]


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Open a CDM database. ``None`` or ``":memory:"`` gives an in-memory one."""
    target = ":memory:" if path is None else str(path)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    """Create every CDM table and index this study uses."""
    for ddl in CDM_DDL.values():
        conn.execute(ddl)
    for index in INDEXES:
        conn.execute(index)
    conn.commit()


def load_vocabulary_stub(conn: sqlite3.Connection) -> None:
    """Insert the concepts this study references, plus a minimal hierarchy.

    Every concept is its own ancestor at level 0, which is how the real
    ``concept_ancestor`` behaves and what makes ``includeDescendants`` on a
    leaf concept a no-op rather than an empty set. That detail matters: a
    cohort definition that works only because descendants resolve to nothing
    will behave differently on a real instance.
    """
    conn.executemany(
        "INSERT INTO concept (concept_id, concept_name, domain_id, vocabulary_id, "
        "concept_class_id, standard_concept, concept_code, valid_start_date, valid_end_date) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, '1970-01-01', '2099-12-31')",
        CONCEPTS,
    )
    conn.executemany(
        "INSERT INTO concept_ancestor VALUES (?, ?, 0, 0)",
        [(c[0], c[0]) for c in CONCEPTS],
    )
    conn.commit()


def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Row count per CDM table, for the diagnostics report."""
    counts = {}
    for name in CDM_DDL:
        counts[name] = conn.execute(f"SELECT COUNT(*) AS n FROM {name}").fetchone()["n"]
    return counts
