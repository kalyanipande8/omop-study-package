"""Pointing this study at a real OMOP instance.

The reason to write a study against the CDM at all is that the same code runs
on somebody else's database. This module is the seam: give it a SQLAlchemy URL
and the schema names, and the cohort instantiation, covariate construction, and
estimation run unchanged.

```python
from omopstudy.loaders import OmopConnection

cdm = OmopConnection(
    url="postgresql+psycopg://user@host:5432/ohdsi",
    cdm_schema="cdm_synpuf_v5",
    results_schema="results_synpuf",
)
conn = cdm.connect()
```

**No fallback to synthetic data.** ``connect()`` raises if the driver is
missing or the schema does not validate. A loader that silently returns
synthetic data when the real connection fails is how a simulated result ends up
in a slide deck labelled as real, so this one refuses instead.

**What will differ on a real instance, and why the numbers here will not
transfer.** Three things, in order of how much they matter:

1. **The vocabulary is real.** ``includeDescendants`` on the SGLT2 ingredient
   will resolve to every branded and combination product, not the single
   concept the stub contains. Cohorts get larger and more heterogeneous.
2. **The SQL dialect differs.** The queries here are plain enough to be
   portable, but ``concept_ancestor`` on a real instance has ~70 million rows,
   so the ``IN (...)`` list this package builds in Python must become a join or
   a temp table. ``materialise_codeset`` does that and is the function to use
   on anything larger than the synthetic database.
3. **Data quality is not guaranteed.** Birth years of 1900, observation periods
   that end before they start, and measurement values in the wrong units are
   all routine. Achilles and the Data Quality Dashboard exist for this and
   should be run before any study; this package does not reimplement them.
"""

from __future__ import annotations

from dataclasses import dataclass

REQUIRED_TABLES = (
    "person",
    "observation_period",
    "condition_occurrence",
    "drug_exposure",
    "visit_occurrence",
    "measurement",
    "concept",
    "concept_ancestor",
)


class OmopConnectionError(RuntimeError):
    """Raised instead of degrading to synthetic data."""


@dataclass
class OmopConnection:
    """Connection settings for a real OMOP CDM instance."""

    url: str
    cdm_schema: str
    results_schema: str | None = None
    cohort_table: str = "cohort"

    def connect(self):
        """Open and validate a connection. Raises rather than falling back."""
        try:
            import sqlalchemy
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise OmopConnectionError(
                "SQLAlchemy is required for real-instance access: pip install "
                "'omop-study-package[database]' plus a driver "
                "(psycopg for Postgres, databricks-sql-connector for Databricks)"
            ) from exc

        try:
            engine = sqlalchemy.create_engine(self.url)
            connection = engine.connect()
        except Exception as exc:  # pragma: no cover - depends on environment
            raise OmopConnectionError(f"could not connect to {self._safe_url()}: {exc}") from exc

        self.validate(connection)
        return connection

    def _safe_url(self) -> str:
        """URL with any password removed, for error messages and logs."""
        if "@" not in self.url:
            return self.url
        scheme, rest = self.url.split("://", 1)
        credentials, host = rest.split("@", 1)
        user = credentials.split(":", 1)[0]
        return f"{scheme}://{user}:***@{host}"

    def validate(self, connection) -> None:
        """Confirm every table this study reads exists and is non-empty."""
        import sqlalchemy

        missing, empty = [], []
        for table in REQUIRED_TABLES:
            qualified = f"{self.cdm_schema}.{table}"
            try:
                count = connection.execute(
                    sqlalchemy.text(f"SELECT COUNT(*) FROM {qualified}")
                ).scalar()
            except Exception:
                missing.append(qualified)
                continue
            if not count:
                empty.append(qualified)

        if missing:
            raise OmopConnectionError(
                f"missing or unreadable CDM tables: {', '.join(missing)}. "
                f"Check cdm_schema={self.cdm_schema!r} and the account's SELECT grants."
            )
        if empty:
            raise OmopConnectionError(
                f"CDM tables present but empty: {', '.join(empty)}. "
                "An empty concept_ancestor in particular makes every "
                "includeDescendants resolve to a single concept, which produces "
                "a small cohort rather than an error."
            )

    def materialise_codeset(self, connection, codeset_id: int, concept_ids: set[int]) -> str:
        """Write a codeset to a temp table and return its name.

        On a real instance the concept lists resolved from ``includeDescendants``
        run to thousands of ids. Inlining those into ``IN (...)`` hits statement
        size limits on several backends and defeats the query planner on all of
        them; a temp table joined against is the standard OHDSI pattern.
        """
        import sqlalchemy

        table = f"#codeset_{codeset_id}" if "mssql" in self.url else f"codeset_{codeset_id}"
        connection.execute(sqlalchemy.text(f"DROP TABLE IF EXISTS {table}"))
        connection.execute(
            sqlalchemy.text(f"CREATE TEMPORARY TABLE {table} (concept_id BIGINT PRIMARY KEY)")
        )
        connection.execute(
            sqlalchemy.text(f"INSERT INTO {table} (concept_id) VALUES (:concept_id)"),
            [{"concept_id": c} for c in sorted(concept_ids)],
        )
        return table


def load_eunomia():
    """Eunomia is an R package; there is no Python equivalent.

    Eunomia ships a small SQLite CDM inside an R package and is the usual way an
    OHDSI study is smoke-tested. It is reachable from Python only by installing
    R, installing the package, and reading the SQLite file it unpacks — at which
    point the dependency is R, not Python.

    ``omopstudy.simulate`` exists for this reason, and it does something Eunomia
    cannot: it knows the true causal effect, so the study can be scored rather
    than merely executed. ``R/RunStudy.R`` shows the Eunomia path for anyone
    running the study from R.
    """
    raise NotImplementedError(
        "Eunomia is an R package and is not importable from Python. Use "
        "omopstudy.simulate.build_database() for a known-truth CDM, or "
        "OmopConnection(...) for a real instance. See R/RunStudy.R for the "
        "Eunomia path."
    )
