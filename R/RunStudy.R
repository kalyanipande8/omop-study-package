# Reference only — authored, NOT executed.
#
# This file is the genuine OHDSI R implementation of the study that
# src/omopstudy/ executes in Python. It is committed so the mapping between the
# two is inspectable: every Python module names the R function it mirrors.
#
# It has NOT been run. R and the OHDSI stack (CohortGenerator,
# CohortDiagnostics, CohortMethod, FeatureExtraction, Cyclops) are not
# available in the environment this repository was built in, and no result in
# the README comes from this file. Nothing here is a claimed output; it is a
# claimed *equivalence*, and the reader should check it as such.
#
# Where the Python mirror deliberately diverges, the Python docstring says so.
# The three that matter:
#   1. Circe is reimplemented for a declared subset only (see circe.py).
#   2. CohortMethod fits a large-scale regularised PS with Cyclops; the Python
#      version fits a plain logistic regression over ~9 declared covariates.
#   3. FeatureExtraction builds thousands of covariates by enumeration; the
#      Python version uses a declared list.
# Each of those makes the R version strictly more capable, not less.

library(DatabaseConnector)
library(CohortGenerator)
library(CohortDiagnostics)
library(CohortMethod)
library(FeatureExtraction)

# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

connectionDetails <- createConnectionDetails(
  dbms     = "postgresql",
  server   = Sys.getenv("OMOP_SERVER"),
  user     = Sys.getenv("OMOP_USER"),
  password = Sys.getenv("OMOP_PASSWORD"),
  port     = 5432
)

cdmDatabaseSchema     <- Sys.getenv("OMOP_CDM_SCHEMA")
cohortDatabaseSchema  <- Sys.getenv("OMOP_RESULTS_SCHEMA")
cohortTable           <- "sglt2_su_study"
outputFolder          <- "results"

# ---------------------------------------------------------------------------
# 1. Cohorts  (Python mirror: omopstudy/circe.py)
# ---------------------------------------------------------------------------
# The JSON in cohorts/ is ATLAS-exported and consumed unchanged here. Circe
# compiles it to SQL; the Python interpreter executes a declared subset of the
# same grammar directly.

cohortJsonFiles <- list.files("cohorts", pattern = "\\.json$", full.names = TRUE)

cohortDefinitionSet <- data.frame()
for (i in seq_along(cohortJsonFiles)) {
  cohortJson <- readChar(cohortJsonFiles[i], file.info(cohortJsonFiles[i])$size)
  cohortExpression <- CirceR::cohortExpressionFromJson(cohortJson)
  cohortSql <- CirceR::buildCohortQuery(
    cohortExpression,
    options = CirceR::createGenerateOptions(generateStats = TRUE)
  )
  cohortDefinitionSet <- rbind(cohortDefinitionSet, data.frame(
    cohortId   = i,
    cohortName = tools::file_path_sans_ext(basename(cohortJsonFiles[i])),
    sql        = cohortSql,
    json       = cohortJson,
    stringsAsFactors = FALSE
  ))
}

cohortTableNames <- getCohortTableNames(cohortTable = cohortTable)
createCohortTables(
  connectionDetails = connectionDetails,
  cohortDatabaseSchema = cohortDatabaseSchema,
  cohortTableNames = cohortTableNames
)

generateCohortSet(
  connectionDetails    = connectionDetails,
  cdmDatabaseSchema    = cdmDatabaseSchema,
  cohortDatabaseSchema = cohortDatabaseSchema,
  cohortTableNames     = cohortTableNames,
  cohortDefinitionSet  = cohortDefinitionSet,
  incremental          = TRUE
)

# ---------------------------------------------------------------------------
# 2. Diagnostics  (Python mirror: omopstudy/diagnostics.py)
# ---------------------------------------------------------------------------
# CohortDiagnostics produces far more than the Python mirror: index-event
# breakdown by concept, orphan concepts, incidence rates by age/sex/year, and
# time distributions. The Python version implements cohort counts, inclusion
# attrition, index-date distribution, covariate prevalence, and time at risk.

executeDiagnostics(
  cohortDefinitionSet  = cohortDefinitionSet,
  connectionDetails    = connectionDetails,
  cdmDatabaseSchema    = cdmDatabaseSchema,
  cohortDatabaseSchema = cohortDatabaseSchema,
  cohortTable          = cohortTable,
  cohortTableNames     = cohortTableNames,
  exportFolder         = file.path(outputFolder, "diagnostics"),
  databaseId           = "SYNTHETIC",
  minCellCount         = 5
)

# ---------------------------------------------------------------------------
# 3. Comparative cohort estimation  (Python mirror: omopstudy/estimation.py)
# ---------------------------------------------------------------------------

covariateSettings <- createDefaultCovariateSettings(
  excludedCovariateConceptIds = c(1510202, 1597756),  # the two study drugs
  addDescendantsToExclude = TRUE
)

cohortMethodData <- getDbCohortMethodData(
  connectionDetails     = connectionDetails,
  cdmDatabaseSchema     = cdmDatabaseSchema,
  exposureDatabaseSchema = cohortDatabaseSchema,
  exposureTable         = cohortTable,
  outcomeDatabaseSchema = cohortDatabaseSchema,
  outcomeTable          = cohortTable,
  targetId              = 1,   # SGLT2 new users
  comparatorId          = 2,   # sulfonylurea new users
  outcomeIds            = 3,   # heart failure hospitalisation
  covariateSettings     = covariateSettings
)

studyPop <- createStudyPopulation(
  cohortMethodData      = cohortMethodData,
  outcomeId             = 3,
  firstExposureOnly     = TRUE,
  washoutPeriod         = 365,
  removeDuplicateSubjects = "remove all",
  removeSubjectsWithPriorOutcome = TRUE,
  riskWindowStart       = 1,
  riskWindowEnd         = 365,
  startAnchor           = "cohort start",
  endAnchor             = "cohort start",
  minDaysAtRisk         = 1
)

# Large-scale regularised propensity model. This is the step the Python mirror
# simplifies most: Cyclops fits an L1-regularised model over every covariate
# FeatureExtraction built, with the hyperparameter chosen by cross-validation.
ps <- createPs(
  cohortMethodData = cohortMethodData,
  population       = studyPop,
  prior            = createPrior("laplace", exclude = c(0), useCrossValidation = TRUE)
)

computePsAuc(ps)
getPsModel(ps, cohortMethodData)
plotPs(ps, scale = "preference")

matchedPop     <- matchOnPs(ps, caliper = 0.2, caliperScale = "standardized logit", maxRatio = 1)
stratifiedPop  <- stratifyByPs(ps, numberOfStrata = 5)

balance <- computeCovariateBalance(population = matchedPop, cohortMethodData = cohortMethodData)
plotCovariateBalanceScatterPlot(balance)
max(abs(balance$afterMatchingStdDiff), na.rm = TRUE)

outcomeModel <- fitOutcomeModel(
  population   = matchedPop,
  modelType    = "cox",
  stratified   = TRUE
)
summary(outcomeModel)

# ---------------------------------------------------------------------------
# 4. Empirical calibration using negative controls
# ---------------------------------------------------------------------------
# Not implemented in the Python mirror, and the most important omission.
# A real LEGEND-style study runs ~50-100 negative control outcomes, fits the
# empirical null distribution of their effect estimates, and calibrates the
# p-value and confidence interval of the primary estimate against it. The
# synthetic CDM has no negative control outcomes to run this on, which is a
# limitation of the generator, not a judgement about the method.

# negativeControlOutcomes <- readRDS("negative_controls.rds")
# null <- EmpiricalCalibration::fitNull(ncEstimates$logRr, ncEstimates$seLogRr)
# EmpiricalCalibration::calibrateP(null, primary$logRr, primary$seLogRr)
# EmpiricalCalibration::plotCalibrationEffect(ncEstimates$logRr, ncEstimates$seLogRr)
