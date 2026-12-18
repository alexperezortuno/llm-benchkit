"""Versioned SQLite migrations for the results database."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Migration:
    """A single schema migration."""

    version: int
    sql: str


SCHEMA_VERSION = 2


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=1,
        sql="""
        CREATE TABLE schema_migrations (
            version     INTEGER PRIMARY KEY,
            applied_at  TEXT NOT NULL
        );

        CREATE TABLE runtime_runs (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            runtime_run_id          TEXT NOT NULL,
            source_identity         TEXT NOT NULL UNIQUE,
            runtime_status          TEXT,
            model_name              TEXT,
            model_path              TEXT,
            runtime_binary          TEXT,
            runtime_version         TEXT,
            effective_args          TEXT,
            startup_duration        REAL,
            shutdown_duration       REAL,
            cleanup_verification    TEXT,
            environment_reference   TEXT,
            source_timestamps       TEXT,
            normalized_started_at   TEXT,
            normalized_completed_at TEXT,
            timezone_uncertainty    INTEGER NOT NULL DEFAULT 0,
            source_fingerprint      TEXT
        );
        CREATE INDEX idx_runtime_runs_model ON runtime_runs (model_name);
        CREATE INDEX idx_runtime_runs_runtime_version ON runtime_runs (runtime_version);
        CREATE INDEX idx_runtime_runs_status ON runtime_runs (runtime_status);

        CREATE TABLE benchmark_runs (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            benchmark_run_id        TEXT NOT NULL,
            source_identity         TEXT NOT NULL UNIQUE,
            runtime_run_id          TEXT,
            suite                   TEXT,
            mode                    TEXT,
            status                  TEXT,
            model_name              TEXT,
            model_fingerprint       TEXT,
            runtime_fingerprint     TEXT,
            configuration_fingerprint TEXT,
            hardware                TEXT,
            backend                 TEXT,
            effective_config        TEXT,
            benchmark_params        TEXT,
            requested_tokens        INTEGER,
            repetition_count        INTEGER,
            successful_count        INTEGER,
            failed_count            INTEGER,
            generation_throughput   REAL,
            prompt_throughput       REAL,
            effective_decode_tps    REAL,
            ttft_ms                 REAL,
            end_to_end_ms           REAL,
            duration_seconds        REAL,
            mean_generated_tokens   REAL,
            total_generated_tokens  INTEGER,
            cleanup_verification    TEXT,
            native_metrics          TEXT,
            metric_availability     TEXT,
            source_timestamps       TEXT,
            normalized_started_at   TEXT,
            normalized_completed_at TEXT,
            timezone_uncertainty    INTEGER NOT NULL DEFAULT 0,
            source_fingerprint      TEXT
        );
        CREATE INDEX idx_benchmark_runs_model ON benchmark_runs (model_name);
        CREATE INDEX idx_benchmark_runs_suite ON benchmark_runs (suite);
        CREATE INDEX idx_benchmark_runs_mode ON benchmark_runs (mode);
        CREATE INDEX idx_benchmark_runs_status ON benchmark_runs (status);
        CREATE INDEX idx_benchmark_runs_backend ON benchmark_runs (backend);
        CREATE INDEX idx_benchmark_runs_runtime ON benchmark_runs (runtime_run_id);

        CREATE TABLE benchmark_samples (
            id                        INTEGER PRIMARY KEY AUTOINCREMENT,
            benchmark_id              INTEGER NOT NULL REFERENCES benchmark_runs (id),
            sample_id                 TEXT NOT NULL,
            phase                     TEXT NOT NULL,
            sequence                  INTEGER NOT NULL,
            status                    TEXT,
            prompt_tokens             INTEGER,
            generated_tokens          INTEGER,
            requested_generation_tokens INTEGER,
            native_throughput         TEXT,
            calculated_throughput     TEXT,
            ttft_ms                   REAL,
            end_to_end_ms             REAL,
            stop_reason               TEXT,
            cache_information         TEXT,
            error                     TEXT,
            evidence_references       TEXT,
            UNIQUE (benchmark_id, phase, sequence)
        );
        CREATE INDEX idx_benchmark_samples_run ON benchmark_samples (benchmark_id);
        CREATE INDEX idx_benchmark_samples_phase ON benchmark_samples (phase);

        CREATE TABLE matrix_runs (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            matrix_run_id           TEXT NOT NULL,
            matrix_name             TEXT,
            definition_fingerprint  TEXT,
            baseline_fingerprint    TEXT,
            execution_state         TEXT,
            config_counts           TEXT,
            created_at              TEXT,
            updated_at              TEXT,
            completed_at            TEXT,
            normalized_created_at   TEXT,
            normalized_updated_at   TEXT,
            normalized_completed_at TEXT,
            timezone_uncertainty    INTEGER NOT NULL DEFAULT 0,
            source_identity         TEXT NOT NULL UNIQUE,
            source_fingerprint      TEXT
        );
        CREATE INDEX idx_matrix_runs_name ON matrix_runs (matrix_name);
        CREATE INDEX idx_matrix_runs_state ON matrix_runs (execution_state);

        CREATE TABLE matrix_configurations (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            matrix_id               INTEGER NOT NULL REFERENCES matrix_runs (id),
            configuration_id        TEXT NOT NULL,
            execution_index         INTEGER NOT NULL,
            effective_config        TEXT,
            overrides               TEXT,
            state                   TEXT,
            attempt_count           INTEGER NOT NULL DEFAULT 0,
            benchmark_run_id        TEXT,
            runtime_run_id          TEXT,
            cleanup_verified        INTEGER,
            generation_throughput   REAL,
            prompt_throughput       REAL,
            ttft_ms                 REAL,
            end_to_end_ms           REAL,
            duration_seconds        REAL,
            generated_tokens        INTEGER,
            metrics_provenance      TEXT,
            metric_availability     TEXT,
            started_at              TEXT,
            completed_at            TEXT,
            normalized_started_at   TEXT,
            normalized_completed_at TEXT,
            timezone_uncertainty    INTEGER NOT NULL DEFAULT 0,
            UNIQUE (matrix_id, configuration_id)
        );
        CREATE INDEX idx_matrix_configs_run ON matrix_configurations (matrix_id);
        CREATE INDEX idx_matrix_configs_benchmark ON matrix_configurations (benchmark_run_id);

        CREATE TABLE matrix_attempts (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            configuration_id        INTEGER NOT NULL REFERENCES matrix_configurations (id),
            attempt_number          INTEGER NOT NULL,
            state                   TEXT,
            benchmark_run_id        TEXT,
            runtime_run_id          TEXT,
            started_at              TEXT,
            completed_at            TEXT,
            normalized_started_at   TEXT,
            normalized_completed_at TEXT,
            timezone_uncertainty    INTEGER NOT NULL DEFAULT 0,
            error                   TEXT,
            error_classification    TEXT,
            cleanup_verified        INTEGER,
            evidence_references     TEXT,
            UNIQUE (configuration_id, attempt_number)
        );
        CREATE INDEX idx_matrix_attempts_config ON matrix_attempts (configuration_id);

        CREATE TABLE evidence_references (
            id                 INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_type        TEXT NOT NULL,
            entity_identity    TEXT NOT NULL,
            role               TEXT NOT NULL,
            source_root_id     TEXT,
            relative_path      TEXT NOT NULL,
            source_fingerprint TEXT,
            availability       TEXT
        );
        CREATE INDEX idx_evidence_refs_entity ON evidence_references (entity_type, entity_identity);
        CREATE INDEX idx_evidence_refs_role ON evidence_references (role);

        CREATE TABLE import_history (
            id                    INTEGER PRIMARY KEY AUTOINCREMENT,
            import_execution_id   TEXT NOT NULL UNIQUE,
            source_directory      TEXT NOT NULL,
            start_timestamp       TEXT,
            completion_timestamp  TEXT,
            discovered_count      INTEGER NOT NULL DEFAULT 0,
            inserted_count        INTEGER NOT NULL DEFAULT 0,
            updated_count         INTEGER NOT NULL DEFAULT 0,
            unchanged_count       INTEGER NOT NULL DEFAULT 0,
            skipped_count         INTEGER NOT NULL DEFAULT 0,
            conflict_count        INTEGER NOT NULL DEFAULT 0,
            failed_count          INTEGER NOT NULL DEFAULT 0,
            final_status          TEXT
        );
        CREATE INDEX idx_import_history_source ON import_history (source_directory);
        """,
    ),
    Migration(
        version=2,
        sql="""
        CREATE TABLE context_runs (
            id                          INTEGER PRIMARY KEY AUTOINCREMENT,
            context_run_id              TEXT NOT NULL,
            source_identity             TEXT NOT NULL UNIQUE,
            runtime_run_id              TEXT,
            mode                        TEXT,
            status                      TEXT,
            model_name                  TEXT,
            dataset_fingerprint         TEXT,
            generator_version           TEXT,
            dataset_seed                INTEGER,
            planned_cases               INTEGER,
            attempted_cases             INTEGER,
            success_cases               INTEGER,
            skipped_cases               INTEGER,
            failed_cases                INTEGER,
            evaluated_cases             INTEGER,
            context_overflow_count      INTEGER,
            exact_match_accuracy        REAL,
            needle_retrieval_accuracy   REAL,
            complete_retrieval_accuracy REAL,
            execution_success_rate      REAL,
            context_config              TEXT,
            source_timestamps           TEXT,
            normalized_started_at       TEXT,
            normalized_completed_at     TEXT,
            timezone_uncertainty        INTEGER NOT NULL DEFAULT 0,
            source_fingerprint          TEXT
        );
        CREATE INDEX idx_context_runs_model ON context_runs (model_name);
        CREATE INDEX idx_context_runs_mode ON context_runs (mode);
        CREATE INDEX idx_context_runs_status ON context_runs (status);

        CREATE TABLE context_cases (
            id                          INTEGER PRIMARY KEY AUTOINCREMENT,
            context_id                  INTEGER NOT NULL REFERENCES context_runs (id),
            case_id                     TEXT NOT NULL,
            execution_id                TEXT,
            target_prompt_tokens        INTEGER,
            needle_position             REAL,
            retrieval_mode              TEXT,
            repetition                  INTEGER,
            state                       TEXT,
            requested_prompt_tokens     INTEGER,
            actual_prompt_tokens        INTEGER,
            prompt_token_delta          INTEGER,
            tokenizer_available         INTEGER,
            exact_tokenization          INTEGER,
            configured_context          INTEGER,
            effective_context_capacity  INTEGER,
            context_budget_ok           INTEGER,
            skip_reason                 TEXT,
            actual_normalized_position  REAL,
            placement_deviation         REAL,
            position_verification       TEXT,
            needle_correct              INTEGER,
            needle_expected             INTEGER,
            complete                    INTEGER,
            exact_match                 INTEGER,
            truncation_status           TEXT,
            evaluation                  TEXT,
            error                       TEXT,
            error_classification        TEXT,
            evidence_references         TEXT,
            UNIQUE (context_id, execution_id)
        );
        CREATE INDEX idx_context_cases_run ON context_cases (context_id);
        CREATE INDEX idx_context_cases_state ON context_cases (state);
        """,
    ),
)


__all__ = ["MIGRATIONS", "SCHEMA_VERSION", "Migration"]
