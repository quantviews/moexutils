-- Design only. Attach an empty disposable DuckLake as spfi_lab before running.
-- All keys are logical. Validate keys and references before committing a batch.
CREATE TABLE spfi_lab.spfi_releases (
    release_id VARCHAR NOT NULL,        -- one immutable revision of a whole curve
    family VARCHAR NOT NULL,
    curveid VARCHAR NOT NULL,
    session_date DATE NOT NULL,
    edition VARCHAR NOT NULL,           -- preliminary / final / intraday / external
    observed_at TIMESTAMPTZ,
    source_timezone VARCHAR,
    scheduled_at TIMESTAMPTZ,
    published_at TIMESTAMPTZ,           -- actual release of this revision
    first_received_at TIMESTAMPTZ NOT NULL,
    source_url VARCHAR NOT NULL,
    payload_sha256 VARCHAR NOT NULL,
    methodology_version VARCHAR,
    source_revision VARCHAR,
    supersedes VARCHAR,
    unit VARCHAR NOT NULL,
    expected_nodes INTEGER,
    qc_status VARCHAR NOT NULL
);

CREATE TABLE spfi_lab.spfi_nodes (
    release_id VARCHAR NOT NULL,
    tenor VARCHAR NOT NULL,
    start_date DATE,
    end_date DATE,
    date_rule VARCHAR,
    rate_raw DECIMAL(28,16),
    bid_raw DECIMAL(28,16),
    ask_raw DECIMAL(28,16),
    volume DECIMAL(32,8),
    volume_unit VARCHAR,
    trade_count BIGINT,
    formation VARCHAR
);

CREATE TABLE spfi_lab.spfi_sessions (
    calendar_version VARCHAR NOT NULL,
    calendar_day DATE NOT NULL,
    is_trading_day BOOLEAN NOT NULL,
    closes_at TIMESTAMPTZ,
    known_at TIMESTAMPTZ NOT NULL,
    source_url VARCHAR NOT NULL
);
