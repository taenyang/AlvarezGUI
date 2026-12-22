-- Named strategies are immutable. A round keeps its resolved settings in diagnosis.
CREATE TABLE IF NOT EXISTS rsi_strategies (
    version integer PRIMARY KEY CHECK (version > 0),
    name text NOT NULL,
    config jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
