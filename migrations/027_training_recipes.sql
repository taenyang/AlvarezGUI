-- A recipe version is append-only; runs keep their own resolved training config.
CREATE TABLE IF NOT EXISTS training_recipes (
    name text NOT NULL,
    version integer NOT NULL CHECK (version > 0),
    config jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (name, version)
);

-- Protect the baseline through asynchronous LoRA merging. A completed evaluation may
-- later be deleted, so its absence alone cannot tell us whether a job is pending.
ALTER TABLE training_runs ADD COLUMN IF NOT EXISTS baseline_pending boolean NOT NULL DEFAULT false;
