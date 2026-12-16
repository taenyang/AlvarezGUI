-- RSI rounds: one row per self-improvement round, driven from the console.
-- status: DIAGNOSED -> RECORDING -> RECORDED -> BUILDING -> BUILT -> SUBMITTED -> EVALUATED
--         -> PROMOTED | ROLLED_BACK | FAILED
CREATE TABLE IF NOT EXISTS rsi_rounds (
    round_id        text PRIMARY KEY,
    base_version    text NOT NULL,
    prev_eval_id    text,
    status          text NOT NULL,
    diagnosis       jsonb NOT NULL DEFAULT '{}'::jsonb,
    targets         jsonb NOT NULL DEFAULT '[]'::jsonb,
    recording       jsonb NOT NULL DEFAULT '{}'::jsonb,
    dataset_version text,
    run_id          text,
    model_version   text,
    eval_id         text,
    decision        jsonb,
    note            text,
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS rsi_rounds_created_at_idx ON rsi_rounds (created_at DESC);
