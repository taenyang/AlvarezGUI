-- NULL is a manually managed resident. The runner holds the session advisory lock
-- for this round while recording. Keep ownership even if the round is canceled/deleted.
ALTER TABLE model_deployments ADD COLUMN IF NOT EXISTS rsi_owner text;
