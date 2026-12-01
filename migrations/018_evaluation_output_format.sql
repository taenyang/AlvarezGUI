-- Collection runs ask a base model for thought-action-v1 so each step records its reasoning.
-- NULL keeps the previous behaviour: the format comes from the checkpoint's policy_config.
ALTER TABLE evaluations ADD COLUMN IF NOT EXISTS output_format text;
ALTER TABLE evaluations DROP CONSTRAINT IF EXISTS evaluations_output_format_check;
ALTER TABLE evaluations
    ADD CONSTRAINT evaluations_output_format_check
    CHECK (output_format IS NULL OR output_format IN ('action-v1', 'thought-action-v1'));
