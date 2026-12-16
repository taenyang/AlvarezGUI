-- desktop-action-v1 / desktop-thought-action-v1: the osworld (Linux desktop) action space.
-- Same JSON shape as action-v1, different actions, so a desktop checkpoint never serves phone tasks.
ALTER TABLE evaluations DROP CONSTRAINT IF EXISTS evaluations_output_format_check;
ALTER TABLE evaluations
    ADD CONSTRAINT evaluations_output_format_check
    CHECK (output_format IS NULL OR output_format IN
           ('action-v1', 'thought-action-v1', 'desktop-action-v1', 'desktop-thought-action-v1'));
