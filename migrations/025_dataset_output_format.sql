-- Dataset row structure and policy output protocol are independent. Older external
-- registrations may not declare a protocol; never infer it from the schema name.
ALTER TABLE datasets ADD COLUMN IF NOT EXISTS output_format text
    CHECK (output_format IS NULL OR output_format IN
           ('action-v1', 'thought-action-v1', 'desktop-action-v1', 'desktop-thought-action-v1'));
