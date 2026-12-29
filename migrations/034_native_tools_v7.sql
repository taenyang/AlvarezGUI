-- Native V7 tools for AndroidWorld and OSWorld; previous checkpoints remain valid.
ALTER TABLE datasets DROP CONSTRAINT IF EXISTS datasets_output_format_check;
ALTER TABLE datasets ADD CONSTRAINT datasets_output_format_check
    CHECK (output_format IS NULL OR output_format IN
           ('action-v1', 'thought-action-v1', 'desktop-action-v1', 'desktop-thought-action-v1',
            'thought-memory-action-v2', 'desktop-thought-memory-action-v2',
            'android-transition-v6', 'desktop-transition-v6', 'android-tool-v7', 'desktop-tool-v7'));
ALTER TABLE evaluations DROP CONSTRAINT IF EXISTS evaluations_output_format_check;
ALTER TABLE evaluations ADD CONSTRAINT evaluations_output_format_check
    CHECK (output_format IS NULL OR output_format IN
           ('action-v1', 'thought-action-v1', 'desktop-action-v1', 'desktop-thought-action-v1',
            'thought-memory-action-v2', 'desktop-thought-memory-action-v2',
            'android-transition-v6', 'desktop-transition-v6', 'android-tool-v7', 'desktop-tool-v7'));
