-- The 4090 host no longer serves or trains models: every evaluation runs on H800.
-- Older rows keep '4090' (the check constraint still allows it) as a read-only record.
ALTER TABLE evaluations ALTER COLUMN accelerator SET DEFAULT 'h800';
