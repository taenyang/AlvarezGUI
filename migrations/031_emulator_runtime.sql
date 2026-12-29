-- Drain Emulator queues and stop old writers before this cutover. Keep legacy request fingerprints.
ALTER TABLE training_runs DROP CONSTRAINT IF EXISTS training_runs_runtime_backend_check;
UPDATE training_runs SET runtime_backend = 'emulator' WHERE runtime_backend = 'docker_emulator';
ALTER TABLE training_runs
    ADD CONSTRAINT training_runs_runtime_backend_check
    CHECK (runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld')
           OR (runtime_backend = 'fake' AND status IN ('SUCCEEDED', 'FAILED', 'CANCELED')));

ALTER TABLE tasks DROP CONSTRAINT IF EXISTS tasks_runtime_backend_check;
UPDATE tasks SET runtime_backend = 'emulator' WHERE runtime_backend = 'docker_emulator';
ALTER TABLE tasks
    ADD CONSTRAINT tasks_runtime_backend_check
    CHECK (runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld')
           OR (runtime_backend = 'fake' AND status IN ('SUCCEEDED', 'FAILED', 'CANCELED')));

ALTER TABLE episodes DROP CONSTRAINT IF EXISTS episodes_actual_runtime_backend_check;
UPDATE episodes SET actual_runtime_backend = 'emulator' WHERE actual_runtime_backend = 'docker_emulator';
ALTER TABLE episodes
    ADD CONSTRAINT episodes_actual_runtime_backend_check
    CHECK (
        actual_runtime_backend IS NULL
        OR actual_runtime_backend IN ('firecracker', 'docker', 'emulator', 'osworld')
        OR (actual_runtime_backend = 'fake' AND status IN ('SUCCEEDED', 'FAILED', 'CANCELED'))
    );

UPDATE nodes SET resources = jsonb_set(resources, '{runtime_backend}', '"emulator"')
WHERE resources->>'runtime_backend' = 'docker_emulator';
