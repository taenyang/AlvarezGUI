-- Allow the osworld desktop backend (Docker container per episode) for live work.
ALTER TABLE training_runs DROP CONSTRAINT IF EXISTS training_runs_runtime_backend_check;
ALTER TABLE training_runs
    ADD CONSTRAINT training_runs_runtime_backend_check
    CHECK (runtime_backend IN ('firecracker', 'docker', 'docker_emulator', 'osworld')
           OR (runtime_backend = 'fake' AND status IN ('SUCCEEDED', 'FAILED', 'CANCELED')));

ALTER TABLE tasks DROP CONSTRAINT IF EXISTS tasks_runtime_backend_check;
ALTER TABLE tasks
    ADD CONSTRAINT tasks_runtime_backend_check
    CHECK (runtime_backend IN ('firecracker', 'docker', 'docker_emulator', 'osworld')
           OR (runtime_backend = 'fake' AND status IN ('SUCCEEDED', 'FAILED', 'CANCELED')));

ALTER TABLE episodes DROP CONSTRAINT IF EXISTS episodes_actual_runtime_backend_check;
ALTER TABLE episodes
    ADD CONSTRAINT episodes_actual_runtime_backend_check
    CHECK (
        actual_runtime_backend IS NULL
        OR actual_runtime_backend IN ('firecracker', 'docker', 'docker_emulator', 'osworld')
        OR (actual_runtime_backend = 'fake' AND status IN ('SUCCEEDED', 'FAILED', 'CANCELED'))
    );
