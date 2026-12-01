-- A model version can be online on H800 on its own, independent of the 4090 resident model service: the
-- console asks for it, the H800 launcher keeps one pod serving it, and publishes that pod's endpoint here.
-- Evaluations of that version and rollout rounds of it then reuse the pod instead of deploying their own.
-- A row is the request; requested_at changes when the console asks again, which restarts a failed pod.
-- A version may be online here and loaded in the 4090 service at the same time.
CREATE TABLE IF NOT EXISTS model_deployments (
    model_version text PRIMARY KEY REFERENCES model_versions (version) ON DELETE CASCADE,
    requested_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    endpoint text,
    token text,
    error text,
    updated_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
);
