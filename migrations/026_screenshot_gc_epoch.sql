-- Fence changes that could add a screenshot reference or start work. Writers
-- share the fence through COMMIT; they never serialize on a counter row.
-- CACHE 1 is essential: every nextval must change last_value. Rollbacks may
-- conservatively invalidate a scan. DELETE/TRUNCATE can only remove roots.
CREATE SEQUENCE IF NOT EXISTS screenshot_gc_epoch AS bigint CACHE 1 NO CYCLE;

CREATE OR REPLACE FUNCTION invalidate_screenshot_gc() RETURNS trigger
LANGUAGE plpgsql SET search_path = pg_catalog AS $$
BEGIN
    IF TG_TABLE_NAME = 'nodes' THEN
        -- Heartbeats do not start work. Still protect URIs anywhere in a node,
        -- including JSON keys and embedded strings, not just dedicated fields.
        IF strpos(to_jsonb(NEW)::text, 's3://') = 0 THEN
            RETURN NULL;
        END IF;
    END IF;
    PERFORM pg_advisory_xact_lock_shared(hashtextextended('alvarez-screenshot-gc', 0));
    PERFORM nextval(format('%I.screenshot_gc_epoch', TG_TABLE_SCHEMA)::regclass);
    RETURN NULL;
END;
$$;

DO $$
DECLARE
    root text;
BEGIN
    FOREACH root IN ARRAY ARRAY[
        'artifacts', 'datasets', 'episodes', 'evaluation_model_endpoints', 'evaluations',
        'model_deployments', 'model_versions', 'nodes', 'rsi_rounds', 'sandbox_leases', 'steps',
        'tasks', 'training_metrics', 'training_runs'
    ] LOOP
        EXECUTE format('CREATE OR REPLACE TRIGGER screenshot_gc_write AFTER INSERT OR UPDATE ON %I
                        FOR EACH ROW EXECUTE FUNCTION invalidate_screenshot_gc()', root);
    END LOOP;
END;
$$;
