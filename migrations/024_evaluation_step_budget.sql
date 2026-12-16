-- step_budget: 'fixed' runs every trial under evaluations.max_steps; 'official' gives each AndroidWorld task
-- upstream's own budget, int(10 * complexity), stored per trial in tasks.max_steps.
ALTER TABLE evaluations ADD COLUMN IF NOT EXISTS step_budget text NOT NULL DEFAULT 'fixed';
ALTER TABLE evaluations DROP CONSTRAINT IF EXISTS evaluations_step_budget_check;
ALTER TABLE evaluations ADD CONSTRAINT evaluations_step_budget_check CHECK (step_budget IN ('fixed', 'official'));
