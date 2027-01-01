"""Per-response V7 evaluation diagnostics; never sent back into the prompt."""
from dataclasses import dataclass, field

REVISION = 'audit-v2'


@dataclass
class DecisionAudit:
    # Unreached checks are unknown, not passes. Only the backend knows why generation stopped.
    truncated: bool | None = None
    checks: dict[str, bool] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    stage: str = 'tool'

    def start(self, stage: str) -> None:
        self.stage = stage

    def passed(self) -> None:
        self.checks[self.stage] = not (self.stage == 'decision' and self.warnings)

    def report(self, *, rejected: bool = False) -> dict:
        checks = self.checks.copy()
        if rejected and self.stage != 'budget':
            checks[self.stage] = False
        return dict(revision=REVISION, checks=checks, warnings=self.warnings.copy(),
                    rejection=self.stage if rejected else None, truncated=self.truncated)
