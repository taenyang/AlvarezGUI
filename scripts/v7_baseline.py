"""Build the two Base vs native V7 Console requests. No submission or model deployment."""
import json

from alvarezgui import native_tools as nt, osworld_rsi as desktop
from alvarezgui.console_store import EvaluationRequest
from alvarezgui.rsi import EVAL_TASKS
from alvarezgui.rsi_policy import POLICY


def evaluation(platform: str) -> dict:
    if platform not in ('android', 'desktop'):
        raise ValueError('unknown V7 platform')
    android = platform == 'android'
    models = ([POLICY['reference_model'], POLICY['initial_champion']] if android else
              [desktop.REFERENCE, desktop.BASE])
    tasks = EVAL_TASKS if android else desktop.task_set()
    if len(set(models)) != 2 or len(tasks) != (116 if android else 347) or len({t['app_image'] for t in tasks}) != len(tasks):
        raise ValueError('unexpected baseline pair or task catalog')
    body = dict(name=f'{"AndroidWorld" if android else "OSWorld V1"} · Base / V7 · decision-v1',
                model_versions=models, home_open_app_versions=models if android else [], tasks=tasks,
                trials_per_task=4 if android else 1, max_steps=5 if android else desktop.BUDGET,
                step_budget='official' if android else 'fixed', temperature=0., seed=0,
                accelerator='h800', runtime_backend='auto' if android else 'osworld',
                output_format=nt.ANDROID if android else nt.DESKTOP)
    EvaluationRequest.model_validate(body)
    return body


if __name__ == '__main__':
    print(json.dumps({name: evaluation(name) for name in ('android', 'desktop')}, ensure_ascii=False, indent=2))
