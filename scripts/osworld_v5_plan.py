"""Read-only V5 planning: combine paired diagnostics with the verified V4 training mix.

Outputs aggregate evidence and a separate, independently authored skill brief. No
teacher input, benchmark content, enrolment, round transition or GPU submission.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from alvarezgui import osworld_quality as qc, osworld_rsi as desktop
from alvarezgui.config import Settings
from alvarezgui.db import connect
from alvarezgui.h800_launcher import to_cfs
from alvarezgui.rsi_replay import base_training_run

# Skill goals, not official instructions. Two different layouts/paths per skill;
# a third variant only for skills with an additional state transition.
BRIEF = {
    "calc": {
        2: ("分类透视计数", "透视分组汇总", "折线图与轴标签", "分组柱图", "跨表查找", "条件格式", "输入有效性", "日期运算与填充", "分列与清洗"),
    },
    "impress": {
        3: ("多对象字体与字号", "局部文本样式与颜色", "单页和整套背景"),
        2: ("图片尺寸与位置", "文本框对齐", "表格编辑"),
    },
    "multi_apps": {
        2: ("本地网页下载与解压", "邮件附件到表格", "邮件链接到浏览器", "表格生成文档", "图片编辑后插入文档", "PDF 摘录到表格", "编辑器内容合并到文档", "文件管理器批量归档", "网页筛选后导入表格", "演示稿导出后查看"),
    },
    "recovery": {
        3: ("错选范围后重选", "无效菜单后换入口", "失焦后重新定位", "滚动无变化后切换导航", "弹窗遮挡后恢复"),
        2: ("撤销误改样式", "纠正错误工作表", "退出错误编辑模式", "切回正确应用窗口", "纠正另存目录"),
    },
    "file_menu": {2: ("文件菜单打开", "右键另存", "导出格式选择", "保存冲突处理")},
    "feasibility": {2: ("缺失可选组件", "只读与可写目标", "导出格式支持", "必需源文件有无")},
    "verification": {2: ("重开核验落盘", "检查公式范围及结果", "逐页核对格式")},
}


def brief():
    groups = []
    for name, quotas in BRIEF.items():
        skills = [{"skill": skill, "quota": n} for n, names in quotas.items() for skill in names]
        groups.append(dict(group=name, target=sum(s["quota"] for s in skills), skills=skills))
    return dict(
        status="design_only", groups=groups, target=sum(g["target"] for g in groups),
        skills=sum(len(g["skills"]) for g in groups),
        constraints=[
            "独立设计素材和任务，按技能留出额外变体，不使用评测轨迹；同技能至少变更布局和路径。",
            "恢复组需实机可逆错误、可见症状、纠正动作和终态证据；保留前缀上下文但不监督错误动作。",
            "可行性组每项一对正反例，独立判定终态，不能把超时、环境异常当不可行。",
            "先验证新录制器、审核、前缀屏蔽及终态校验，再考虑采集；不得修改 V4 准入或用普通轨迹补缺。",
        ],
    )


def training_mix(root):
    # Read only the metadata needed for planning. This is not a release/admission check.
    manifest = desktop.read(root / "manifest.json")
    qc.require(manifest["dataset_version"] == qc.V4, "not the V4 office release")

    def lines(name):
        raw = (root / name).read_bytes()
        qc.require(qc.sha(raw) == manifest["sha256"][name], f"changed V4 metadata: {name}")
        return map(json.loads, raw.splitlines())

    paths = defaultdict(list)
    actions, labels, domains = Counter(), Counter(), Counter()
    skills = set()
    for step, sample in zip(lines("steps.jsonl"), lines("sampling.jsonl"), strict=True):
        qc.require(step["id"] == sample["step_uid"] and sample["role"] in ("new_demo", "replay"), "unpaired V4 step")
        if sample["role"] == "replay":
            continue
        domain, skill, action = sample["skills"]
        seq = paths[step["episode_id"]]
        qc.require(step["step_id"] == len(seq) and action == step["action"]["type"], "invalid V4 action sequence")
        seq.append(action)
        domains[domain] += 1
        skills.add((domain, skill))
        labels[sample["review"]] += 1
        actions[action] += 1
    return dict(
        dataset=qc.V4, episodes=len(paths), skills=len(skills), rows=sum(actions.values()),
        action_sequences=len({tuple(seq) for seq in paths.values()}), actions=actions,
        absent_actions=[k for k in ("scroll", "right_click", "infeasible", "swipe", "wait") if not actions[k]],
        review_labels=labels, rows_by_domain=domains,
    )


def audit(db, tasks_dir, eval_id, version, root):
    run = base_training_run(db, version)
    qc.require(run and run["status"] == "SUCCEEDED" and run["dataset_version"] == qc.V4, "V4 candidate required")
    rows = desktop.trials(db, eval_id, tasks_dir)
    diagnosis = desktop.diagnose(rows, version)
    comparison = diagnosis["comparison"]
    qc.require(comparison and comparison["complete"], "complete paired evaluation required")
    base = base_training_run(db, comparison["against"])
    qc.require(base and base["status"] == "SUCCEEDED" and base["dataset_version"] == qc.MERGED, "V3 comparison required")
    return dict(eval_id=eval_id, run_id=run["run_id"], diagnosis=diagnosis, new_training=training_mix(root),
                base_diagnosis=desktop.diagnose(rows, comparison["against"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-id", required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    settings = Settings(_env_file=(".env", "var/platform.env"))
    qc.require((settings.postgres_host, settings.postgres_port) == ("10.41.51.215", 15432), "unexpected DB")
    with connect(settings) as db:
        db.read_only = True
        report = audit(db, settings.osworld_tasks_dir, args.eval_id, args.version,
                       to_cfs(str(Path("/home/alvarez-datasets") / qc.V4)))
    print(json.dumps(dict(evidence=report, brief=brief()), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
