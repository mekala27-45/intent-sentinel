"""Generate a drift report comparing training traffic to production traffic.

Reference window = training months; current window = production (holiday) months.
Writes a JSON report and prints a one-line verdict. Run: ``make drift``.
"""

from __future__ import annotations

import json
from pathlib import Path

from intent_sentinel.config import PROJECT_ROOT, get_config, get_settings
from intent_sentinel.data.loader import load_raw
from intent_sentinel.data.split import temporal_split
from intent_sentinel.logging_setup import configure_logging, get_logger
from intent_sentinel.monitoring.drift import compute_drift_report

log = get_logger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    config = get_config()

    df = load_raw(config)
    split = temporal_split(df, config)
    report = compute_drift_report(reference=split.train, current=split.production, config=config)

    out_path = Path(config.drift.report_path)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    top = report["features"][0] if report["features"] else {}
    log.info(
        "drift.summary",
        overall=report["overall_status"],
        counts=report["counts_by_status"],
        worst_feature=top.get("feature"),
        worst_psi=round(float(top.get("psi", 0.0)), 4),
        report=str(out_path),
    )


if __name__ == "__main__":
    main()
