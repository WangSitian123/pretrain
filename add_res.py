'''recover_result_from_terminal_logs'''

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple


TARGET_METRIC_NAMES = (
    "test_mse",
    "test_mae",
    "test_rmse",
    "test_r2",
    "test_avg_r",
    "test_max_r",
    "test_top1",
    "test_top5",
)

RESULT_BEST_EPOCH_COLUMN = 13
RESULT_CONFIG_COLUMN = 16
RESULT_METRIC_COLUMNS: Dict[str, int] = {
    "test_avg_r": 7,
    "test_r2": 8,
    "test_max_r": 9,
    "test_mse": 10,
    "test_rmse": 11,
    "test_mae": 12,
    "test_top1": 14,
    "test_top5": 15,
}

LOG_DIR = os.path.join("vis", "output")
XLSX_PATH = os.path.join(os.path.dirname(__file__), "result.xlsx")
TARGET_RESULT_ROWS = "2,5,8-12"
DRY_RUN = False

FLOAT_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:nan|inf)"
BEST_EPOCH_PATTERN = re.compile(rf"best_epoch=({FLOAT_PATTERN})", re.IGNORECASE)
SUMMARY_PREFIX_PATTERNS: Dict[str, re.Pattern[str]] = {
    "loso": re.compile(r"\[LOSO Average\]\s*(.*)"),
    "within_subject": re.compile(r"\[Summary Metrics\]\s*(.*)"),
}
METRIC_PATTERNS = {
    metric_name: re.compile(rf"{metric_name}=({FLOAT_PATTERN})", re.IGNORECASE)
    for metric_name in TARGET_METRIC_NAMES
}
RunStrategy = Literal["loso", "within_subject"]


@dataclass
class ParsedLog:
    config_name: str
    run_strategy: RunStrategy
    final_metrics: Optional[Dict[str, float]]
    best_epoch: Optional[int]
    errors: List[str]


@dataclass
class RecoveryResult:
    config_name: str
    row_idx: int
    averaged_metrics: Dict[str, float]
    run_strategy: RunStrategy
    best_epoch: Optional[int]


@dataclass
class RowSkip:
    row_idx: int
    reason: str


def resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(os.path.dirname(__file__), path)


def parse_target_result_rows(row_spec: str) -> List[int]:
    row_indices: List[int] = []
    seen_rows = set()
    for raw_part in row_spec.split(","):
        part = raw_part.strip()
        if not part:
            continue

        if "-" in part:
            bounds = [item.strip() for item in part.split("-", 1)]
            if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                raise ValueError(f"Invalid TARGET_RESULT_ROWS range: {part}")
            start_row = int(bounds[0])
            end_row = int(bounds[1])
            if start_row < 1 or end_row < 1 or start_row > end_row:
                raise ValueError(f"Invalid TARGET_RESULT_ROWS range: {part}")
            candidates = range(start_row, end_row + 1)
        else:
            if not part.isdigit():
                raise ValueError(f"Invalid TARGET_RESULT_ROWS row: {part}")
            row_idx = int(part)
            if row_idx < 1:
                raise ValueError(f"Invalid TARGET_RESULT_ROWS row: {part}")
            candidates = range(row_idx, row_idx + 1)

        for row_idx in candidates:
            if row_idx not in seen_rows:
                seen_rows.add(row_idx)
                row_indices.append(row_idx)

    if not row_indices:
        raise ValueError("TARGET_RESULT_ROWS did not contain any row index.")
    return row_indices


def parse_metric_line(line: str) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    for metric_name, pattern in METRIC_PATTERNS.items():
        match = pattern.search(line)
        if match is not None:
            metrics[metric_name] = float(match.group(1))
    return metrics


def infer_run_strategy(config_name: str) -> RunStrategy:
    if "csub" in config_name:
        return "loso"
    return "within_subject"


def parse_log_file(log_path: str, run_strategy: RunStrategy) -> ParsedLog:
    config_name = os.path.splitext(os.path.basename(log_path))[0]
    errors: List[str] = []
    final_metrics: Optional[Dict[str, float]] = None
    best_epoch: Optional[int] = None
    summary_pattern = SUMMARY_PREFIX_PATTERNS[run_strategy]

    with open(log_path, "r", encoding="utf-8") as log_file:
        for line_number, line in enumerate(log_file, start=1):
            summary_match = summary_pattern.search(line)
            if summary_match is None:
                continue

            metrics = parse_metric_line(summary_match.group(1))
            if not metrics:
                errors.append(
                    f"line {line_number}: found {run_strategy} summary marker but no target metrics were parsed"
                )
                continue

            final_metrics = metrics

            if run_strategy == "within_subject":
                best_epoch_match = BEST_EPOCH_PATTERN.search(line)
                if best_epoch_match is None:
                    errors.append(f"line {line_number}: within_subject summary line missing best epoch")
                else:
                    best_epoch = int(float(best_epoch_match.group(1)))

    return ParsedLog(
        config_name=config_name,
        run_strategy=run_strategy,
        final_metrics=final_metrics,
        best_epoch=best_epoch,
        errors=errors,
    )


def validate_final_metrics(
    parsed_log: ParsedLog,
) -> Tuple[Optional[Dict[str, float]], Optional[int], List[str]]:
    errors = list(parsed_log.errors)
    if parsed_log.final_metrics is None:
        errors.append(f"no {parsed_log.run_strategy} terminal summary metrics found")
        return None, None, errors

    missing_metrics = [name for name in TARGET_METRIC_NAMES if name not in parsed_log.final_metrics]
    if missing_metrics:
        errors.append(f"missing metrics: {missing_metrics}")
        return None, None, errors

    if parsed_log.run_strategy == "within_subject":
        if parsed_log.best_epoch is None:
            errors.append("missing best epoch")
        if errors:
            return None, None, errors

    final_metrics = {
        metric_name: float(parsed_log.final_metrics[metric_name])
        for metric_name in TARGET_METRIC_NAMES
    }
    return final_metrics, parsed_log.best_epoch, []


def get_row_config_name(ws: Any, row_idx: int) -> Tuple[Optional[str], Optional[str]]:
    if row_idx > ws.max_row:
        return None, f"row exceeds worksheet max row {ws.max_row}"
    cell_value = ws.cell(row_idx, RESULT_CONFIG_COLUMN).value
    if cell_value is None:
        return None, f"column P is empty"
    config_name = str(cell_value).strip()
    if not config_name:
        return None, f"column P is empty"
    return config_name, None


def get_log_path(log_dir: str, config_name: str) -> Tuple[Optional[str], Optional[str]]:
    log_path = os.path.join(log_dir, f"{config_name}.txt")
    if not os.path.exists(log_path):
        return None, f"log file not found: {log_path}"
    if not os.path.isfile(log_path):
        return None, f"log path is not a file: {log_path}"
    return log_path, None


def build_recovery_results(row_indices: List[int], ws: Any, log_dir: str) -> Tuple[List[RecoveryResult], List[RowSkip]]:
    recovery_results: List[RecoveryResult] = []
    skipped_rows: List[RowSkip] = []

    for row_idx in row_indices:
        config_name, config_error = get_row_config_name(ws, row_idx)
        if config_error is not None or config_name is None:
            skipped_rows.append(RowSkip(row_idx=row_idx, reason=config_error or "missing config name"))
            print(f"[Skip] row {row_idx}: {config_error}")
            continue

        log_path, log_error = get_log_path(log_dir, config_name)
        if log_error is not None or log_path is None:
            skipped_rows.append(RowSkip(row_idx=row_idx, reason=log_error or "missing log file"))
            print(f"[Skip] row {row_idx} {config_name}: {log_error}")
            continue

        run_strategy = infer_run_strategy(config_name)
        parsed_log = parse_log_file(log_path, run_strategy)
        final_metrics, best_epoch, errors = validate_final_metrics(parsed_log)
        if final_metrics is None:
            reason = "; ".join(errors)
            skipped_rows.append(RowSkip(row_idx=row_idx, reason=reason))
            print(f"[Skip] row {row_idx} {config_name}: {reason}")
            continue

        recovery_results.append(
            RecoveryResult(
                config_name=config_name,
                row_idx=row_idx,
                averaged_metrics=final_metrics,
                run_strategy=run_strategy,
                best_epoch=best_epoch,
            )
        )

    return recovery_results, skipped_rows


def format_metrics(result: RecoveryResult) -> str:
    ordered_parts = []
    for name in TARGET_METRIC_NAMES:
        ordered_parts.append(f"{name}={result.averaged_metrics[name]:.6f}")
    if result.run_strategy == "within_subject" and result.best_epoch is not None:
        ordered_parts.append(f"best_epoch={result.best_epoch}")
    return ", ".join(ordered_parts)


def write_recovery_results(xlsx_path: str, recovery_results: List[RecoveryResult], dry_run: bool) -> None:
    from openpyxl import load_workbook

    wb = load_workbook(xlsx_path)
    ws = wb.active
    for result in recovery_results:
        for metric_name in TARGET_METRIC_NAMES:
            column_idx = RESULT_METRIC_COLUMNS[metric_name]
            ws.cell(result.row_idx, column_idx).value = float(result.averaged_metrics[metric_name])
        if result.run_strategy == "within_subject" and result.best_epoch is not None:
            ws.cell(result.row_idx, RESULT_BEST_EPOCH_COLUMN).value = int(result.best_epoch)
    if not dry_run:
        wb.save(xlsx_path)
    wb.close()


def main() -> int:
    log_dir = resolve_path(LOG_DIR)
    xlsx_path = resolve_path(XLSX_PATH)
    row_indices = parse_target_result_rows(TARGET_RESULT_ROWS)

    if not os.path.isdir(log_dir):
        print(f"[Error] log directory not found: {log_dir}")
        return 1
    if not os.path.exists(xlsx_path):
        print(f"[Error] result workbook not found: {xlsx_path}")
        return 1

    from openpyxl import load_workbook

    wb = load_workbook(xlsx_path)
    ws = wb.active
    recovery_results, skipped_rows = build_recovery_results(row_indices, ws, log_dir)
    wb.close()

    for result in recovery_results:
        print(f"[Ready] row {result.row_idx} {result.config_name}: {format_metrics(result)}")

    if recovery_results:
        write_recovery_results(xlsx_path, recovery_results, dry_run=DRY_RUN)

    action = "validated" if DRY_RUN else "updated"
    for skipped_row in skipped_rows:
        print(f"[Skipped] row {skipped_row.row_idx}: {skipped_row.reason}")
    print(
        f"[Done] {action} {len(recovery_results)} rows, skipped {len(skipped_rows)} rows, "
        f"target rows {row_indices}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
