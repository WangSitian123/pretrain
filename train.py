import os
import sys

from src.engine import load_config, run_training_from_config, validate_result_workbook, write_result_workbook


class TeeStream:
    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def build_terminal_log_path(config_path: str) -> str:
    cfg = load_config(config_path)
    ckpt_dir = str(cfg["train"]["ckpt_dir"])
    config_name = os.path.basename(os.path.normpath(ckpt_dir))
    return os.path.join(os.path.dirname(__file__), "vis", "output", f"{config_name}.txt")


def get_ckpt_dir_name(cfg) -> str:
    return os.path.basename(os.path.normpath(str(cfg["train"]["ckpt_dir"])))


def main() -> None:
    config_path = os.path.join(
        os.path.dirname(__file__),
        "configs",
        "subject_day_contrastive.yaml",
    )
    cfg = load_config(config_path)
    log_path = build_terminal_log_path(config_path)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    with open(log_path, "w", encoding="utf-8") as log_file:
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        sys.stdout = TeeStream(original_stdout, log_file)
        sys.stderr = TeeStream(original_stderr, log_file)
        try:
            print(get_ckpt_dir_name(cfg))
            validate_result_workbook(cfg)
            summary = run_training_from_config(cfg)
            write_result_workbook(cfg, summary["summary_metrics"])
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


if __name__ == "__main__":
    main()
