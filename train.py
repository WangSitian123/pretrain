import os

from src.engine import run_training


def main() -> None:
    config_path = os.path.join(
        os.path.dirname(__file__),
        "configs",
        "subject_day_contrastive.yaml",
    )
    run_training(config_path)


if __name__ == "__main__":
    main()
