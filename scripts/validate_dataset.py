
import json
from pathlib import Path


# مسیر اصلی پروژه
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

FILES = {
    "train.jsonl": 30,
    "eval.jsonl": 5,
}

REQUIRED_FIELDS = {"instruction", "input", "output"}


def validate_file(filename, expected_count):
    file_path = DATA_DIR / filename

    if not file_path.exists():
        print(f"[ERROR] File not found: {file_path}")
        return False

    samples = []
    errors = []

    with file_path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                sample = json.loads(line)

                if not isinstance(sample, dict):
                    errors.append(
                        f"Line {line_number}: Each sample must be a JSON object."
                    )
                    continue

                if set(sample.keys()) != REQUIRED_FIELDS:
                    errors.append(
                        f"Line {line_number}: Incorrect fields."
                    )
                    continue

                if not all(
                    isinstance(sample[field], str) and sample[field].strip()
                    for field in REQUIRED_FIELDS
                ):
                    errors.append(
                        f"Line {line_number}: Fields must contain non-empty text."
                    )
                    continue

                samples.append(sample)

            except json.JSONDecodeError as error:
                errors.append(
                    f"Line {line_number}: Invalid JSON - {error}"
                )

    if len(samples) != expected_count:
        errors.append(
            f"Expected {expected_count} samples, found {len(samples)}."
        )

    if errors:
        print(f"\n[FAILED] {filename}")
        for error in errors:
            print(f"  - {error}")
        return False

    print(f"[OK] {filename}: {len(samples)} valid samples")
    return True


def main():
    print("Dataset validation started...\n")

    results = []

    for filename, expected_count in FILES.items():
        results.append(validate_file(filename, expected_count))

    print("\n------------------------------")

    if all(results):
        print("Dataset validation completed successfully.")
    else:
        print("Dataset validation failed. Check the errors above.")


if __name__ == "__main__":
    main()
