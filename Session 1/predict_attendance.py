
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def load_model(filepath=BASE_DIR / "fest_model.json"):
    
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_student(model, student):
    value = student[model["feature"]]
    if model["direction"] == "le":
        return 1 if value <= model["threshold"] else 0
    return 1 if value >= model["threshold"] else 0


def main():
    model = load_model()
    op = "<=" if model["direction"] == "le" else ">="
    print(f"Loaded model: predict attended = 1 if {model['feature']} {op} {model['threshold']:.2f}\n")

    students = [
        {"hostel_distance_km": 2, "reg_days_before": 3},
        {"hostel_distance_km": 7, "reg_days_before": 10},
        {"hostel_distance_km": 12, "reg_days_before": 25},
    ]

    for i, student in enumerate(students, start=1):
        pred = predict_student(model, student)
        label = "Attended (1)" if pred == 1 else "Did not attend (0)"
        print(
            f"Student {i} ({student['hostel_distance_km']} km, "
            f"{student['reg_days_before']} days): {label}"
        )


if __name__ == "__main__":
    main()
