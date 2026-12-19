import csv
import json
from pathlib import Path

from model import Data, base, load, np, stack, subset
from context import enriched
from cues import adjust, later_offer, repair_spans
from intent import qualify


def predict(train, test, parameters):
    data = Data(train + test, enriched)
    holdout = data.index >= len(train)
    scores = base(data, ~holdout, holdout)
    services = data.vertical[data.index] == "Services"
    special = base(data, ~holdout & services, holdout & services)
    test_data = subset(data, len(train), len(data.rows))
    models = parameters["models"]
    values = stack(test_data, scores, models["general"])
    common = stack(test_data, scores, models["original"])
    active = services[holdout]
    values[active] = (common[active] + special.mean(axis=1)) / 2

    fixed = repair_spans(test_data)
    values = later_offer(fixed, qualify(fixed, adjust(fixed, values)))
    confidence, answers = fixed.best(values)
    thresholds = [parameters["threshold"][row["vertical"]] for row in test]
    answers[confidence < np.asarray(thresholds)] = "NONE"
    return dict(zip((row["chat_id"] for row in test), answers, strict=True))


def main():
    train, val, test = load()
    root = Path(__file__).resolve().parent
    answers = predict(train + val, test, json.loads((root / "parameters.json").read_text()))

    if len(answers) != len(test):
        raise ValueError("Повторяющийся chat_id")
    for row in test:
        price = answers[row["chat_id"]]
        if price != "NONE" and not any(
            not msg["side"] and price in msg["text"] for msg in json.loads(row["payload"])
        ):
            raise ValueError(f"Цена отсутствует в сообщениях покупателя: {row['chat_id']}")

    with open("answer.csv.tmp", "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(answers.items())
    Path("answer.csv.tmp").replace("answer.csv")


if __name__ == "__main__":
    main()
