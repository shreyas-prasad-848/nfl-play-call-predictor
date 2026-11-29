from data_loader import load_data
from preprocessing import clean_data, prepare_features
from model import split_data, train_baseline, train_model


def calculate_team_rankings(model, baseline, test_data):
    if test_data.empty:
        raise ValueError("No testing plays available.")

    X_test, y_test = prepare_features(test_data)

    results = test_data.copy()

    results["predicted"] = model.predict(X_test)
    results["baseline_predicted"] = baseline.predict(X_test)

    results["correct"] = results["predicted"] == results["target"]
    results["baseline_correct"] = (
        results["baseline_predicted"] == results["target"]
    )

    # Evaluate teams only on held-out plays to avoid
    # measuring predictability on training data.
    rankings = results.groupby("posteam").agg(
        total_plays=("target", "size"),
        correct_predictions=("correct", "sum"),
        predictability=("correct", "mean"),
        baseline_accuracy=("baseline_correct", "mean"),
        pass_percentage=("target", "mean")
    )

    rankings["run_percentage"] = 1 - rankings["pass_percentage"]

    rankings["improvement"] = (
        rankings["predictability"]
        - rankings["baseline_accuracy"]
    )

    rankings = rankings.sort_values(
        "predictability", ascending=False
    ).reset_index()

    rankings.insert(0, "rank", range(1, len(rankings) + 1))

    return rankings


def display_team_rankings(rankings):
    print("\n=== NFL Offensive Predictability Rankings ===")
    print("2025 regular season | Testing weeks: 15-18")
    print("Ranked from most to least predictable\n")

    display = rankings.copy()

    percentage_columns = [
        "predictability",
        "baseline_accuracy",
        "run_percentage",
        "pass_percentage"
    ]

    for column in percentage_columns:
        display[column] = display[column].map(
            lambda value: f"{value:.2%}"
        )

    display["improvement"] = display["improvement"].map(
        lambda value: f"{value * 100:+.2f} pp"
    )

    display = display[[
        "rank",
        "posteam",
        "total_plays",
        "correct_predictions",
        "predictability",
        "baseline_accuracy",
        "improvement",
        "run_percentage",
        "pass_percentage"
    ]]

    display = display.rename(columns={
        "rank": "Rank",
        "posteam": "Team",
        "total_plays": "Plays",
        "correct_predictions": "Correct",
        "predictability": "Predictability",
        "baseline_accuracy": "Baseline",
        "improvement": "Improvement",
        "run_percentage": "Run %",
        "pass_percentage": "Pass %"
    })

    print(display.to_string(index=False))

    most = rankings.iloc[0]
    least = rankings.iloc[-1]

    print(f"\nTeams evaluated: {len(rankings)}")

    total_plays = rankings["total_plays"].sum()
    total_correct = rankings["correct_predictions"].sum()

    print(f"Total plays evaluated: {total_plays:,}")
    print(f"Total correct predictions: {total_correct:,}")
    print(f"Overall prediction accuracy: {total_correct / total_plays:.2%}")

    print(
        f"Most predictable offense: "
        f"{most['posteam']} ({most['predictability']:.2%})"
    )

    print(
        f"Least predictable offense: "
        f"{least['posteam']} ({least['predictability']:.2%})"
    )


if __name__ == "__main__":
    try:
        raw_data = load_data()
        cleaned_data = clean_data(raw_data)

        train_data, test_data = split_data(cleaned_data)

        X_train, y_train = prepare_features(train_data)

        baseline = train_baseline(X_train, y_train)
        model = train_model(X_train, y_train)

        rankings = calculate_team_rankings(
            model, baseline, test_data
        )

        display_team_rankings(rankings)

    except Exception as error:
        print(f"Team analysis failed: {error}")
        raise SystemExit(1)