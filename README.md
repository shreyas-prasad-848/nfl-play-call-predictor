# NFL Play-Call Predictor

A machine learning application that predicts NFL run/pass
plays and ranks offenses by predictability using historical
play-by-play data.

## The Problem

NFL offenses make play-calling decisions based on various
game situations. This project explores whether basic
pre-snap information can be used to predict whether an
offense will run or pass.

It also investigates how predictable individual NFL
offenses are by comparing model predictions against
actual plays in held-out games.




## MVP Scope

The minimum viable product will:

- Load one season of NFL play-by-play data.
- Keep valid run and pass plays.
- Use down, yards to go, and field position as input features.
- Train a logistic regression model.
- Compare the model's accuracy against a simple baseline.
- Produce run and pass probabilities for a game situation.

## Future Plans

Future versions may:

- Add score difference and time remaining.
- Include formation, offensive personnel, shotgun, and no-huddle information.
- Train and tune a gradient boosting model.
- Add charts or an interactive interface.
- Support multiple seasons of data.

## Tech Stack

- **Language:** Python
- **Data source:** NFL play-by-play data loaded with `nflreadpy`
- **Data processing:** pandas
- **Machine learning:** scikit-learn
- **Data storage:** Local Parquet files
- **Parquet library:** PyArrow
- **Initial model:** Logistic regression
- **Development tools:** Git and GitHub

## Project Structure

```text
src/
    data_loader.py      # Download and cache NFL data
    preprocessing.py    # Clean and prepare features
    model.py            # Train models and predict plays
    evaluation.py       # Calculate performance metrics
    main.py             # Run the complete application
    team_analysis.py    # Rank offenses by predictability

tests/
    test_preprocessing.py
    test_model.py
    test_main.py

data/                   # Locally cached NFL dataset
docs/                   # Planning documents and diagrams
README.md
requirements.txt
.gitignore
```


## Setup Instructions

Clone the repository:

```bash
git clone https://github.com/shreyas-prasad-848/nfl-play-call-predictor.git
cd nfl-play-call-predictor
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Download and inspect the NFL play-by-play dataset:

```bash
python src/data_loader.py
```

The project downloads the 2025 NFL season and caches
the dataset locally as a Parquet file. An internet
connection is required for the initial download.


### Run the Application

From the root of the repository, run:

```bash
python src/main.py
```

The application automatically loads the NFL dataset,
trains the models, displays evaluation results, and
prompts the user to enter a game situation.

Enter `q` at any prompt to exit.

An internet connection is required for the initial
dataset download. Subsequent runs use locally cached data.


## Roadmap

### MVP
- [x] Set up project dependencies
- [x] Download and cache NFL play-by-play data
- [x] Clean and filter valid run/pass plays
- [x] Prepare features and target labels
- [x] Split training and testing data
- [x] Train a logistic regression model
- [x] Evaluate accuracy against a baseline
- [x] Implement interactive terminal predictions
- [x] Test edge cases and error handling

### Future Features
- [x] Rank NFL offenses by predictability
- [ ] Add additional pre-snap features
- [ ] Implement gradient boosting
- [ ] Tune model hyperparameters
- [ ] Support multiple seasons




### Data Preprocessing

To clean and inspect the downloaded dataset, run:

```bash
python src/preprocessing.py
```

The preprocessing pipeline:
- Retains only run and pass plays.
- Selects relevant features and identifiers.
- Removes missing values and invalid game situations.
- Encodes runs as 0 and passes as 1.
- Separates input features from target labels.

The three MVP model features are down, yards to go,
and distance from the opponent's end zone.




### Dataset Summary

The project uses 2025 NFL regular-season play-by-play data.

| Metric | Value |
|---|---:|
| Original rows | 48,771 |
| Valid regular-season run/pass plays | 32,813 |
| Removed rows | 15,958 |
| Pass plays | 18,645 (56.82%) |
| Run plays | 14,168 (43.18%) |
| Missing values remaining | 0 |
| Model input features | 3 |



### Model Results

The dataset is split chronologically using regular-season
games to evaluate performance on unseen games.

| Dataset | Weeks | Plays |
|---|---|---:|
| Training | 1–14 | 25,163 |
| Testing | 15–18 | 7,650 |

| Metric | Training | Testing |
|---|---:|---:|
| Baseline accuracy | 57.23% | 55.46% |
| Logistic regression accuracy | 61.48% | 61.44% |
| Improvement (percentage points) | 4.25 | 5.97 |

The logistic regression model outperformed the baseline
by 5.97 percentage points on held-out testing data,
correctly predicting 457 additional plays.

The small difference between training and testing
accuracy suggests that the model generalizes reasonably
well to unseen games within the 2025 regular season.

### Confusion Matrix

| | Predicted Run | Predicted Pass |
|---|---:|---:|
| Actual Run | 2,014 | 1,393 |
| Actual Pass | 1,557 | 2,686 |

### Classification Metrics

| Play Type | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Run | 0.56 | 0.59 | 0.58 |
| Pass | 0.66 | 0.63 | 0.65 |





### Example Prediction

For third-and-ten at the opponent's 45-yard line:

```text
Down (1-4): 3
Yards to go: 10
Yards from opponent's end zone (1-99): 45

--- Prediction Results ---
Down: 3
Yards to go: 10
Field position: 45

Run probability: 18.19%
Pass probability: 81.81%
Predicted play: PASS
```

The probabilities are generated by the trained logistic
regression model using historical NFL play-by-play data,
rather than hardcoded football rules.




## Automated Testing

The project includes automated unit tests for data
preprocessing, model training, prediction probabilities,
input validation, and the interactive terminal interface.

Run all tests from the root of the repository:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The tests use small synthetic datasets instead of
downloading NFL data, allowing them to run without
an internet connection.

Python's built-in unittest framework is used, so
no additional testing dependencies are required.

All 19 automated tests passed successfully, both with
and without the locally cached NFL dataset.


### Manual Testing

The application was manually tested under the
following conditions:

| Test Scenario | Result |
|---|---|
| Normal application execution | Passed |
| Offline execution with cached data | Passed |
| Missing dataset without internet | Passed |
| Multiple consecutive predictions | Passed (automated) |
| Invalid and empty inputs | Passed (automated) |
| Exit using q | Passed |
| Exit using Ctrl+C | Passed |

The application supports offline predictions after
the initial dataset download. If no cached dataset
exists and the network is unavailable, the program
displays an error message and exits gracefully.



## How It Works

The program downloads historical NFL play-by-play data
and filters it to valid regular-season run and pass plays.

The cleaned data is split chronologically into training
and testing sets. A logistic regression model learns
play-calling tendencies using down, yards to go, and
field position.

The model is evaluated against a majority-class baseline
on unseen games. Users can then enter their own game
situations to receive run and pass probabilities.

A separate team analysis script evaluates held-out
predictions for each offensive team and ranks all
32 NFL offenses by predictability.

![System Diagram](docs/system-diagram.png)



## Offensive Predictability Rankings

The project includes a team-level analysis feature that
ranks NFL offenses from most to least predictable using
the trained logistic regression model.

Run the analysis with:

```bash
python src/team_analysis.py
```

Predictability is measured as the percentage of correctly
predicted run/pass plays for each offensive team in the
held-out testing dataset (Weeks 15–18).

The rankings include:

- Total plays evaluated
- Correct predictions
- Model prediction accuracy
- Baseline accuracy
- Improvement over the baseline
- Actual run and pass percentages

These rankings represent predictability according to the
current model and should not be interpreted as rankings
of offensive quality.

The feature was developed on a separate Git branch to
preserve the functionality of the original MVP.




### Team Analysis Results

The model evaluated all 32 NFL offenses using held-out
plays from Weeks 15–18 of the 2025 regular season.

#### Most Predictable Offenses

| Rank | Team | Predictability |
|---|---|---:|
| 1 | Indianapolis Colts | 71.37% |
| 2 | Washington Commanders | 67.96% |
| 3 | San Francisco 49ers | 67.08% |
| 4 | Houston Texans | 66.80% |
| 5 | Los Angeles Chargers | 66.80% |

#### Least Predictable Offenses

| Rank | Team | Predictability |
|---|---|---:|
| 28 | Minnesota Vikings | 57.92% |
| 29 | Detroit Lions | 57.52% |
| 30 | Jacksonville Jaguars | 57.49% |
| 31 | Seattle Seahawks | 56.68% |
| 32 | Chicago Bears | 52.52% |

The model outperformed the league-wide majority-class
baseline for 25 of 32 teams, matched it for 2 teams,
and underperformed it for 5 teams.

The difference between the most and least predictable
offenses was 18.85 percentage points.

### Limitations

- The model uses only three pre-snap features.
- Team rankings are based on four regular-season weeks.
- The baseline uses the league-wide majority class,
  rather than individual team tendencies.
- Recorded play types may differ from intended play calls.
- Predictability does not measure offensive quality.

## Demo

[Watch the project walkthrough](https://youtu.be/pgODXFsZEHg)