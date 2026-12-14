# CLAUDE.md

## 1. Project overview

This project makes a machine learning (ML) surrogate model for a CFD solver.
The surrogate model predicts the flow field (or derived quantities) from the input parameters.
It replaces expensive CFD runs during design studies and optimization.

- Status: first surrogate model (pointwise MLP) in test. Read `PLAN.md` for the decisions, the results and the next step.
- Data set: AirfRANS, task `scarce` (200 cases in the training set, 200 cases in the test set).
- Hardware: CPU only (Intel i5-7300U, 16 GB RAM). There is no CUDA GPU.
- Papers: read `References/NOTES.md` and `References/notes/*.md`. Do not read the PDFs again.
  Use the `/read-papers` skill for new PDFs.

## 2. Language rules (ASD-STE100)

Write all text in English, in ASD-STE100 Simplified Technical English (STE).
If the user asks for German, use German for that answer only.
These rules apply to:

- Answers in the chat
- Code comments and docstrings
- README files and other documentation
- Commit messages and pull request text
- Log messages and error messages

### 2.1 Words

- Use one word for one meaning. Do not use synonyms for the same thing.
- Use the approved technical names in the glossary (section 3). Do not change them.
- Use simple, common verbs: "make", "start", "stop", "find", "do", "use", "show", "keep".
- Do not use phrasal verbs (for example, "set up", "carry out", "look into"). Use one verb ("prepare", "do", "examine").
- Do not use "-ing" forms as verbs or nouns. Write "to train the model", not "training of the model is ...".
  Exception: approved technical names, for example "training data" or "learning rate".
- Do not use contractions ("don't", "it's"). Write "do not", "it is".
- Use articles ("the", "a", "an") and demonstrative words ("this", "these") where possible.
- Do not use slang, idioms, or marketing words ("powerful", "seamless", "robust", "simply").

### 2.2 Sentences

- Procedural sentences (instructions): 20 words or fewer.
- Descriptive sentences (explanations): 25 words or fewer.
- Write one instruction in one sentence.
- Use the active voice. Say who or what does the action.
- Use the imperative for instructions: "Run the script.", "Do a check of the mesh."
- Use only the simple present, the simple past, and the simple future tense.
- Use a vertical list when a sentence has more than two items.

### 2.3 Paragraphs and structure

- Write one topic in one paragraph.
- A paragraph has 6 sentences or fewer.
- Put the most important information first.
- Write procedures as numbered steps. Write one action in one step.
- If a step has a condition, put the condition first: "If the loss increases, stop the training."

### 2.4 Warnings and cautions

- Put a warning or caution before the step that it applies to.
- Start with the risk. Then give the reason.
- Use this format:

  `WARNING: DO NOT DELETE THE RAW CFD DATA. YOU CANNOT MAKE IT AGAIN WITHOUT NEW SOLVER RUNS.`

  `CAUTION: Normalize the test data with the statistics of the training data only. If you do not, data leakage occurs.`

### 2.5 Numbers and units

- Use SI units. Always give the unit.
- Use a space between the number and the unit: `101325 Pa`, `0.5 m`.
- Give the error metric and the data set: "The relative L2 error on the test set is 2.1 %."

## 3. Glossary (approved technical names)

Use only these names. Do not use the alternatives in parentheses.

| Approved name | Do not use | Meaning |
|---|---|---|
| CFD solver | simulator, code, CFD tool | The numerical program that solves the flow equations |
| surrogate model | proxy, emulator, ML model, network (as a general name) | The ML model that approximates the CFD solver |
| reference solution | ground truth, label, true value | The result from the CFD solver |
| prediction | output, estimate, guess | The result from the surrogate model |
| case | sample, run, simulation | One CFD calculation with one set of input parameters |
| input parameter | feature, design variable | A value that defines a case |
| data set | dataset, database | A group of cases |
| training set / validation set / test set | train/val/test split (in text) | The three data sets for the surrogate model |
| task | split, benchmark setup | One AirfRANS setup of training set and test set: `full`, `scarce`, `reynolds`, `aoa` |
| mesh | grid | The spatial discretization of the domain. Exception: the fixed name "C-grid" (mesh type) |
| cell | element, volume | One part of the mesh |
| node | point, vertex | One point of the mesh. AirfRANS gives the fields at the nodes |
| surface | wall, airfoil boundary (as a general name) | The nodes on the airfoil |
| boundary condition | BC (in text) | The values or rules at the domain boundary |
| field | solution field, map | A physical quantity at all nodes or cells (for example, pressure) |
| residual | convergence error | The remaining error of the CFD solver iterations |
| error | loss (in results) | The difference between the prediction and the reference solution |
| loss | cost, objective | The value that the training minimizes |

If a new technical name is necessary, add it to this table first. Then use it.

## 4. Rules for the work in this project

1. Do not change the raw CFD data in `data/raw/AirfRANS/`. Write processed data to `data/processed/`.
2. Do not use the test set for model selection or hyperparameter tuning.
3. Give a fixed random seed for each training run.
4. Compare each prediction with the reference solution. Give the error metric, the data set, and the number of cases.
5. Do a check of the physical plausibility of predictions (for example, conservation of mass, correct signs, realistic ranges).
6. If a result is not clear, write "unknown". Do not guess.
7. Before you change more than one file, write a short plan as numbered steps.
8. Commit only when the user asks. Do not push.
9. Use the author `lpuerner` with the GitHub noreply address.
   Do not add a Co-Authored-By line or other Claude attribution.
10. Do not commit the paper system: `References/` (PDFs, text cache, notes, `index.json`).

## 5. Examples

### 5.1 Code comment

Bad:
```python
# Here we're basically setting up the normalization so the network trains nicely
```

Good:
```python
# Normalize the input parameters with the mean and the standard deviation of the training set.
```

### 5.2 Commit message

Bad: `Fixed some stuff in the data loading and improved training`

Good: `Correct the cell order in the data loader. Add a seed to the training script.`

### 5.3 Answer in the chat

Bad:
"So I went ahead and tweaked the learning rate, and it's looking way better now!"

Good:
"I changed the learning rate from 1e-3 to 3e-4.
The validation loss decreases from 0.042 to 0.031 after 200 epochs.
The test set is not used."
