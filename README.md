# Practice agents

A small slice of two apps I built for my own practice, a language coach and a chess coach. It holds the loop that runs each agent, the board tools the chess mentor calls, and the limits that cap how much each person can use them and what a day can cost. The two sessions recorded on [n8halsey.ai](https://n8halsey.ai) are here too, and they replay step by step without a key.

Most of each app is plain code. A model is called only where one is needed, and every step says which it was, with its tokens and its cost.

For example, in the recorded chess session I try a wrong move and ask the mentor why it fails. This is part of what the replay prints for that one reply:

```
plain code, 0 ms: Plain code set up the board from the position in front of me.
model call, 2082 ms, 2007 tokens in, 160 tokens out, recorded cost $0.00657: The model read the position and chose to check whether a move is legal, compare a move with the solution and play out a line.
board tool, plain code, 0 ms: Check a move is legal, input d6, the pawn from d7 to d6, recorded output: Legal: d6, the pawn from d7 to d6.
board tool, plain code, 0 ms: Compare with the solution, input d6, the pawn from d7 to d6, recorded output: d6 does not match the solution's next move.
model call, 4275 ms, 2400 tokens in, 308 tokens out, recorded cost $0.00425: The model wrote the reply.
```

## What is here and what is not

This is a slice of the two apps, not the apps themselves.

- Chess: the mentor, its board tools, and 24 puzzles from the Lichess puzzle database, which is public domain. The training plan's rating and review rules are not here.
- Languages: the listen and write exercise, graded with one model call per answer, in Spanish, French and Italian. Each language has six sample exercises, and the grading rubric is a short stand-in. The full exercise banks and the rubric I grade with are not here.
- The recorded languages session is a conversation scene from the app. It replays as it was recorded, and the code that produced it is not here.

## Requirements

Python 3.11 or later.

```
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

The only runtime dependency is `chess`. The model call uses the Python standard library.

## Replay a recorded session

```
python -m practice replay chess
python -m practice replay languages
```

Each step is printed with whether it ran as plain code or called a model, and with the tokens and cost that were recorded. For the chess session the board tool steps are run again, and each recomputed value is compared with the recorded one.

## Run the live commands

The live commands call the Anthropic Messages API with your own key.

```
export ANTHROPIC_API_KEY=your-key
python -m practice chess live
python -m practice chess live --puzzle t7WVu --question "Where should I look first?"
python -m practice languages live
python -m practice languages live --language fr --size 3 --seed 1
```

The chess command picks a puzzle, asks the mentor your question, and prints the reply and the trace. The languages command builds one block of listen and write exercises, asks for an answer to each, grades each answer, and prints the trace. Pass `--answer` once per exercise to give answers without typing them.

The counts live in the memory of the running process, so every run starts with nothing used.

## Limits

Every limit is read from `config/practice.json`, and the models and prices from `config/models.json`. A test fails if a limit, a model name or a sentence is written into the agent code instead.

Chess mentor:

- Each reply may use at most 4 model calls.
- A line the mentor plays out may run at most 6 moves.
- Tools are switched off once a reply has used half of its 24 seconds.
- Each person may start 5 exercises a day and ask 5 questions a day.
- Each model call may write at most 400 tokens.

Languages:

- Each person may build 2 blocks a day, of at most 5 exercises each.
- Each model call may write at most 600 tokens.
- When the budget is spent, a graded answer comes back with the expected answer and no grading.

Both:

- The budget is $3.00 a day and $30.00 a month. The worst case of a whole reply is reserved before the first model call and settled to the real cost after the last.
- A question is counted before the model is called and given back when the model fails.
- A message may be at most 1000 characters.

## Tests

```
python -m pytest
```

The tests need no key and no network. The model is replaced by a fake in every test.

## License

GPL-3.0-or-later. The full terms are in `LICENSE`.
