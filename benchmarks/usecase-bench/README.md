# usecase-bench

A one-minute benchmark of what a chat model is used for, scored on the outcome as well as the
speed. One Python file, standard library only, for any OpenAI-compatible endpoint. It does not
depend on this repository.

```sh
OPENAI_API_KEY=... ./usecase_bench.py --base-url https://host/v1 --model NAME
./usecase_bench.py --base-url http://127.0.0.1:8000/v1 --model NAME --api-key-file FILE -v
```

## What it runs

Twenty-seven tasks at each temperature (0 and 1 by default), fixed seeds:

| category | tasks | scored by |
|---|---|---|
| qa | 8 short questions with one right answer | the answer appears in the reply |
| code | 4 small Python functions | the function passes its tests |
| tools | 4 function calls, 1 where no call is wanted | the right function and arguments |
| agent | 1 three-turn tool conversation (query, act, report) | every turn's call or answer |
| copy | rename in a file, edit a JSON array, repeat a paragraph | exact after normalising |
| prefill | 2 lookups in long documents, 1 repeat over the same document | the value |
| prose | 2 pieces of open writing | not judged: length and repetition only |

For each category it reports tasks passed, output tokens, tokens a second while generating, time
to the first token and prompt tokens a second. The repeat of the long prompt gives a cold and a
warm first-token time, which shows whether the server reuses prompt prefixes.

No output limit is sent: a reply runs to its own end, because a cut answer cannot be judged.
One still running after `--task-timeout` seconds (180 by default) is abandoned and left
unscored, reported as **cut**; so is one that stopped at a limit the server imposed.

## Options worth knowing

- `--temps 0,0.7,1` and `--seeds 1,2,3`: more seeds make a temperature run less noisy.
- `--concurrency N`: N tasks at once, for aggregate throughput.
- `--out run.json`, then `--compare run.json` on a later run to print the two side by side.
- `--only code,tools`: some categories only. `--prefill-lines 400`: the long documents' size
  (about 20 tokens a line; lower it for a small context window).
- `--extra '{"key": value}'`: merged into every request body.
- `--no-exec`: do not run the code the model wrote (those tasks are then unscored). They run in
  a subprocess with a ten-second timeout and no sandbox beyond that.
- `--metrics-url`, `--metric-names`: optional Prometheus counters for decode steps and draft
  proposals, where a server has them.

## Reading it

At temperature 0 two builds of one model should pass the same tasks; a task that flips is worth
reading in the `--out` file. At temperature 1 one seed is one sample: compare pass counts over
several seeds, not single tasks.

It is small on purpose. It tells a broken or degraded model from a working one and gives a
speed profile by use; it does not rank two good models.
