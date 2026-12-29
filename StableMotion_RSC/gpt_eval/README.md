# Rolling shutter correction evaluation

Run `score_rolling_shutter.py` from this folder with Python 3.10+ and Pillow. Each source file must contain three equally wide images side by side, in the order `[RS input | Yang (RS-Diffusion) | Ours (StableMotion)]`. Use a unique filename stem for each triptych.

## Scoring modes

| Mode | Requests per triptych | Images in each request |
| --- | --- | --- |
| `joint` (default, Table IV) | 1 | RS input, RS-Diffusion output, StableMotion output |
| `independent` | 2 | RS input and one corrected output |

In joint mode, the evaluator compares each output with the input and with the other output. It returns separate ratings for each method. In independent mode, each request contains one method's result and asks the evaluator to assess that output against the input alone.

Each output receives five integer ratings from 0 to 10. The weighted sum uses RS suppression (0.30), geometry and structure (0.25), content preservation (0.20), artifact control (0.15), and naturalness (0.10). Table IV reports the mean of each rating and the mean weighted score per method. The script also records a tie when the absolute difference in weighted scores is at most 0.25. The joint evaluator's own preference is saved separately as `model_winner`.

## Table IV records

The [evaluation archive](https://drive.google.com/drive/folders/1Q5ZHmK6mjOPiMhzktfJi52NKcgU3qv5S?usp=sharing) provides the rubric, per-image scores, summary statistics, and raw responses. In each joint run, `summary.json` gives the mean scores to four decimal places under `methods.yang.overall.mean` and `methods.ours.overall.mean`.

| Benchmark | Joint scoring run | RS-Diffusion | StableMotion |
| --- | --- | ---: | ---: |
| RSC-F | [yang_ours_1_gpt54](https://drive.google.com/drive/folders/1eEsKP7nd4qeHbXnlUjHSSGrntH7_Vv44) | 6.12 | 6.51 |
| RSC-P | [yang_ours_2_gpt54](https://drive.google.com/drive/folders/1Slv6Sw1qXIVAIAL5dKPqut425t1kjylb) | 6.76 | 7.29 |

For RSC-F, download the [joint run's sample manifest](https://drive.google.com/file/d/1Z9JDkAHxHZ_rSMcIv70gDPozj7sTS__N/view?usp=drivesdk) and use the corresponding triptych filenames. A new random draw can select different frames. RSC-P uses the full set of triptychs. The archive folders ending in `_independent` correspond to independent scoring runs.

## Run the scorer

Validate the images and write the rubric and settings locally without an API key or network requests.

```bash
python score_rolling_shutter.py /path/to/RSC-F --sample-manifest sample_manifest.txt \
    --scoring-mode joint --dry-run --save-dir scores_rsc/check
```

For live scoring, copy `provider.example.json` to `provider.json` and set your Responses API endpoint and key in the local copy. The repository ignores `provider.json`. If the file contains several providers, choose one with `--provider-name`. The following commands send images to that provider and may incur charges.

```bash
python score_rolling_shutter.py /path/to/RSC-F --sample-manifest sample_manifest.txt \
    --scoring-mode joint --save-dir scores_rsc/frames_joint
python score_rolling_shutter.py /path/to/RSC-P --scoring-mode joint --save-dir scores_rsc/photos_joint
python score_rolling_shutter.py /path/to/RSC-P --scoring-mode independent --save-dir scores_rsc/photos_independent
```

Both modes default to `gpt-5.4`, high-detail images, and a strict JSON schema. Use `--limit N --sample-seed SEED` for a new random subset. Run `python score_rolling_shutter.py --help` to see all options.

## Outputs and resuming

Use a separate output directory for each mode and data selection. Add `--resume` to the same command to reuse completed requests. The script saves each response as it arrives.

- `pair_scores.jsonl` and `pair_scores.csv` contain one record per triptych in joint mode and one per method per triptych in independent mode. The JSONL records include rationales.
- Independent runs also generate `comparison_pairs.jsonl` and `comparison_pairs.csv` when combining the two methods' scores.
- `summary.json` records the scoring mode, rubric weights, means, standard deviations, confidence intervals, and win counts.
- `rubric_prompt.txt` contains the rubric for the selected mode.
- `raw_responses/` stores one JSON file per request.
- `sample_manifest.txt` lists the selected triptychs when a manifest or a sampling limit is supplied.

## Offline tests

```bash
python -m unittest test_score_rolling_shutter
```
