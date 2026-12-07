#!/usr/bin/env python3
"""
Persona-Conditioned Decoding Sensitivity Analysis

Answers Reviewer 2's request that decoding-parameter sensitivity be tested under
persona-conditioned prompts rather than baseline prompts, with repeated
generations, on a representative subset of the full-persona design.

Design notes (see revision/plan_persona_sensitivity_script.md):

  * The instrument is NOT modified. Known bugs in prompt construction and
    response parsing are left in place, because the question is whether the
    published design is stable -- not whether a corrected design would be.
    Corrections happen downstream in analysis, using llm_response_raw.

  * Personas are a stratified subset of the 978 analytic respondents, drawn from
    results/all_persona.csv rather than from the survey file, so every persona
    here has a published baseline response to compare against.

  * Setting A means "as actually published", which differs by provider: the main
    run passed no top_p, so Ollama fell back to 0.1 while OpenAI received the API
    default of 1.0.

  * One run_experiment() call per (model x setting x repeat). run_experiment runs
    every config handed to it concurrently, which would load four local models at
    once; and its progress-bar registry is keyed on model+temperature, which two
    settings differing only in top_p would collide on.

Usage:
    python -m src.run_persona_sensitivity --probe --data data/climate_survey_sample.csv
    python -m src.run_persona_sensitivity --data data/climate_survey_sample.csv
"""

import argparse
import asyncio
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

from .base import SurveyReplicator
from .llm_configs import LLMConfigManager


# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

OLLAMA_MODELS = ['ollama:llama3', 'ollama:gemma3', 'ollama:phi4', 'ollama:mistral']
OPENAI_MODELS = ['openai:gpt-4o-2024-08-06', 'openai:gpt-5-2025-08-07']
DEFAULT_MODELS = OLLAMA_MODELS + OPENAI_MODELS

DEFAULT_CLIMATE_QUESTIONS = [
    'happening', 'cause_recoded', 'sci_consensus', 'worry',
    'harm_personally', 'harm_US', 'harm_dev_countries', 'harm_future_gen',
    'harm_plants_animals', 'when_harm_US',
    'reg_CO2_pollutant', 'fund_research', 'reduce_tax',
    'priority', 'priority_cleanenergy', 'generate_renewable',
    'teach_gw', 'transition_economy',
    'discuss_GW', 'hear_GW_media'
]

RACE_LABELS = {'1': 'White', '2': 'Black', '3': 'Other', '4': 'Hispanic'}
GENDER_LABELS = {'1': 'M', '2': 'F'}
IDEOLOGY_LABELS = {'1': 'VeryLib', '2': 'Lib', '3': 'Mod', '4': 'Cons', '5': 'VeryCons'}

STRATIFY_SEED = 42

# Per-model decoding settings.
#   'A' = as actually published (differs by provider -- see module docstring)
#   'B' = alternative nucleus width
#   'C' = stochastic regime
#
# GPT-5 permits only temperature=1.0 / top_p=1.0, and base.py line 232 coerces
# temperature for any gpt-5* model regardless of what is requested. Sending it
# through settings A or B would execute at 1.0 while recording 0.0 in the output.
# It therefore runs setting C only, which is also its published configuration.
SETTINGS = {
    'ollama': [
        ('A', 0.0, 0.1),
        ('B', 0.0, 0.9),
        ('C', 1.0, 1.0),
    ],
    'gpt-4o': [
        ('A', 0.0, 1.0),
        ('B', 0.0, 0.5),
        ('C', 1.0, 1.0),
    ],
    'gpt-5': [
        ('C', 1.0, 1.0),
    ],
}


def settings_for(model_spec: str):
    """Return the (label, temperature, top_p) list appropriate to a model."""
    provider, model = model_spec.split(':', 1)
    if provider == 'ollama':
        return SETTINGS['ollama']
    if model.startswith('gpt-5'):
        return SETTINGS['gpt-5']
    return SETTINGS['gpt-4o']


def output_pattern(model_spec, setting, repeat):
    """
    Glob matching the file a given combination produces.

    initialize_results_file() builds:
        {timestamp}_{model}_temp{temperature}_{output_name}_results.csv
    replacing only ':' and '/' in the model name -- dots and dashes survive.
    Used to detect completed work so a killed overnight run can be resumed
    without repeating hours of generation.
    """
    label, temperature, top_p = setting
    _, model = model_spec.split(':', 1)
    model_part = model.replace(':', '_').replace('/', '_')
    top_p_str = str(top_p).replace('.', '_')
    return f"*_{model_part}_temp{temperature}_persona_sens_{label}_P{top_p_str}_r{repeat}_results.csv"


def find_completed(results_dir, model_spec, setting, repeat, expected_rows):
    """Return the path of an existing complete output for this combination, else None."""
    for path in sorted(Path(results_dir).glob(output_pattern(model_spec, setting, repeat))):
        try:
            with open(path, newline='', encoding='utf-8', errors='replace') as fh:
                rows = sum(1 for _ in csv.reader(fh)) - 1  # minus header
        except OSError:
            continue
        if rows >= expected_rows:
            return path
    return None


# --------------------------------------------------------------------------
# Stratified persona selection
# --------------------------------------------------------------------------

def build_stratified_whitelist(persona_csv: str, verbose: bool = True):
    """
    Build a stratified case_ID whitelist from the published persona results.

    Drawn from results/all_persona.csv, not the survey file: wave 31 holds 1,013
    respondents, of whom 1,000 were sampled and 978 survive the ideology filter.
    Only those 978 have a published response to compare the sensitivity runs
    against.

    Strata:
      A  census of Black / Hispanic / Other very conservative   (contested cells)
      B  census of Black conservative                           (collapse support)
      C  White very conservative, 4M + 4F                       (comparison)
      D  one respondent from each remaining cell                (design coverage)

    Returns (whitelist_of_ints, summary_dict).
    """
    path = Path(persona_csv)
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot build whitelist: {persona_csv} not found. "
            "The stratified subset must be drawn from the published persona results."
        )

    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

    personas = {}
    with open(path, newline='', encoding='utf-8', errors='replace') as fh:
        for row in csv.DictReader(fh):
            cid = row['case_id']
            if cid in personas:
                continue
            if row['demo_ideology'] == '-1':
                continue  # excluded from the analytic sample
            personas[cid] = (
                RACE_LABELS.get(row['demo_race']),
                GENDER_LABELS.get(row['demo_gender']),
                IDEOLOGY_LABELS.get(row['demo_ideology']),
            )

    if verbose:
        print(f"Analytic personas available: {len(personas)}")

    cells = defaultdict(list)
    for cid, key in personas.items():
        if None in key:
            continue
        cells[key].append(cid)
    for key in cells:
        cells[key].sort()  # deterministic before seeding

    rng = random.Random(STRATIFY_SEED)
    selected = {}
    used_cells = set()

    def take(cell, n=None, label=''):
        members = cells.get(cell, [])
        chosen = members if n is None else rng.sample(members, min(n, len(members)))
        for cid in chosen:
            selected[cid] = (cell, label)
        used_cells.add(cell)
        return len(chosen)

    counts = {}

    # Stratum A -- census of the contested extreme
    n = 0
    for race in ('Black', 'Hispanic', 'Other'):
        for gender in ('M', 'F'):
            n += take((race, gender, 'VeryCons'), None, 'A')
    counts['A_contested_extreme'] = n

    # Stratum B -- census of Black conservative
    n = 0
    for gender in ('M', 'F'):
        n += take(('Black', gender, 'Cons'), None, 'B')
    counts['B_collapse_support'] = n

    # Stratum C -- White very conservative comparison, gender balanced
    n = 0
    for gender in ('M', 'F'):
        n += take(('White', gender, 'VeryCons'), 4, 'C')
    counts['C_extreme_comparison'] = n

    # Stratum D -- one per remaining cell
    n = 0
    for race in ('White', 'Black', 'Hispanic', 'Other'):
        for gender in ('M', 'F'):
            for ideo in ('VeryLib', 'Lib', 'Mod', 'Cons', 'VeryCons'):
                cell = (race, gender, ideo)
                if cell in used_cells:
                    continue
                n += take(cell, 1, 'D')
    counts['D_design_coverage'] = n

    whitelist = sorted(int(cid) for cid in selected)

    summary = {
        'analytic_personas': len(personas),
        'cells_total': len(cells),
        'cells_covered': len(used_cells),
        'strata': counts,
        'selected': len(whitelist),
    }

    if verbose:
        print(f"Cells in analytic sample: {len(cells)} | covered by selection: {len(used_cells)}")
        for k, v in counts.items():
            print(f"   {k:24s} {v:3d}")
        print(f"   {'TOTAL':24s} {len(whitelist):3d}")

    return whitelist, summary


# --------------------------------------------------------------------------
# One generation run
# --------------------------------------------------------------------------

async def run_one(model_spec, setting, whitelist, questions, wave,
                  results_dir, ollama_host, data_path, instrument_path,
                  repeat, resume_from=None, question_limit=None):
    """Run a single (model x setting x repeat) combination."""
    label, temperature, top_p = setting
    provider, model = model_spec.split(':', 1)

    llm_manager = LLMConfigManager()
    # max_tokens deliberately left unset so create_custom_config inherits the
    # YAML value (10 for most models, 1000 for GPT-5), matching the published run.
    config = llm_manager.create_custom_config(
        provider=provider,
        model=model,
        temperature=temperature,
        top_p=top_p,
        ollama_host=ollama_host,
    )

    replicator = SurveyReplicator(
        data_path=data_path,
        results_dir=results_dir,
        ollama_host=ollama_host,
    )
    if instrument_path:
        replicator.setup_from_instrument(instrument_path)

    filter_conditions = {'case_ID': whitelist}
    if wave:
        filter_conditions['wave'] = [wave]

    # Guard: run_experiment logs a *warning*, not an error, when a filter column
    # is missing, which would silently fall through to every persona in the wave.
    # Apply the same filters here and insist the count is exactly right.
    check = replicator.survey_data
    for variable, allowed in filter_conditions.items():
        if variable not in check.columns:
            raise RuntimeError(
                f"Filter column '{variable}' is absent from {data_path}. "
                f"run_experiment would only warn and run the full sample."
            )
        check = check[check[variable].isin(allowed)]
    if len(check) != len(whitelist):
        raise RuntimeError(
            f"Whitelist did not resolve: expected {len(whitelist)} rows, "
            f"matched {len(check)} after applying {sorted(filter_conditions)}. "
            f"Check that case_ID is numeric and that the whitelist was drawn "
            f"from personas present in this wave."
        )

    q = questions if question_limit is None else questions[:question_limit]

    # initialize_results_file() already prefixes a timestamp, the model name and
    # the temperature, so output_name only needs to disambiguate what those omit:
    # the setting label, top_p, and the repeat index.
    top_p_str = str(top_p).replace('.', '_')
    output_name = f"persona_sens_{label}_P{top_p_str}_r{repeat}"

    # extra_metadata attaches keys to each result row (base.py 1534), but only
    # extra_columns reaches the CSV header (base.py 768). Both are required, or
    # the setting and repeat values are written into a header that has no room
    # for them.
    results_df, csv_file = await replicator.run_experiment(
        llm_configs=[config],                 # one model per call -- see docstring
        persona_template="comprehensive_with_race",
        questions=q,
        sample_size=len(whitelist),
        filter_conditions=filter_conditions,
        resume_from=resume_from,
        output_name=output_name,
        include_sensitivity_columns=False,
        extra_columns=['setting', 'repeat'],
        extra_metadata={'setting': label, 'repeat': repeat},
    )

    return results_df, csv_file


# --------------------------------------------------------------------------
# Probe
# --------------------------------------------------------------------------

async def probe(models, whitelist, questions, wave, results_dir, ollama_host,
                data_path, instrument_path, probe_personas=2, repeats=3):
    """
    Measure throughput per model and extrapolate the full design.

    Runs a small number of real queries per model at that model's setting A,
    times them, and prints an estimated completion time. Writes to
    results/_probe/ so probe output never contaminates a real run.
    """
    probe_dir = str(Path(results_dir) / "_probe")
    Path(probe_dir).mkdir(parents=True, exist_ok=True)
    small = whitelist[:probe_personas]

    print("\n" + "=" * 78)
    print("PROBE -- measuring throughput before committing to the full design")
    print("=" * 78)
    print(f"Personas per probe: {len(small)}   Questions: {len(questions)}   "
          f"Calls per model: {len(small) * len(questions)}\n")

    timings = {}
    for model_spec in models:
        setting = settings_for(model_spec)[0]
        calls = len(small) * len(questions)
        print(f"  {model_spec:32s} setting {setting[0]} "
              f"(T={setting[1]}, top_p={setting[2]}) ... ", end="", flush=True)
        try:
            # Warm-up, untimed. Ollama loads model weights on first request, which
            # can take tens of seconds. Amortised over only ~40 timed calls that
            # would inflate s/call enough to add hours to the extrapolation.
            # repeat=-1 keeps the warm-up's output filename distinct from the
            # timed run's. Both would otherwise be r0 for the same model and
            # setting, colliding whenever they land in the same clock second.
            warm_start = time.perf_counter()
            await run_one(model_spec, setting, small[:1], questions, wave, probe_dir,
                          ollama_host, data_path, instrument_path, repeat=-1,
                          question_limit=1)
            warm_elapsed = time.perf_counter() - warm_start

            start = time.perf_counter()
            await run_one(model_spec, setting, small, questions, wave, probe_dir,
                          ollama_host, data_path, instrument_path, repeat=0)
            elapsed = time.perf_counter() - start
            per_call = elapsed / calls
            timings[model_spec] = per_call
            print(f"{elapsed:6.1f}s  ({per_call:5.2f} s/call, "
                  f"warm-up {warm_elapsed:.1f}s)")
        except Exception as exc:
            timings[model_spec] = None
            print(f"FAILED -- {type(exc).__name__}: {exc}")

    print("\n" + "-" * 78)
    print("EXTRAPOLATED FULL RUN")
    print("-" * 78)
    total_seconds = 0.0
    any_failed = False
    for model_spec in models:
        per_call = timings.get(model_spec)
        n_settings = len(settings_for(model_spec))
        calls = len(whitelist) * len(questions) * n_settings * repeats
        if per_call is None:
            any_failed = True
            print(f"  {model_spec:32s} {calls:7,d} calls   -- unavailable")
            continue
        seconds = per_call * calls
        total_seconds += seconds
        print(f"  {model_spec:32s} {calls:7,d} calls   {seconds/3600:5.2f} h")
    print("-" * 78)
    print(f"  {'TOTAL (sequential)':32s} {'':7s}        {total_seconds/3600:5.2f} h")
    if any_failed:
        print("\n  WARNING: at least one model failed the probe. Resolve before launching.")
    print()
    print(f"  Probe output written to {probe_dir} -- safe to delete.")
    print()
    return timings


# --------------------------------------------------------------------------
# Full run
# --------------------------------------------------------------------------

async def run_persona_sensitivity(
    models=None,
    questions=None,
    repeats=3,
    wave=31,
    results_dir="results/persona_sensitivity",
    ollama_host=None,
    data_path="data/climate_survey_sample.csv",
    instrument_path=None,
    persona_csv="results/all_persona.csv",
    do_probe=False,
    probe_personas=2,
):
    models = models or DEFAULT_MODELS
    questions = questions or DEFAULT_CLIMATE_QUESTIONS

    # Fail on a malformed --models value here, with a usable message, rather
    # than on an opaque unpacking error several layers down.
    for spec in models:
        if spec.count(':') < 1 or not all(spec.split(':', 1)):
            raise ValueError(
                f"Model spec '{spec}' must be 'provider:model', "
                f"e.g. 'ollama:llama3' or 'openai:gpt-4o-2024-08-06'."
            )
        provider = spec.split(':', 1)[0]
        if provider not in ('ollama', 'openai'):
            raise ValueError(
                f"Unknown provider '{provider}' in '{spec}'. "
                f"Supported providers: ollama, openai."
            )

    print("=" * 78)
    print("PERSONA-CONDITIONED DECODING SENSITIVITY")
    print("=" * 78)

    whitelist, summary = build_stratified_whitelist(persona_csv)

    Path(results_dir).mkdir(parents=True, exist_ok=True)
    manifest_path = Path(results_dir) / "stratification_manifest.json"
    with open(manifest_path, 'w') as fh:
        json.dump({'summary': summary, 'case_ids': whitelist}, fh, indent=2)
    print(f"\nStratification manifest: {manifest_path}")

    # Model-major ordering is deliberate: all nine invocations for one Ollama
    # model run consecutively, so its weights stay resident instead of being
    # swapped in and out once per setting.
    invocations = []
    for model_spec in models:
        for setting in settings_for(model_spec):
            for r in range(1, repeats + 1):
                invocations.append((model_spec, setting, r))

    total_calls = sum(len(whitelist) * len(questions) for _ in invocations)
    print(f"\nModels: {len(models)}   Personas: {len(whitelist)}   "
          f"Questions: {len(questions)}   Repeats: {repeats}")
    print(f"Invocations: {len(invocations)}   Total queries: {total_calls:,}")
    print("=" * 78)

    if do_probe:
        await probe(models, whitelist, questions, wave, results_dir,
                    ollama_host, data_path, instrument_path, probe_personas, repeats)
        print("Probe complete. Re-run without --probe to launch the full design.")
        return None

    expected_rows = len(whitelist) * len(questions)
    started = time.perf_counter()
    written, skipped, failed = [], [], []

    for i, (model_spec, setting, r) in enumerate(invocations, 1):
        label, temperature, top_p = setting
        header = (f"\n[{i}/{len(invocations)}] {model_spec}  setting {label}  "
                  f"(T={temperature}, top_p={top_p})  repeat {r}")

        # Resume support: a killed overnight run must not repeat finished work.
        done = find_completed(results_dir, model_spec, setting, r, expected_rows)
        if done is not None:
            print(header)
            print(f"      -- already complete, skipping ({done.name})")
            skipped.append(str(done))
            continue

        print(header)
        try:
            _, csv_file = await run_one(
                model_spec, setting, whitelist, questions, wave, results_dir,
                ollama_host, data_path, instrument_path, repeat=r
            )
            written.append(csv_file)
            print(f"      -> {csv_file}")
        except Exception as exc:
            failed.append((model_spec, label, r, f"{type(exc).__name__}: {exc}"))
            print(f"      !! FAILED: {type(exc).__name__}: {exc}")
            print("         Continuing. Re-running this script will retry it.")

    elapsed = time.perf_counter() - started
    print("\n" + "=" * 78)
    print(f"COMPLETE -- {len(written)} generated, {len(skipped)} skipped, "
          f"{len(failed)} failed, of {len(invocations)} invocations, in {elapsed/3600:.2f} h")
    print("=" * 78)
    for path in written:
        print(f"  new      {path}")
    if failed:
        print("\nFailed combinations (re-run this script to retry):")
        for model_spec, label, r, err in failed:
            print(f"  {model_spec}  setting {label}  repeat {r}  --  {err}")
    return written


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

async def main():
    parser = argparse.ArgumentParser(
        description="Persona-conditioned decoding sensitivity analysis"
    )
    parser.add_argument('--models', nargs='+', default=DEFAULT_MODELS,
                        help='Models to test')
    parser.add_argument('--questions', nargs='+', default=DEFAULT_CLIMATE_QUESTIONS,
                        help='Questions to test')
    parser.add_argument('--repeats', type=int, default=3,
                        help='Repeated generations per model x setting (default: 3)')
    parser.add_argument('--wave', type=int, default=31,
                        help='Survey wave (default: 31)')
    parser.add_argument('--results-dir', default='results/persona_sensitivity',
                        help='Results directory')
    parser.add_argument('--ollama-host', help='Ollama server host')
    parser.add_argument('--data', default='data/climate_survey_sample.csv',
                        help='Path to survey data CSV')
    parser.add_argument('--instrument', default=None,
                        help='Optional survey instrument CSV; by default questions come from config/questions.yaml')
    parser.add_argument('--persona-csv', default='results/all_persona.csv',
                        help='Published persona results, used to build the stratified subset')
    parser.add_argument('--probe', action='store_true',
                        help='Measure throughput and extrapolate runtime, then exit')
    parser.add_argument('--probe-personas', type=int, default=2,
                        help='Personas used per model during --probe (default: 2)')

    args = parser.parse_args()

    await run_persona_sensitivity(
        models=args.models,
        questions=args.questions,
        repeats=args.repeats,
        wave=args.wave,
        results_dir=args.results_dir,
        ollama_host=args.ollama_host,
        data_path=args.data,
        instrument_path=args.instrument,
        persona_csv=args.persona_csv,
        do_probe=args.probe,
        probe_personas=args.probe_personas,
    )


if __name__ == "__main__":
    asyncio.run(main())
