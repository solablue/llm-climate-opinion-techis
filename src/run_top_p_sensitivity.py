#!/usr/bin/env python3
"""
Top-p Sensitivity Analysis
Runs baseline (no persona) experiment across different top_p values
with temperature fixed at 0.0.

Uses the same 5 models and 20 questions as the temperature sensitivity analysis.
Skips top_p=0.1 (covered by existing baseline data).
"""

import asyncio
import argparse
from .run_baseline import run_baseline


# Same models as temperature sensitivity analysis (excludes GPT-5)
DEFAULT_MODELS = [
    'ollama:llama3',
    'ollama:gemma3',
    'ollama:phi4',
    'ollama:mistral',
    'openai:gpt-4o-2024-08-06'
]

DEFAULT_CLIMATE_QUESTIONS = [
    'happening', 'cause_recoded', 'sci_consensus', 'worry',
    'harm_personally', 'harm_US', 'harm_dev_countries', 'harm_future_gen',
    'harm_plants_animals', 'when_harm_US',
    'reg_CO2_pollutant', 'fund_research', 'reduce_tax',
    'priority', 'priority_cleanenergy', 'generate_renewable',
    'teach_gw', 'transition_economy',
    'discuss_GW', 'hear_GW_media'
]

# top_p values to test (0.1 already exists in baseline data)
TOP_P_VALUES = [0.5, 0.9]

FIXED_TEMPERATURE = 0.0


async def run_top_p_sensitivity(
    models: list = None,
    questions: list = None,
    samples_per_config: int = 100,
    top_p_values: list = None,
    results_dir: str = "results",
    ollama_host: str = None,
    resume_from: str = None,
    data_path: str = "data/climate_survey_results.csv",
    instrument_path: str = None
):
    """
    Run baseline experiment across multiple top_p values with temperature=0.

    Args:
        models: List of model strings (default: 5 models from temp analysis)
        questions: List of questions (default: 20 climate questions)
        samples_per_config: Samples per question per model (default: 100)
        top_p_values: List of top_p values to test (default: [0.5, 0.9])
        results_dir: Directory for results
        ollama_host: Ollama server host
        data_path: Path to survey data CSV
        instrument_path: Optional survey instrument CSV (default: use config/questions.yaml)
    """
    models = models or DEFAULT_MODELS
    questions = questions or DEFAULT_CLIMATE_QUESTIONS
    top_p_values = top_p_values or TOP_P_VALUES

    print("=" * 80)
    print("TOP-P SENSITIVITY ANALYSIS")
    print("=" * 80)
    print(f"\nTemperature: {FIXED_TEMPERATURE} (fixed)")
    print(f"Top-p values: {top_p_values}")
    print(f"Models: {len(models)}")
    print(f"Questions: {len(questions)}")
    print(f"Samples per config: {samples_per_config}")
    total = len(top_p_values) * len(models) * len(questions) * samples_per_config
    print(f"Total queries: {total}")
    print("=" * 80)

    for top_p in top_p_values:
        print(f"\n{'='*80}")
        print(f"Running top_p = {top_p} (temperature = {FIXED_TEMPERATURE})")
        print(f"{'='*80}\n")

        await run_baseline(
            models=models,
            questions=questions,
            samples_per_config=samples_per_config,
            results_dir=results_dir,
            ollama_host=ollama_host,
            resume_from=resume_from,
            data_path=data_path,
            instrument_path=instrument_path,
            temperature=FIXED_TEMPERATURE,
            top_p=top_p
        )

    print(f"\n{'='*80}")
    print("TOP-P SENSITIVITY ANALYSIS COMPLETE")
    print(f"{'='*80}")


async def main():
    parser = argparse.ArgumentParser(
        description="Run top-p sensitivity analysis (baseline, no persona)"
    )
    parser.add_argument(
        '--models',
        nargs='+',
        default=DEFAULT_MODELS,
        help='Models to test'
    )
    parser.add_argument(
        '--questions',
        nargs='+',
        default=DEFAULT_CLIMATE_QUESTIONS,
        help='Questions to test'
    )
    parser.add_argument(
        '--samples',
        type=int,
        default=100,
        help='Samples per question per model (default: 100)'
    )
    parser.add_argument(
        '--top-p-values',
        nargs='+',
        type=float,
        default=TOP_P_VALUES,
        help='Top-p values to test (default: 0.5 0.9)'
    )
    parser.add_argument(
        '--results-dir',
        default='results',
        help='Results directory (default: results)'
    )
    parser.add_argument(
        '--ollama-host',
        help='Ollama server host'
    )
    parser.add_argument(
        '--data',
        default='data/climate_survey_results.csv',
        help='Path to survey data CSV'
    )
    parser.add_argument(
        '--instrument',
        default=None,
        help='Optional survey instrument CSV; by default questions come from config/questions.yaml'
    )
    parser.add_argument(
        '--resume',
        help='Resume from existing CSV file'
    )

    args = parser.parse_args()

    await run_top_p_sensitivity(
        models=args.models,
        questions=args.questions,
        samples_per_config=args.samples,
        top_p_values=args.top_p_values,
        results_dir=args.results_dir,
        ollama_host=args.ollama_host,
        resume_from=args.resume,
        data_path=args.data,
        instrument_path=args.instrument
    )


if __name__ == "__main__":
    asyncio.run(main())
