#!/usr/bin/env python3
"""
Baseline Experiment
Runs survey questions without any persona (no demographic context).
"""

import asyncio
import argparse
from .base import SurveyReplicator
from .llm_configs import LLMConfigManager


async def run_baseline(
    models: list,
    questions: list = None,
    samples_per_config: int = 1,
    results_dir: str = "results",
    ollama_host: str = None,
    resume_from: str = None,
    data_path: str = "data/climate_survey_results.csv",
    instrument_path: str = None,
    temperature: float = None,
    top_p: float = None
):
    """
    Run baseline experiment without personas

    Args:
        models: List of model strings (e.g., ['ollama:llama3'])
        questions: List of questions (default: all climate questions)
        samples_per_config: Number of times to ask each question per model (default: 1)
        results_dir: Directory for results
        ollama_host: Ollama server host
        resume_from: Path to existing CSV file to resume from
        data_path: Path to survey data CSV
        instrument_path: Optional survey instrument CSV (default: use config/questions.yaml)
        temperature: Override temperature for all models
        top_p: Override top_p for all models
    """

    print("="*80)
    print("BASELINE EXPERIMENT (No Persona)")
    print("="*80)
    print(f"\nModels: {models}")
    print(f"Questions: {len(questions)} climate opinion questions")
    print(f"Samples per model: {samples_per_config}")
    if temperature is not None:
        print(f"Temperature override: {temperature}")
    if top_p is not None:
        print(f"Top-p override: {top_p}")
    print(f"Total queries: {len(models)} models × {len(questions)} questions × {samples_per_config} samples = {len(models) * len(questions) * samples_per_config}")

    print("\n" + "="*80 + "\n")

    # Initialize managers
    llm_manager = LLMConfigManager()

    # Parse model specifications
    llm_configs = []
    for model_spec in models:
        provider, model = model_spec.split(':')
        config = llm_manager.create_custom_config(
            provider=provider,
            model=model,
            temperature=temperature,
            top_p=top_p,
            ollama_host=ollama_host
        )
        llm_configs.append(config)

    # Initialize replicator
    replicator = SurveyReplicator(
        data_path=data_path,
        results_dir=results_dir,
        ollama_host=ollama_host
    )
    if instrument_path:
        replicator.setup_from_instrument(instrument_path)

    # Run baseline experiment
    results_df = await replicator.run_baseline_experiment(
        llm_configs=llm_configs,
        questions=questions,
        samples_per_config=samples_per_config,
        resume_from=resume_from
    )

    print("\n" + "="*80)
    print("BASELINE EXPERIMENT COMPLETE")
    print("="*80)
    print(f"\nTotal responses: {len(results_df)}")

    return results_df


async def main():
    parser = argparse.ArgumentParser(
        description="Run Baseline Experiment (no persona)"
    )
    parser.add_argument(
        '--models',
        nargs='+',
        default=['ollama:llama3'],
        help='Models to test (e.g., ollama:llama3 openai:gpt-4o-2024-08-06)'
    )

    DEFAULT_CLIMATE_QUESTIONS = [
        'happening', 'cause_recoded', 'sci_consensus', 'worry',
        'harm_personally', 'harm_US', 'harm_dev_countries', 'harm_future_gen',
        'harm_plants_animals', 'when_harm_US',
        'reg_CO2_pollutant', 'fund_research', 'reduce_tax',
        'priority', 'priority_cleanenergy', 'generate_renewable',
        'teach_gw', 'transition_economy',
        'discuss_GW', 'hear_GW_media'
    ]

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
        help='Number of times to ask each question per model (default: 100)'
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
        '--resume',
        help='Resume from existing CSV file'
    )
    parser.add_argument(
        '--data',
        default='data/climate_survey_results.csv',
        help='Path to survey data CSV (default: data/climate_survey_results.csv)'
    )
    parser.add_argument(
        '--instrument',
        default=None,
        help='Optional survey instrument CSV; by default questions come from config/questions.yaml'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=None,
        help='Override temperature for all models (default: use model config)'
    )
    parser.add_argument(
        '--top-p',
        type=float,
        default=None,
        help='Override top_p for all models (default: use model config)'
    )

    args = parser.parse_args()

    await run_baseline(
        models=args.models,
        questions=args.questions,
        samples_per_config=args.samples,
        results_dir=args.results_dir,
        ollama_host=args.ollama_host,
        resume_from=args.resume,
        data_path=args.data,
        instrument_path=args.instrument,
        temperature=args.temperature,
        top_p=args.top_p
    )


if __name__ == "__main__":
    asyncio.run(main())
