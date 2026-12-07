#!/usr/bin/env python3
"""
Full Persona Experiment
Runs survey replication with comprehensive persona including all demographic variables.
Uses all available survey respondents (no sampling).
"""

import asyncio
import argparse
from pathlib import Path
from .base import SurveyReplicator
from .llm_configs import LLMConfigManager
import pandas as pd
from datetime import datetime


async def run_full_persona(
    models: list,
    questions: list = None,
    wave: int = None,
    results_dir: str = "results",
    ollama_host: str = None,
    resume_from: str = None,
    data_path: str = "data/climate_survey_results.csv",
    instrument_path: str = None
):
    """
    Run full persona experiment with comprehensive_with_race template

    Args:
        models: List of model strings (e.g., ['ollama:llama3'])
        questions: List of questions (default: all climate questions)
        wave: Survey wave to use
        results_dir: Directory for results
        ollama_host: Ollama server host
        resume_from: Path to existing CSV file to resume from
        data_path: Path to survey data CSV
        instrument_path: Optional survey instrument CSV (default: use config/questions.yaml)
    """

    print("="*80)
    print("FULL PERSONA EXPERIMENT")
    print("="*80)
    print(f"\nModels: {models}")
    print(f"Questions: {len(questions)} climate opinion questions")
    print(f"Template: comprehensive_with_race")
    if wave:
        print(f"Wave filter: {wave}")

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

    # Get total respondent count
    filter_conditions = {'wave': [wave]} if wave else None
    if filter_conditions:
        filtered_data = replicator.survey_data[replicator.survey_data['wave'].isin([wave])]
        total_respondents = len(filtered_data)
    else:
        total_respondents = len(replicator.survey_data)

    print(f"Total respondents: {total_respondents}")
    print(f"Total queries: {total_respondents} respondents × {len(questions)} questions = {total_respondents * len(questions)}")

    # Create output filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = models[0].split(':')[1].replace('.', '_').replace('-', '_')
    output_name = f"full_persona_{model_name}_{timestamp}"

    # Run experiment with full persona template (use all data)
    results_df, csv_file = await replicator.run_experiment(
        llm_configs=llm_configs,
        persona_template="comprehensive_with_race",
        questions=questions,
        sample_size=total_respondents,  # Use all respondents
        filter_conditions=filter_conditions,
        resume_from=resume_from,
        output_name=output_name,
        include_sensitivity_columns=False
    )

    print("\n" + "="*80)
    print("FULL PERSONA EXPERIMENT COMPLETE")
    print("="*80)
    print(f"\nTotal responses: {len(results_df)}")
    print(f"Results saved to: {csv_file}")

    # Print summary statistics
    if 'match' in results_df.columns:
        match_rate = results_df['match'].mean()
        print(f"\nOverall match rate: {match_rate:.1%}")

        if 'question' in results_df.columns:
            print("\nMatch rate by question:")
            question_stats = results_df.groupby('question')['match'].mean().sort_values(ascending=False)
            for q, rate in question_stats.items():
                print(f"  {q}: {rate:.1%}")

    return results_df


async def main():
    parser = argparse.ArgumentParser(
        description="Run Full Persona Experiment (comprehensive_with_race template)"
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
        '--wave',
        type=int,
        default=31,
        help='Survey wave (default: 31)'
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

    args = parser.parse_args()

    await run_full_persona(
        models=args.models,
        questions=args.questions,
        wave=args.wave,
        results_dir=args.results_dir,
        ollama_host=args.ollama_host,
        resume_from=args.resume,
        data_path=args.data,
        instrument_path=args.instrument
    )


if __name__ == "__main__":
    asyncio.run(main())
