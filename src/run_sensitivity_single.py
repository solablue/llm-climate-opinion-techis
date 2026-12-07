#!/usr/bin/env python3
"""
Sensitivity Analysis: Single-Variable Tests
Runs all 7 single-variable tests in a single execution for efficiency.
"""

import asyncio
import argparse
from pathlib import Path
from .base import SurveyReplicator
from .llm_configs import LLMConfigManager
import pandas as pd
from datetime import datetime
from tqdm import tqdm

# Define the single-variable templates to test
SINGLE_VAR_TEMPLATES = [
    ('political', 'Political ideology + party'),
    ('gender', 'Gender'),
    ('income', 'Income level'),
    ('region', 'Geographic region'),
    ('race', 'Race/ethnicity'),
    ('education', 'Education level'),
    ('age', 'Age (control)')
]

async def run_sensitivity_single(
    models: list,
    sample_size: int = 100,
    questions: list = None,
    wave: int = None,
    results_dir: str = "results",
    ollama_host: str = None,
    resume_from: str = None,
    variables: list = None,
    random_seed: int = 42,
    data_path: str = "data/climate_survey_results.csv",
    instrument_path: str = None
):
    """
    Run single-variable sensitivity analysis tests

    Args:
        models: List of model strings (e.g., ['ollama:llama3'])
        sample_size: Number of samples per variable test
        questions: List of questions (default: all climate questions)
        wave: Survey wave to use
        results_dir: Directory for results
        ollama_host: Ollama server host
        resume_from: Path to existing CSV file to resume from
        variables: List of specific variables to test (default: all)
        random_seed: Random seed for reproducibility (default: 42)
        data_path: Path to survey data CSV
        instrument_path: Optional survey instrument CSV (default: use config/questions.yaml)
    """

    # Filter templates if specific variables requested
    if variables:
        templates_to_test = [(name, desc) for name, desc in SINGLE_VAR_TEMPLATES if name in variables]
        print(f"\nTesting subset: {variables}")
    else:
        templates_to_test = SINGLE_VAR_TEMPLATES

    print("="*80)
    print("SENSITIVITY ANALYSIS - SINGLE-VARIABLE TESTS")
    print("="*80)
    print(f"\nModels: {models}")
    print(f"Sample size per variable: {sample_size}")
    print(f"Questions: {len(questions)} climate opinion questions")
    print(f"Total runs: {len(templates_to_test)}")
    print(f"Total queries: {len(templates_to_test)} variables × {sample_size} samples × {len(questions)} questions = {len(templates_to_test) * sample_size * len(questions)}")

    # Check for resume
    completed_variables = set()
    if resume_from and Path(resume_from).exists():
        print(f"\nResuming from existing file: {resume_from}")
        existing_df = pd.read_csv(resume_from)
        if 'sensitivity_variable' in existing_df.columns:
            completed_variables = set(existing_df['sensitivity_variable'].unique())
            print(f"Found completed variables: {sorted(completed_variables)}")
            print(f"Progress: {len(completed_variables)}/{len(SINGLE_VAR_TEMPLATES)} variables completed")
        else:
            print("Warning: No 'sensitivity_variable' column found in resume file")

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

    # Setup from instrument
    if instrument_path:
        replicator.setup_from_instrument(instrument_path)

    # Collect all results
    all_results = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Extract model name for filename (sanitize for filesystem)
    model_name = models[0].split(':')[1].replace('.', '_').replace('-', '_')

    # Create default resume file if not specified
    if not resume_from:
        resume_from = str(Path(results_dir) / f"sensitivity_single_{model_name}_progress_seed_{random_seed}_{timestamp}.csv")
        print(f"Progress will be auto-saved to: {resume_from}")

    # Load existing results if resuming
    if resume_from and Path(resume_from).exists():
        existing_df = pd.read_csv(resume_from)
        all_results = existing_df.to_dict('records')
    else:
        print(f"Starting new experiment (progress auto-save enabled)")

    # Run each single-variable test
    for idx, (template_name, description) in enumerate(templates_to_test, 1):
        template = f"sensitivity_{template_name}"

        # Skip if already completed
        if template_name in completed_variables:
            print(f"\n[{idx}/{len(templates_to_test)}] Skipping: {description.upper()} (already completed)")
            continue

        print(f"\n[{idx}/{len(templates_to_test)}] Testing: {description.upper()}")
        print(f"Template: {template}")
        print("-" * 80)

        try:
            # Run experiment for this variable
            results_df, csv_file = await replicator.run_experiment(
                llm_configs=llm_configs,
                persona_template=template,
                questions=questions,
                sample_size=sample_size,
                filter_conditions={'wave': [wave]} if wave else None,
                output_name=f"sensitivity_single_{template_name}",
                random_seed=random_seed
            )

            # Convert DataFrame back to list of dicts
            results = results_df.to_dict('records')

            # Add metadata
            for result in results:
                result['sensitivity_phase'] = 'single_variable'
                result['sensitivity_variable'] = template_name
                result['sensitivity_description'] = description

            all_results.extend(results)

            # Save progress after each variable (always enabled now)
            progress_df = pd.DataFrame(all_results)
            progress_df.to_csv(resume_from, index=False)
            print(f"✓ Completed {template_name}: {len(results)} responses")
            print(f"  Progress saved to: {resume_from}")

        except Exception as e:
            print(f"✗ Error testing {template_name}: {e}")
            # Save progress even on error (always enabled now)
            if all_results:
                progress_df = pd.DataFrame(all_results)
                progress_df.to_csv(resume_from, index=False)
                print(f"  Progress saved to {resume_from}")
            continue

    # Save combined results
    if all_results:
        combined_df = pd.DataFrame(all_results)

        # Generate summary file with model name and seed in filename
        summary_file = Path(results_dir) / f"sensitivity_single_ALL_VARIABLES_{model_name}_{timestamp}_seed_{random_seed}.csv"
        combined_df.to_csv(summary_file, index=False)

        print("\n" + "="*80)
        print("SINGLE-VARIABLE TESTS COMPLETE - SUMMARY")
        print("="*80)
        print(f"\nTotal responses collected: {len(all_results)}")
        print(f"Variables tested: {len(SINGLE_VAR_TEMPLATES)}")
        print(f"\nCombined results saved to:\n  {summary_file}")

        # Print summary statistics
        print("\n" + "-"*80)
        print("RESULTS BY VARIABLE:")
        print("-"*80)

        summary_stats = combined_df.groupby('sensitivity_variable').agg({
            'match': 'mean',
            'case_id': 'count'
        }).round(3)
        summary_stats.columns = ['Match Rate', 'N Responses']
        print(summary_stats.to_string())

        # Save individual variable files for detailed analysis
        print("\n" + "-"*80)
        print("INDIVIDUAL VARIABLE FILES:")
        print("-"*80)

        for template_name, description in SINGLE_VAR_TEMPLATES:
            var_df = combined_df[combined_df['sensitivity_variable'] == template_name]
            if len(var_df) > 0:
                var_file = Path(results_dir) / f"sensitivity_single_{template_name}_{model_name}_{timestamp}_seed_{random_seed}.csv"
                var_df.to_csv(var_file, index=False)
                print(f"  {template_name:12s}: {var_file} ({len(var_df)} responses)")

        print("\n" + "="*80)
        print("Next Steps:")
        print("="*80)
        print("1. Analyze which variables have the strongest effect (highest match rate change)")
        print("2. Identify weak vs strong variables for interaction tests")
        print("3. Run saturation analysis: python -m src.run_sensitivity_saturation")
        print("\n")

        return combined_df

    else:
        print("\n✗ No results collected")
        return None


async def main():
    parser = argparse.ArgumentParser(
        description="Run Single-Variable Sensitivity Analysis Tests"
    )
    parser.add_argument(
        '--models',
        nargs='+',
        default=['ollama:llama3'],
        help='Models to test (e.g., ollama:llama3 openai:gpt-4o)'
    )
    parser.add_argument(
        '--sample-size',
        type=int,
        default=100,
        help='Number of samples per variable test (default: 100)'
    )
    # Default to core climate opinion questions (exclude demographic questions)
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
        help='Questions to test (default: 20 core climate opinion questions, excludes demographics)'
    )
    parser.add_argument(
        '--wave',
        type=int,
        default=31,
        help='Survey wave to use (default: 31)'
    )
    parser.add_argument(
        '--results-dir',
        default='results',
        help='Directory for results (default: results)'
    )
    parser.add_argument(
        '--ollama-host',
        help='Ollama server host (e.g., sg019:11434)'
    )
    parser.add_argument(
        '--resume',
        help='Resume from existing CSV file (e.g., results/sensitivity_single_progress.csv)'
    )
    parser.add_argument(
        '--variables',
        nargs='+',
        choices=['political', 'gender', 'income', 'region', 'race', 'education', 'age'],
        help='Specific variables to test (default: all). Example: --variables political gender region'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for sample selection (default: 42). Use different seeds for multiple iterations.'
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

    await run_sensitivity_single(
        models=args.models,
        sample_size=args.sample_size,
        questions=args.questions,
        wave=args.wave,
        results_dir=args.results_dir,
        ollama_host=args.ollama_host,
        resume_from=args.resume,
        variables=args.variables,
        random_seed=args.seed,
        data_path=args.data,
        instrument_path=args.instrument
    )


if __name__ == "__main__":
    asyncio.run(main())
