#!/usr/bin/env python3
"""
Sensitivity Analysis: Saturation/Ablation Test
Tests performance as variables are progressively removed from full persona.
Strategy: Drop strongest variables first to detect saturation/necessity.
"""

import asyncio
import argparse
from pathlib import Path
from .base import SurveyReplicator
from .llm_configs import LLMConfigManager
import pandas as pd
from datetime import datetime
import numpy as np

# Define ablation sequence: drop strongest first
# Based on phase2 results: political > region > education > race > gender > income > age
ABLATION_SEQUENCE = [
    {
        'n_vars': 7,
        'name': 'full_persona',
        'template': 'comprehensive_with_race',
        'description': 'All 7 variables',
        'variables_included': ['political', 'region', 'education', 'race', 'gender', 'income', 'age'],
        'use_existing': True,  # Reuse existing persona file
        'existing_file': None  # Will be set via command line argument
    },
    {
        'n_vars': 6,
        'name': 'all_except_political',
        'template': 'saturation_6vars_no_political',
        'description': 'All except political (ideology + party)',
        'variables_included': ['region', 'education', 'race', 'gender', 'income', 'age'],
        'use_existing': False
    },
    {
        'n_vars': 5,
        'name': 'all_except_political_region',
        'template': 'saturation_5vars',
        'description': 'All except political and region',
        'variables_included': ['education', 'race', 'gender', 'income', 'age'],
        'use_existing': False
    },
    {
        'n_vars': 4,
        'name': 'all_except_political_region_education',
        'template': 'saturation_4vars',
        'description': 'All except political, region, and education',
        'variables_included': ['race', 'gender', 'income', 'age'],
        'use_existing': False
    },
    {
        'n_vars': 3,
        'name': 'all_except_political_region_education_race',
        'template': 'saturation_3vars',
        'description': 'All except political, region, education, and race',
        'variables_included': ['gender', 'income', 'age'],
        'use_existing': False
    },
    {
        'n_vars': 2,
        'name': 'gender_income',
        'template': 'saturation_2vars',
        'description': 'Only gender and income',
        'variables_included': ['gender', 'income'],
        'use_existing': False
    }
    # Note: 1-variable conditions already exist from phase2 sensitivity runs
]


async def run_saturation_analysis(
    models: list,
    sample_size: int = 100,
    questions: list = None,
    wave: int = None,
    results_dir: str = "results",
    ollama_host: str = None,
    random_seed: int = 42,
    phase2_files: list = None,
    resume_from: str = None,
    existing_file: str = None,
    data_path: str = "data/climate_survey_results.csv",
    instrument_path: str = None
):
    """
    Run saturation/ablation analysis

    Args:
        models: List of model strings (e.g., ['ollama:llama3'])
        sample_size: Number of samples (default: 100)
        questions: List of questions
        wave: Survey wave
        results_dir: Output directory
        ollama_host: Ollama host
        random_seed: Random seed for reproducibility
        phase2_files: List of phase2 sensitivity CSV files (for extracting case_ids)
        resume_from: Resume file path
        existing_file: Path to existing full persona CSV file to use for n_vars=7
        data_path: Path to survey data CSV
        instrument_path: Optional survey instrument CSV (default: use config/questions.yaml)
    """

    print("="*80)
    print("SENSITIVITY ANALYSIS - SATURATION/ABLATION TEST")
    print("="*80)
    print(f"\nStrategy: Drop strongest variables first (political -> region -> ... -> age)")
    print(f"Models: {models}")
    print(f"Sample size: {sample_size}")
    print(f"Random seed: {random_seed}")
    print(f"Questions: {len(questions)} climate opinion questions")
    if existing_file:
        print(f"Existing file (n_vars=7): {existing_file}")

    # Set the existing file in ABLATION_SEQUENCE
    if existing_file:
        ABLATION_SEQUENCE[0]['existing_file'] = existing_file

    # Initialize managers
    llm_manager = LLMConfigManager()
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

    # Register custom templates for ablation conditions
    print("\n" + "="*80)
    print("REGISTERING CUSTOM TEMPLATES")
    print("="*80)

    replicator.persona_generator.templates.update({
        # 6 vars: no political
        'saturation_6vars_no_political':
            "You are a {{ age }} year old {{ race }} {{ gender }}{{ education }}{{ income }}. "
            "You live in {{ region }}. You are {{ religion }}.",

        # 5 vars: no political, no region
        'saturation_5vars':
            "You are a {{ age }} year old {{ race }} {{ gender }}{{ education }}{{ income }}. "
            "You are {{ religion }}.",

        # 4 vars: no political, no region, no education
        'saturation_4vars':
            "You are a {{ age }} year old {{ race }} {{ gender }}{{ income }}. "
            "You are {{ religion }}.",

        # 3 vars: no political, no region, no education, no race
        'saturation_3vars':
            "You are a {{ age }} year old {{ gender }}{{ income }}. "
            "You are {{ religion }}.",

        # 2 vars: only gender and income
        'saturation_2vars':
            "You are {{ gender }}{{ income }}."
    })

    print("Custom templates registered")

    # Get case_ids from phase2 if provided
    sampled_case_ids = None
    if phase2_files and len(phase2_files) > 0:
        print("\n" + "="*80)
        print("EXTRACTING CASE IDS FROM PHASE2")
        print("="*80)

        # Load first phase2 file to get case_ids
        phase2_df = pd.read_csv(phase2_files[0])
        phase2_case_ids = set(phase2_df['case_id'].unique())
        print(f"Extracted {len(phase2_case_ids)} unique case_ids from phase2")
        print(f"  From file: {phase2_files[0]}")

        # Load full_persona to check which case_ids exist
        if existing_file:
            full_persona_path = Path(existing_file)
        else:
            # Default fallback (shouldn't happen if existing_file is provided)
            full_persona_path = Path("results_llama/llama3_persona.csv")

        if full_persona_path.exists():
            full_persona_df = pd.read_csv(full_persona_path)
            full_persona_case_ids = set(full_persona_df['case_id'].unique())

            # Find matching case_ids
            matching_case_ids = phase2_case_ids & full_persona_case_ids
            missing_case_ids = phase2_case_ids - full_persona_case_ids

            if len(missing_case_ids) > 0:
                print(f"\nWARNING: {len(missing_case_ids)} case_ids from phase2 NOT in full_persona:")
                print(f"  Missing: {sorted(list(missing_case_ids))}")
                print(f"  Using only {len(matching_case_ids)} matching case_ids")
                sampled_case_ids = list(matching_case_ids)
            else:
                print(f"All {len(phase2_case_ids)} case_ids are in full_persona")
                sampled_case_ids = list(phase2_case_ids)
        else:
            # Full persona doesn't exist yet, use all phase2 case_ids
            print(f"  (Full persona file not found - will use all phase2 case_ids)")
            sampled_case_ids = list(phase2_case_ids)

    # Collect all results
    all_results = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Extract model name for filename (sanitize for filesystem)
    model_name = models[0].split(':')[1].replace('.', '_').replace('-', '_')

    # Create resume file if not specified
    if not resume_from:
        resume_from = str(Path(results_dir) / f"sensitivity_saturation_{model_name}_seed{random_seed}_{timestamp}.csv")
        print(f"\nProgress will be auto-saved to: {resume_from}")

    # Load existing results if resuming
    completed_conditions = set()
    if resume_from and Path(resume_from).exists():
        existing_df = pd.read_csv(resume_from)
        all_results = existing_df.to_dict('records')
        if 'saturation_name' in existing_df.columns:
            completed_conditions = set(existing_df['saturation_name'].unique())
            print(f"\nResuming: {len(completed_conditions)} conditions already completed")

    print("\n" + "="*80)
    print("RUNNING ABLATION TESTS")
    print("="*80)

    # Run each ablation step
    for idx, condition in enumerate(ABLATION_SEQUENCE, 1):
        n_vars = condition['n_vars']
        name = condition['name']
        template = condition['template']
        description = condition['description']
        use_existing = condition.get('use_existing', False)

        # Skip if already completed
        if name in completed_conditions:
            print(f"\n[{idx}/{len(ABLATION_SEQUENCE)}] Skipping: {description} (already completed)")
            continue

        print(f"\n[{idx}/{len(ABLATION_SEQUENCE)}] Testing: {description}")
        print(f"  Name: {name}")
        print(f"  Variables: {', '.join(condition['variables_included'])}")
        print("-" * 80)

        try:
            if use_existing:
                # Load existing full_persona data and filter to matching case_ids
                print(f"  Loading existing data: {condition['existing_file']}")
                full_persona_df = pd.read_csv(condition['existing_file'])

                if sampled_case_ids is not None:
                    # Filter to matching case_ids
                    results_df = full_persona_df[full_persona_df['case_id'].isin(sampled_case_ids)].copy()
                    print(f"  Filtered to {len(results_df)} rows matching phase2 case_ids")
                else:
                    # Use random sample with seed
                    np.random.seed(random_seed)
                    sample_indices = np.random.choice(len(full_persona_df),
                                                    size=min(sample_size, len(full_persona_df)),
                                                    replace=False)
                    results_df = full_persona_df.iloc[sample_indices].copy()
                    print(f"  Random sample of {len(results_df)} rows (seed={random_seed})")

                # Convert to list of dicts
                results = results_df.to_dict('records')

            else:
                # Run new experiment with random seed
                print(f"  Running new experiment with template: {template}")
                print(f"  Using random seed: {random_seed}")

                # Define saturation metadata to include in each result
                saturation_metadata = {
                    'saturation_n_vars': n_vars,
                    'saturation_name': name,
                    'saturation_description': description,
                    'saturation_variables': ','.join(condition['variables_included']),
                    'saturation_seed': random_seed
                }
                saturation_columns = list(saturation_metadata.keys())

                results_df, csv_file = await replicator.run_experiment(
                    llm_configs=llm_configs,
                    persona_template=template,
                    questions=questions,
                    sample_size=sample_size,
                    filter_conditions={'wave': [wave]} if wave else None,
                    output_name=f"saturation_{name}_seed{random_seed}",
                    random_seed=random_seed,
                    include_sensitivity_columns=False,
                    extra_columns=saturation_columns,
                    extra_metadata=saturation_metadata
                )

                # Convert to list of dicts
                results = results_df.to_dict('records')

            # Add saturation metadata to each result
            for result in results:
                result['saturation_n_vars'] = n_vars
                result['saturation_name'] = name
                result['saturation_description'] = description
                result['saturation_variables'] = ','.join(condition['variables_included'])
                result['saturation_seed'] = random_seed

            all_results.extend(results)

            # Save progress - select only needed columns to avoid sensitivity columns
            progress_df = pd.DataFrame(all_results)

            # Define columns to keep (exclude sensitivity_* columns)
            cols_to_keep = [col for col in progress_df.columns if not col.startswith('sensitivity_')]
            progress_df = progress_df[cols_to_keep]

            progress_df.to_csv(resume_from, index=False)
            print(f"Completed {name}: {len(results)} responses")
            print(f"  Progress saved to: {resume_from}")

        except Exception as e:
            print(f"Error testing {name}: {e}")
            import traceback
            traceback.print_exc()
            # Save progress even on error
            if all_results:
                progress_df = pd.DataFrame(all_results)
                cols_to_keep = [col for col in progress_df.columns if not col.startswith('sensitivity_')]
                progress_df = progress_df[cols_to_keep]
                progress_df.to_csv(resume_from, index=False)
                print(f"  Progress saved to {resume_from}")
            continue

    # Save final combined results
    if all_results:
        combined_df = pd.DataFrame(all_results)

        # Exclude sensitivity columns from final output
        cols_to_keep = [col for col in combined_df.columns if not col.startswith('sensitivity_')]
        combined_df = combined_df[cols_to_keep]

        summary_file = Path(results_dir) / f"sensitivity_saturation_{model_name}_seed{random_seed}_{timestamp}_results.csv"
        combined_df.to_csv(summary_file, index=False)

        print("\n" + "="*80)
        print("SATURATION ANALYSIS COMPLETE")
        print("="*80)
        print(f"\nTotal responses collected: {len(all_results)}")
        print(f"Conditions tested: {len(ABLATION_SEQUENCE)}")
        print(f"\nCombined results saved to:\n  {summary_file}")

        # Print summary statistics
        print("\n" + "-"*80)
        print("RESULTS BY NUMBER OF VARIABLES:")
        print("-"*80)

        if 'match' in combined_df.columns and 'saturation_n_vars' in combined_df.columns:
            summary_stats = combined_df.groupby(['saturation_n_vars', 'saturation_name']).agg({
                'match': 'mean',
                'case_id': 'count'
            }).round(3)
            summary_stats.columns = ['Match Rate', 'N Responses']
            print(summary_stats.to_string())

        print("\n" + "="*80)
        print("Next Steps:")
        print("="*80)
        print("1. Add phase2 single-variable results (n_vars=1) to complete the saturation curve")
        print("2. Combine with phase2 files for different seeds (42-46)")
        print("3. Update sensitivity_analysis.Rmd to visualize saturation curve")
        print("\n")

        return combined_df

    else:
        print("\nNo results collected")
        return None


async def main():
    parser = argparse.ArgumentParser(
        description="Run Sensitivity Saturation/Ablation Analysis"
    )
    parser.add_argument(
        '--models',
        nargs='+',
        default=['ollama:llama3'],
        help='Models to test (e.g., ollama:llama3)'
    )
    parser.add_argument(
        '--sample-size',
        type=int,
        default=100,
        help='Number of samples (default: 100)'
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
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    parser.add_argument(
        '--phase2-files',
        nargs='+',
        help='Phase2 sensitivity CSV files to extract case_ids from (e.g., results/sensitivity_phase2_ALL_VARIABLES_..._seed_42.csv)'
    )
    parser.add_argument(
        '--resume',
        help='Resume from existing CSV file'
    )
    parser.add_argument(
        '--existing-file',
        help='Path to existing full persona CSV file to use for n_vars=7 (e.g., results_llama/llama3_persona.csv)'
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

    await run_saturation_analysis(
        models=args.models,
        sample_size=args.sample_size,
        questions=args.questions,
        wave=args.wave,
        results_dir=args.results_dir,
        ollama_host=args.ollama_host,
        random_seed=args.seed,
        phase2_files=args.phase2_files,
        resume_from=args.resume,
        existing_file=args.existing_file,
        data_path=args.data,
        instrument_path=args.instrument
    )


if __name__ == "__main__":
    asyncio.run(main())
