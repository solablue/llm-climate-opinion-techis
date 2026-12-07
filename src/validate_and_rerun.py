#!/usr/bin/env python3
"""
Validation and Re-run Script for Missing/Failed Responses

This script validates your existing data collection results and re-runs
any missing or failed responses (where llm_response_numeric is NaN).

Usage:
    # Validate results only
    python validate_and_rerun.py --validate results/your_results.csv

    # Validate and re-run missing responses
    python validate_and_rerun.py --rerun results/your_results.csv

    # Validate and re-run with custom retry limit
    python validate_and_rerun.py --rerun results/your_results.csv --max-retries 5
"""

import pandas as pd
import asyncio
import argparse
from pathlib import Path
from tqdm import tqdm
import logging
from .base import SurveyReplicator, OllamaProvider
from .llm_configs import LLMConfigManager, LLMProvider, LLMConfig

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def validate_results(csv_file: str):
    """Validate results and identify missing/failed responses"""
    print(f"\n=== VALIDATING RESULTS: {csv_file} ===")

    if not Path(csv_file).exists():
        print(f"ERROR: File not found: {csv_file}")
        return None

    df = pd.read_csv(csv_file)

    if len(df) == 0:
        print("ERROR: CSV file is empty")
        return None

    # Check for missing numeric responses
    missing_responses = df[df['llm_response_numeric'].isna()]
    valid_responses = df[df['llm_response_numeric'].notna()]

    # Calculate statistics
    total_count = len(df)
    valid_count = len(valid_responses)
    missing_count = len(missing_responses)
    success_rate = (valid_count / total_count * 100) if total_count > 0 else 0

    print(f"\nTotal responses: {total_count}")
    print(f"Valid responses: {valid_count} ({success_rate:.1f}%)")
    print(f"Missing/failed responses: {missing_count} ({100-success_rate:.1f}%)")

    if missing_count > 0:
        print(f"\n=== MISSING RESPONSES BREAKDOWN ===")

        # By question
        print("\nBy question:")
        missing_by_question = missing_responses.groupby('question').size().sort_values(ascending=False)
        for question, count in missing_by_question.items():
            print(f"  {question}: {count} missing")

        # By model
        if 'llm_model' in missing_responses.columns:
            print("\nBy model:")
            missing_by_model = missing_responses.groupby('llm_model').size().sort_values(ascending=False)
            for model, count in missing_by_model.items():
                print(f"  {model}: {count} missing")

        # By temperature
        if 'temperature' in missing_responses.columns:
            print("\nBy temperature:")
            missing_by_temp = missing_responses.groupby('temperature').size().sort_values(ascending=False)
            for temp, count in missing_by_temp.items():
                print(f"  {temp}: {count} missing")

    # Determine if this is a baseline or persona experiment
    is_baseline = False
    if 'persona_template' in df.columns and len(df) > 0:
        is_baseline = 'BASELINE' in str(df['persona_template'].iloc[0])

    validation_result = {
        'csv_file': csv_file,
        'df': df,
        'total_count': total_count,
        'valid_count': valid_count,
        'missing_count': missing_count,
        'success_rate': success_rate,
        'missing_responses': missing_responses,
        'is_baseline': is_baseline
    }

    return validation_result


async def rerun_missing_baseline(replicator: SurveyReplicator, llm_manager: LLMConfigManager,
                                  csv_file: str, max_retries: int = 3, ollama_host: str = None):
    """Re-run missing/failed responses for baseline experiments"""
    print(f"\n=== RE-RUNNING MISSING BASELINE RESPONSES ===")
    print("Note: This function is automatically resumable.")
    print("If interrupted, re-run the same command to continue.")

    # First validate to get missing responses
    validation = validate_results(csv_file)
    if not validation or validation['missing_count'] == 0:
        print("✓ No missing responses to re-run!")
        print("All responses have valid numeric values.")
        return pd.read_csv(csv_file)

    if not validation['is_baseline']:
        print("ERROR: This file doesn't appear to be a baseline experiment")
        print("The persona_template column should contain 'BASELINE'")
        response = input("Do you want to continue anyway? (yes/no): ")
        if response.lower() != 'yes':
            return pd.read_csv(csv_file)

    missing_responses = validation['missing_responses']
    print(f"\nFound {len(missing_responses)} missing responses to re-run")
    print(f"(Auto-resume enabled: Already-fixed responses will be skipped automatically)")

    # Prepare retry tasks
    retry_tasks = []

    for idx, row in missing_responses.iterrows():
        retry_tasks.append({
            'case_id': row['case_id'],
            'llm_provider': row['llm_provider'],
            'llm_model': row['llm_model'],
            'temperature': row['temperature'],
            'max_tokens': row['max_tokens'],
            'question_id': row['question'],
        })

    print(f"\nPrepared {len(retry_tasks)} tasks for re-run")
    print("Starting re-run with exponential backoff retry logic...")

    # Create progress bar
    pbar = tqdm(total=len(retry_tasks), desc="Re-running", unit="query")

    # Semaphore for rate limiting
    semaphore = asyncio.Semaphore(3)

    async def retry_single_query(task):
        async with semaphore:
            question_config = replicator.question_manager.get_question(task['question_id'])

            # Recreate baseline prompt
            baseline_prompt = f"""{question_config["question"]}

Please choose from these options:
{chr(10).join([f"{k}. {v}" for k, v in question_config["options"].items()])}

IMPORTANT: Respond with ONLY the number ({', '.join(question_config["options"].keys())}) that best matches your view. Do not provide explanations or additional text."""

            # Create LLM config using llm_manager to get API key
            config = llm_manager.create_custom_config(
                provider=task['llm_provider'],
                model=task['llm_model'],
                temperature=task['temperature'],
                max_tokens=task['max_tokens'],
                ollama_host=ollama_host
            )
            provider = replicator._get_provider(config)

            # Retry with exponential backoff
            for attempt in range(max_retries):
                try:
                    # Query LLM
                    if isinstance(provider, OllamaProvider):
                        llm_response = await provider.query(baseline_prompt, config, ollama_host)
                    else:
                        llm_response = await provider.query(baseline_prompt, config)

                    llm_numeric = replicator.extract_response_number(llm_response, question_config)

                    # If we got a valid response, break
                    if llm_numeric is not None:
                        pbar.update(1)
                        pbar.set_postfix({'Success': f"Attempt {attempt+1}"})

                        return {
                            'case_id': task['case_id'],
                            'llm_response_raw': llm_response,
                            'llm_response_numeric': llm_numeric,
                        }

                    # If response was invalid, retry with backoff
                    if attempt < max_retries - 1:
                        wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                        await asyncio.sleep(wait_time)

                except Exception as e:
                    logger.error(f"Retry attempt {attempt+1} failed for {task['case_id']}: {e}")
                    if attempt < max_retries - 1:
                        wait_time = 2 ** attempt
                        await asyncio.sleep(wait_time)

            # All retries failed
            pbar.update(1)
            pbar.set_postfix({'Failed': task['case_id']})
            return None

    # Run all retry tasks
    retry_results = await asyncio.gather(*[retry_single_query(task) for task in retry_tasks],
                                         return_exceptions=True)
    pbar.close()

    # Process results
    successful_retries = []
    failed_retries = []

    for result in retry_results:
        if isinstance(result, Exception):
            logger.error(f"Retry failed with exception: {result}")
            failed_retries.append(result)
        elif result is not None:
            successful_retries.append(result)
        else:
            failed_retries.append(result)

    print(f"\n=== RE-RUN RESULTS ===")
    print(f"Successful: {len(successful_retries)}")
    print(f"Failed: {len(failed_retries)}")

    if len(successful_retries) > 0:
        # Load original CSV
        df_original = pd.read_csv(csv_file)

        # Update the rows with successful retries
        for success in successful_retries:
            # Find the row by case_id
            mask = df_original['case_id'] == success['case_id']
            if mask.any():
                # Update the row
                df_original.loc[mask, 'llm_response_raw'] = success['llm_response_raw']
                df_original.loc[mask, 'llm_response_numeric'] = success['llm_response_numeric']

        # Save updated CSV
        df_original.to_csv(csv_file, index=False)
        print(f"\nUpdated CSV saved to: {csv_file}")

        # Create a backup of the original (if it doesn't exist)
        backup_file = csv_file.replace('.csv', '_backup_before_rerun.csv')
        if not Path(backup_file).exists():
            validation['df'].to_csv(backup_file, index=False)
            print(f"Original backup saved to: {backup_file}")

        return df_original
    else:
        print("\nNo successful retries, CSV unchanged")
        return pd.read_csv(csv_file)


async def rerun_missing_persona(replicator: SurveyReplicator, llm_manager: LLMConfigManager,
                                csv_file: str, max_retries: int = 3, ollama_host: str = None):
    """Re-run missing/failed responses for persona-based experiments"""
    print(f"\n=== RE-RUNNING MISSING PERSONA RESPONSES ===")
    print("Note: This function is automatically resumable.")
    print("If interrupted, re-run the same command to continue.")

    # First validate to get missing responses
    validation = validate_results(csv_file)
    if not validation or validation['missing_count'] == 0:
        print("✓ No missing responses to re-run!")
        print("All responses have valid numeric values.")
        return pd.read_csv(csv_file)

    if validation['is_baseline']:
        print("ERROR: This file appears to be a baseline experiment")
        print("The persona_template column contains 'BASELINE'")
        response = input("Do you want to continue anyway? (yes/no): ")
        if response.lower() != 'yes':
            return pd.read_csv(csv_file)

    missing_responses = validation['missing_responses']
    print(f"\nFound {len(missing_responses)} missing responses to re-run")
    print(f"(Auto-resume enabled: Already-fixed responses will be skipped automatically)")

    # Prepare retry tasks
    retry_tasks = []

    for idx, row in missing_responses.iterrows():
        retry_tasks.append({
            'case_id': row['case_id'],
            'llm_provider': row['llm_provider'],
            'llm_model': row['llm_model'],
            'temperature': row['temperature'],
            'max_tokens': row['max_tokens'],
            'question_id': row['question'],
            'persona': row['persona'],
            'persona_template': row['persona_template'],
            'human_response': row.get('human_response')
        })

    print(f"\nPrepared {len(retry_tasks)} tasks for re-run")
    print("Starting re-run with exponential backoff retry logic...")

    # Create progress bar
    pbar = tqdm(total=len(retry_tasks), desc="Re-running", unit="query")

    # Semaphore for rate limiting
    semaphore = asyncio.Semaphore(3)

    async def retry_single_query(task):
        async with semaphore:
            question_config = replicator.question_manager.get_question(task['question_id'])

            # Recreate prompt with persona
            prompt = replicator.question_manager.create_question_prompt(
                task['persona'],
                task['question_id'],
                baseline_mode=False
            )

            # Create LLM config using llm_manager to get API key
            config = llm_manager.create_custom_config(
                provider=task['llm_provider'],
                model=task['llm_model'],
                temperature=task['temperature'],
                max_tokens=task['max_tokens'],
                ollama_host=ollama_host
            )
            provider = replicator._get_provider(config)

            # Retry with exponential backoff
            for attempt in range(max_retries):
                try:
                    # Query LLM
                    if isinstance(provider, OllamaProvider):
                        llm_response = await provider.query(prompt, config, ollama_host)
                    else:
                        llm_response = await provider.query(prompt, config)

                    llm_numeric = replicator.extract_response_number(llm_response, question_config)

                    # If we got a valid response, break
                    if llm_numeric is not None:
                        # Calculate match with human response
                        human_response = task['human_response']
                        match_result = None
                        if pd.notna(human_response):
                            try:
                                human_response_numeric = int(human_response)
                                match_result = llm_numeric == human_response_numeric
                            except (ValueError, TypeError):
                                match_result = None

                        pbar.update(1)
                        pbar.set_postfix({'Success': f"Attempt {attempt+1}"})

                        return {
                            'case_id': task['case_id'],
                            'llm_response_raw': llm_response,
                            'llm_response_numeric': llm_numeric,
                            'match': match_result
                        }

                    # If response was invalid, retry with backoff
                    if attempt < max_retries - 1:
                        wait_time = 2 ** attempt
                        await asyncio.sleep(wait_time)

                except Exception as e:
                    logger.error(f"Retry attempt {attempt+1} failed for {task['case_id']}: {e}")
                    if attempt < max_retries - 1:
                        wait_time = 2 ** attempt
                        await asyncio.sleep(wait_time)

            # All retries failed
            pbar.update(1)
            pbar.set_postfix({'Failed': task['case_id']})
            return None

    # Run all retry tasks
    retry_results = await asyncio.gather(*[retry_single_query(task) for task in retry_tasks],
                                         return_exceptions=True)
    pbar.close()

    # Process results
    successful_retries = []
    failed_retries = []

    for result in retry_results:
        if isinstance(result, Exception):
            logger.error(f"Retry failed with exception: {result}")
            failed_retries.append(result)
        elif result is not None:
            successful_retries.append(result)
        else:
            failed_retries.append(result)

    print(f"\n=== RE-RUN RESULTS ===")
    print(f"Successful: {len(successful_retries)}")
    print(f"Failed: {len(failed_retries)}")

    if len(successful_retries) > 0:
        # Load original CSV
        df_original = pd.read_csv(csv_file)

        # Update the rows with successful retries
        for success in successful_retries:
            # Find the row by case_id
            mask = df_original['case_id'] == success['case_id']
            if mask.any():
                # Update the row
                df_original.loc[mask, 'llm_response_raw'] = success['llm_response_raw']
                df_original.loc[mask, 'llm_response_numeric'] = success['llm_response_numeric']
                if success['match'] is not None:
                    df_original.loc[mask, 'match'] = success['match']

        # Save updated CSV
        df_original.to_csv(csv_file, index=False)
        print(f"\nUpdated CSV saved to: {csv_file}")

        # Create a backup of the original (if it doesn't exist)
        backup_file = csv_file.replace('.csv', '_backup_before_rerun.csv')
        if not Path(backup_file).exists():
            validation['df'].to_csv(backup_file, index=False)
            print(f"Original backup saved to: {backup_file}")

        return df_original
    else:
        print("\nNo successful retries, CSV unchanged")
        return pd.read_csv(csv_file)


async def main():
    parser = argparse.ArgumentParser(
        description='Validate and re-run missing/failed responses',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Validate only
  python validate_and_rerun.py --validate results/my_results.csv

  # Re-run missing responses
  python validate_and_rerun.py --rerun results/my_results.csv

  # Re-run with custom retry limit
  python validate_and_rerun.py --rerun results/my_results.csv --max-retries 5

  # Use custom Ollama host
  python validate_and_rerun.py --rerun results/my_results.csv --ollama-host http://sg019:11434
        """
    )

    parser.add_argument('--validate', type=str, help='Path to CSV file to validate')
    parser.add_argument('--rerun', type=str, help='Path to CSV file to re-run missing responses')
    parser.add_argument('--max-retries', type=int, default=3,
                       help='Maximum retry attempts per failed response (default: 3)')
    parser.add_argument('--data', default='data/climate_survey_results.csv',
                       help='Path to survey data CSV file')
    parser.add_argument('--instrument', default=None,
                       help='Optional survey instrument CSV; by default questions come from config/questions.yaml')
    parser.add_argument('--ollama-host', type=str, default=None,
                       help='Ollama API host (e.g., http://sg019:11434)')

    args = parser.parse_args()

    # Validate mode
    if args.validate:
        validation = validate_results(args.validate)
        if validation:
            print("\n✓ Validation complete")
            if validation['missing_count'] > 0:
                print(f"\nTo re-run missing responses, use:")
                print(f"  python validate_and_rerun.py --rerun {args.validate}")
        return

    # Re-run mode
    if args.rerun:
        # Initialize LLM configuration manager
        llm_manager = LLMConfigManager("api_keys.yaml")

        # Override Ollama host if specified
        ollama_host_formatted = None
        if args.ollama_host:
            ollama_host = args.ollama_host
            if not ollama_host.startswith('http://') and not ollama_host.startswith('https://'):
                ollama_host = f'http://{ollama_host}'

            if 'ollama' not in llm_manager.api_keys:
                llm_manager.api_keys['ollama'] = {}
            llm_manager.api_keys['ollama']['base_url'] = ollama_host
            ollama_host_formatted = ollama_host
            print(f"Using Ollama host: {ollama_host}")

        # Initialize replicator
        replicator = SurveyReplicator(
            data_path=args.data,
            instrument_file=args.instrument,
            ollama_host=ollama_host_formatted
        )

        # Detect if baseline or persona mode
        df = pd.read_csv(args.rerun)
        is_baseline = False
        if 'persona_template' in df.columns and len(df) > 0:
            is_baseline = 'BASELINE' in str(df['persona_template'].iloc[0])

        # Run appropriate re-run function
        if is_baseline:
            print("Detected: BASELINE experiment")
            await rerun_missing_baseline(replicator, llm_manager, args.rerun, args.max_retries, ollama_host_formatted)
        else:
            print("Detected: PERSONA-BASED experiment")
            await rerun_missing_persona(replicator, llm_manager, args.rerun, args.max_retries, ollama_host_formatted)

        print("\n✓ Re-run complete")

        # Run validation again to show updated stats
        print("\n" + "="*60)
        print("VALIDATION AFTER RE-RUN:")
        validate_results(args.rerun)
        return

    # No arguments provided
    parser.print_help()


if __name__ == "__main__":
    asyncio.run(main())
