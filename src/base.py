import pandas as pd
import numpy as np
import json
import yaml
from typing import Dict, List, Optional, Any, Union
import logging
from dataclasses import dataclass
from enum import Enum
import asyncio
import aiohttp
from pathlib import Path
import jinja2
from abc import ABC, abstractmethod
from tqdm import tqdm

# Import LLM configurations
from .llm_configs import LLMProvider, LLMConfig, load_api_keys, LLMConfigManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ConfigManager:
    """Manages configuration files for questions, personas, and experiments"""
    
    def __init__(self, config_dir: str = "config"):
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(exist_ok=True)

    def create_questions_from_instrument(self, instrument_file: str) -> Dict[str, Any]:
        """Create questions config from survey instrument file"""
        
        # Read the instrument file
        instrument_df = pd.read_csv(instrument_file)
        
        questions_config = {"climate_questions": {}}
        
        # Process each row as a question
        for _, row in instrument_df.iterrows():
            variable = row.get('variable', '')
            question_text = row.get('question', '')
            
            if pd.isna(variable) or pd.isna(question_text) or variable == '':
                continue
                
            # Extract response options from numbered columns
            options = {}
            for col in instrument_df.columns:
                if col.isdigit() or (col.startswith('-') and col[1:].isdigit()):
                    option_text = row.get(col)
                    if pd.notna(option_text) and option_text.strip():
                        options[col] = option_text.strip()
            
            # Only add if we have both question and options
            if question_text.strip() and options:
                questions_config["climate_questions"][variable] = {
                    "variable": variable,
                    "question": question_text.strip(),
                    "options": options,
                    "response_format": "number"
                }
        
        return questions_config
    
    def load_config(self, config_name: str) -> Dict[str, Any]:
        """Load a configuration file"""
        config_path = self.config_dir / f"{config_name}.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def save_config(self, config_name: str, config_data: Dict[str, Any]):
        """Save a configuration file"""
        config_path = self.config_dir / f"{config_name}.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(config_data, f, default_flow_style=False, indent=2)

class PersonaGenerator:
    """Generates personas from demographic data using templates"""
    
    def __init__(self, demographic_config: Dict[str, Any], persona_config: Dict[str, Any]):
        self.demo_mappings = demographic_config["mappings"]
        self.templates = persona_config["templates"]
        self.jinja_env = jinja2.Environment()
    
    def map_demographic_value(self, variable: str, value: Any) -> Optional[str]:
        """Map a demographic variable value to its text representation"""
        if variable not in self.demo_mappings:
            return None
        
        mapping = self.demo_mappings[variable]
        
        # Handle special cases like religion
        if isinstance(mapping, dict) and "mappings" in mapping:
            for category, category_values in mapping.items():
                if category != "mappings" and isinstance(category_values, list):
                    if value in category_values:
                        return mapping["mappings"][category]
            return None
        
        # Handle regular mappings
        if isinstance(mapping, dict):
            return mapping.get(str(value))
        
        return None
    
    def create_persona_data(self, row: pd.Series, included_vars: List[str] = None) -> Dict[str, str]:
        """Create persona data dictionary from demographic row"""
        if included_vars is None:
            included_vars = list(self.demo_mappings.keys())
        
        persona_data = {}
        
        # Map each demographic variable
        for var in included_vars:
            if var in row and pd.notna(row[var]):
                mapped_value = self.map_demographic_value(var, row[var])
                if mapped_value:
                    persona_data[var] = mapped_value
        
        # Handle special formatting for common combinations
        persona_data['age'] = str(int(row.get('age', 30))) if pd.notna(row.get('age')) else "30"
        persona_data['gender'] = persona_data.get('gender', '')
        persona_data['education'] = f" {persona_data.get('educ_category', '')}" if 'educ_category' in persona_data else ""
        persona_data['income'] = f" {persona_data.get('income_category', '')}" if 'income_category' in persona_data else ""
        persona_data['ideology'] = persona_data.get('ideology', 'moderate')
        persona_data['party'] = persona_data.get('party_w_leaners', 'Independent')
        persona_data['region'] = persona_data.get('region4', 'the United States')
        persona_data['religion'] = persona_data.get('religion', 'not religious')
        persona_data['race'] = persona_data.get('race', 'person')
        
        return persona_data
    
    def generate_persona(self, row: pd.Series, template_name: str = "comprehensive_with_race",
                        included_vars: List[str] = None) -> str:
        """Generate persona text using specified template"""
        if template_name not in self.templates:
            raise ValueError(f"Unknown template: {template_name}")
        
        persona_data = self.create_persona_data(row, included_vars)
        template = self.jinja_env.from_string(self.templates[template_name])
        
        return template.render(**persona_data).strip()

class QuestionManager:
    """Manages survey questions and prompt generation"""
    
    def __init__(self, questions_config: Dict[str, Any], persona_config: Dict[str, Any]):
        self.questions = questions_config.get("climate_questions", {})
        self.question_template = persona_config.get("question_prompt_template", "")
        self.baseline_template = persona_config.get("baseline_question_prompt_template", "")
        self.jinja_env = jinja2.Environment()
    
    def get_question(self, question_id: str) -> Dict[str, Any]:
        """Get question configuration by ID"""
        if question_id not in self.questions:
            raise ValueError(f"Unknown question: {question_id}")
        return self.questions[question_id]
    
    def create_question_prompt(self, persona: str, question_id: str, baseline_mode: bool = False) -> str:
        """Create complete prompt for a question"""
        question_config = self.get_question(question_id)
        
        if baseline_mode or persona.strip() == "":
            # Use baseline template without persona
            template = self.jinja_env.from_string(self.baseline_template)
            return template.render(
                question=question_config["question"],
                options=question_config["options"]
            )
        else:
            # Use normal template with persona
            template = self.jinja_env.from_string(self.question_template)
            return template.render(
                persona=persona,
                question=question_config["question"],
                options=question_config["options"]
            )
    
    def get_available_questions(self) -> List[str]:
        """Get list of available question IDs"""
        return list(self.questions.keys())

class LLMProvider_Abstract(ABC):
    """Abstract base class for LLM providers"""
    
    @abstractmethod
    async def query(self, prompt: str, config: LLMConfig) -> str:
        pass

class OllamaProvider(LLMProvider_Abstract):
    async def query(self, prompt: str, config: LLMConfig, ollama_host: str = None) -> str:
        async with aiohttp.ClientSession() as session:
            try:
                # Use ollama_host override if provided, otherwise use config base_url
                base_url = ollama_host or config.base_url or "http://localhost:11434"
                
                # Add system message to enforce numeric responses
                system_prompt = "You are taking a survey. You must respond with only a single number (1, 2, 3, 4, 5, or 6) that corresponds to your choice. Do not provide explanations, reasoning, or additional text."
                
                full_prompt = f"{system_prompt}\n\n{prompt}"
                
                async with session.post(
                    f"{base_url}/api/generate",
                    json={
                        "model": config.model,
                        "prompt": full_prompt,
                        "stream": False,
                        "options": {
                            "temperature": config.temperature,
                            "top_p": config.top_p if config.top_p is not None else 0.1,
                            "repeat_penalty": 1.1
                        }
                    }
                ) as response:
                    result = await response.json()
                    return result.get("response", "").strip()
            except Exception as e:
                logger.error(f"Ollama query failed: {e}")
                return ""

class OpenAIProvider(LLMProvider_Abstract):
    async def query(self, prompt: str, config: LLMConfig) -> str:
        try:
            # Use AsyncOpenAI for async context
            from openai import AsyncOpenAI
            client = AsyncOpenAI(api_key=config.api_key)

            # GPT-5 only supports temperature=1.0
            temperature = 1.0 if config.model.startswith("gpt-5") else config.temperature

            # GPT-5 uses reasoning tokens internally, so needs extra token budget
            # beyond just the visible response tokens
            max_tokens = config.max_tokens
            if config.model.startswith("gpt-5"):
                # Allocate enough tokens for internal reasoning + the single-digit response
                # Using 100 tokens provides buffer for reasoning while keeping responses concise
                max_tokens = max(250, config.max_tokens)

            # All models use chat completions endpoint
            create_kwargs = dict(
                model=config.model,
                messages=[
                    {"role": "system", "content": "You are taking a survey. You must respond with only a single number (1, 2, 3, 4, 5, or 6) that corresponds to your choice. Do not provide explanations, reasoning, or additional text."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_completion_tokens=max_tokens
            )
            if config.top_p is not None:
                create_kwargs["top_p"] = config.top_p
            response = await client.chat.completions.create(**create_kwargs)

            # Debug logging for GPT-5
            if config.model.startswith("gpt-5"):
                logger.info(f"GPT-5 response object: {response}")
                logger.info(f"GPT-5 choices: {response.choices}")
                if response.choices:
                    logger.info(f"GPT-5 first choice message: {response.choices[0].message}")
                    logger.info(f"GPT-5 content: {response.choices[0].message.content}")

            content = response.choices[0].message.content

            if content is None:
                logger.warning(f"OpenAI returned None content for model {config.model}")
                return ""
            return content.strip()
        except Exception as e:
            logger.error(f"OpenAI query failed: {e}")
            return ""

class SurveyReplicator:
    """Main class for replicating surveys with LLMs"""
    
    def __init__(self, data_path: str, config_dir: str = "config", results_dir: str = "results", 
                 instrument_file: str = None, ollama_host: str = None):
        self.data_path = data_path
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        self.ollama_host = ollama_host
        
        # Load configurations
        self.config_manager = ConfigManager(config_dir)
        
        # Load all configs first
        self.demographic_config = self.config_manager.load_config("demographics")
        self.persona_config = self.config_manager.load_config("personas")
        self.experiment_config = self.config_manager.load_config("experiments")
        
        # Auto-create questions config from instrument if provided
        if instrument_file:
            self.setup_from_instrument(instrument_file)
        else:
            self.questions_config = self.config_manager.load_config("questions")
        
        # Initialize components
        self.persona_generator = PersonaGenerator(self.demographic_config, self.persona_config)
        self.question_manager = QuestionManager(self.questions_config, self.persona_config)
        
        # Load survey data with proper type handling
        self.survey_data = self._load_and_clean_survey_data(data_path)
        logger.info(f"Loaded {len(self.survey_data)} survey responses")
        logger.info(f"Columns: {list(self.survey_data.columns[:10])}...")  # Show first 10 columns

        # Debug: Show wave column statistics
        if 'wave' in self.survey_data.columns:
            total_rows = len(self.survey_data)
            nan_wave_count = self.survey_data['wave'].isna().sum()
            logger.info(f"Wave column debug: Total rows={total_rows}, Rows with NaN wave={nan_wave_count}")
            if nan_wave_count > 0:
                logger.warning(f"WARNING: {nan_wave_count} rows have invalid/missing wave values and will be excluded when filtering by wave")
            # Show counts per wave
            wave_counts = self.survey_data['wave'].value_counts().sort_index()
            logger.info(f"Respondents per wave: {dict(wave_counts)}")
        
        # Initialize LLM providers
        self.providers = {
            LLMProvider.OLLAMA: OllamaProvider(),
            LLMProvider.OPENAI: OpenAIProvider(),
        }

    def _get_provider(self, config: LLMConfig):
        """Get provider for given config"""
        return self.providers[config.provider]

    def setup_from_instrument(self, instrument_file: str):
        """Setup questions configuration from survey instrument file"""
        logger.info(f"Setting up questions from instrument file: {instrument_file}")
        questions_config = self.config_manager.create_questions_from_instrument(instrument_file)
        self.config_manager.save_config("questions", questions_config)
        logger.info(f"Created {len(questions_config['climate_questions'])} questions from instrument")
        
        # Store the questions config for later use
        self.questions_config = questions_config
    
    def _load_and_clean_survey_data(self, data_path: str) -> pd.DataFrame:
        """Load survey data and convert response columns to proper numeric types"""
        # Load data with low_memory=False to handle mixed types
        df = pd.read_csv(data_path, low_memory=False)
        
        # Auto-detect columns that should be numeric based on their content
        columns_to_convert = self._detect_numeric_columns(df)
        
        # Convert detected columns to numeric types
        for col in columns_to_convert:
            df[col] = self._safe_numeric_conversion(df[col], col)
        
        logger.info(f"Auto-detected and cleaned {len(columns_to_convert)} numeric response columns")
        return df
    
    def _detect_numeric_columns(self, df: pd.DataFrame) -> List[str]:
        """Detect columns that should be numeric based on their content"""
        columns_to_convert = []
        
        for col in df.columns:
            # Skip obviously non-numeric columns
            if col in ['case_ID', 'wave', 'year', 'weight_wave', 'weight_aggregate'] or '_text' in col:
                continue
            
            # Check if column is object type and contains mostly numeric-like values
            if df[col].dtype == 'object':
                # Sample non-null values
                sample_values = df[col].dropna().astype(str).str.strip()
                if len(sample_values) == 0:
                    continue
                
                # Check if most values look like numbers (including negative values like -1)
                numeric_pattern_count = 0
                for val in sample_values.head(100):  # Check first 100 non-null values
                    if val in [' ', '', 'nan', 'NaN']:
                        continue
                    # Check if it's a number (including negative)
                    try:
                        float(val)
                        numeric_pattern_count += 1
                    except ValueError:
                        pass
                
                # If most values are numeric-like, include for conversion
                if numeric_pattern_count > 0 and numeric_pattern_count >= len(sample_values.head(100)) * 0.7:
                    columns_to_convert.append(col)
                    logger.debug(f"Detected numeric column: {col} ({numeric_pattern_count}/{len(sample_values.head(100))} values are numeric)")
        
        return columns_to_convert
    
    def _safe_numeric_conversion(self, series: pd.Series, column_name: str) -> pd.Series:
        """Safely convert a series to numeric, handling special values and errors"""
        # Handle common non-numeric values in survey data
        # Replace empty strings and spaces with NaN
        cleaned_series = series.replace([' ', '', 'nan', 'NaN'], np.nan)
        
        # Convert to numeric, coercing errors to NaN
        numeric_series = pd.to_numeric(cleaned_series, errors='coerce')
        
        # Log conversion stats
        original_non_null = series.notna().sum()
        converted_non_null = numeric_series.notna().sum()
        failed_conversions = original_non_null - converted_non_null
        
        if failed_conversions > 0:
            logger.info(f"Column '{column_name}': Converted {failed_conversions} non-numeric values to NaN")
        
        return numeric_series
    
    def extract_response_number(self, response: str, question_config: Dict[str, Any] = None) -> Optional[int]:
        """Extract numeric response from LLM output with improved logic"""
        import re
        
        # Clean the response
        response = response.strip()
        
        # Method 1: Look for clear numeric answers at the start
        match = re.search(r'^(\d+)', response)
        if match:
            num = int(match.group(1))
            # Validate it's a reasonable option (1-6 typically)
            if 1 <= num <= 6:
                return num
        
        # Method 2: Look for any single digit in the response
        numbers = re.findall(r'\b([1-6])\b', response)
        if len(numbers) == 1:
            return int(numbers[0])
        
        # Method 3: Content-based mapping if we have question config
        if question_config and "options" in question_config:
            response_lower = response.lower()
            options = question_config["options"]
            
            # Check for key phrases in climate questions
            if "happening" in question_config.get("variable", ""):
                if any(phrase in response_lower for phrase in ["yes", "happening", "occurring", "real"]):
                    # Find "Yes" option
                    for k, v in options.items():
                        if "yes" in v.lower():
                            return int(k)
                elif any(phrase in response_lower for phrase in ["no", "not happening", "not occurring", "not real"]):
                    # Find "No" option  
                    for k, v in options.items():
                        if "no" in v.lower() and "don't know" not in v.lower():
                            return int(k)
                elif any(phrase in response_lower for phrase in ["don't know", "unsure", "uncertain"]):
                    # Find "Don't know" option
                    for k, v in options.items():
                        if "don't know" in v.lower():
                            return int(k)
            
            elif "worry" in question_config.get("variable", ""):
                if any(phrase in response_lower for phrase in ["very worried", "extremely worried"]):
                    return 4  # Very worried
                elif any(phrase in response_lower for phrase in ["somewhat worried", "moderately worried"]):
                    return 3  # Somewhat worried  
                elif any(phrase in response_lower for phrase in ["not very worried", "slightly worried"]):
                    return 2  # Not very worried
                elif any(phrase in response_lower for phrase in ["not at all worried", "not worried"]):
                    return 1  # Not at all worried
            
            elif "cause" in question_config.get("variable", ""):
                if any(phrase in response_lower for phrase in ["human", "anthropogenic", "man-made"]):
                    return 6  # Caused mostly by human activities
                elif any(phrase in response_lower for phrase in ["natural", "cycle", "earth's cycle"]):
                    return 4  # Caused mostly by natural changes
                elif any(phrase in response_lower for phrase in ["both", "combination", "human and natural"]):
                    return 5  # Caused by human activities and natural changes
        
        # Method 4: Look for any numbers in text as last resort
        all_numbers = re.findall(r'\d+', response)
        for num_str in all_numbers:
            num = int(num_str)
            if 1 <= num <= 6:
                return num
        
        # If no number found, log the response for debugging
        logger.warning(f"Could not extract number from response: {response[:100]}...")
        return None
    
    async def run_experiment_by_name(self, experiment_name: str, 
                                   llm_configs: List[LLMConfig],
                                   random_seed: int = 42) -> pd.DataFrame:
        """Run a predefined experiment by name"""
        if experiment_name not in self.experiment_config["experiments"]:
            raise ValueError(f"Unknown experiment: {experiment_name}")
        
        exp_config = self.experiment_config["experiments"][experiment_name]
        
        return await self.run_experiment(
            llm_configs=llm_configs,
            persona_template=exp_config["persona_template"],
            questions=exp_config["questions"],
            included_vars=exp_config["included_variables"] if exp_config["included_variables"] != "all" else None,
            sample_size=exp_config["sample_size"],
            random_seed=random_seed
        )
    
    async def run_experiment(self,
                           llm_configs: List[LLMConfig],
                           persona_template: str = "comprehensive_with_race",
                           questions: List[str] = None,
                           included_vars: List[str] = None,
                           sample_size: int = 1000,
                           random_seed: int = 42,
                           filter_conditions: Dict[str, List] = None,
                           baseline_mode: bool = False,
                           resume_from: str = None,
                           output_name: str = None,
                           include_sensitivity_columns: bool = True,
                           extra_columns: List[str] = None,
                           extra_metadata: Dict[str, Any] = None) -> pd.DataFrame:
        """Run a custom experiment

        Args:
            filter_conditions: Dict of variable_name -> list of allowed values
                              e.g. {'ideology': [1, 2], 'gender': [2]} for liberal females only
            resume_from: Path to existing CSV file to resume from
            output_name: Custom name for output file (e.g., 'sensitivity_phase2_political')
            include_sensitivity_columns: Include sensitivity analysis columns in output (default: True)
            extra_columns: List of extra column names for the CSV header (e.g., saturation columns)
            extra_metadata: Dict of extra key-value pairs to add to each result (e.g., saturation metadata)
        """
        
        if questions is None:
            questions = self.question_manager.get_available_questions()  # All questions
        
        # Apply filters if specified
        filtered_data = self.survey_data.copy()
        if filter_conditions:
            for variable, allowed_values in filter_conditions.items():
                if variable in filtered_data.columns:
                    before_filter = len(filtered_data)
                    filtered_data = filtered_data[filtered_data[variable].isin(allowed_values)]
                    after_filter = len(filtered_data)
                    logger.info(f"Filtered by {variable} in {allowed_values}: {before_filter} -> {after_filter} rows (removed {before_filter - after_filter})")
                else:
                    logger.warning(f"Filter variable '{variable}' not found in data")

        if len(filtered_data) == 0:
            raise ValueError("No data remaining after applying filters")

        # Debug: Show if requested sample size exceeds available data
        if sample_size > len(filtered_data):
            logger.warning(f"NOTICE: Requested sample_size={sample_size}, but only {len(filtered_data)} rows available after filtering. Will sample {len(filtered_data)} rows.")

        # Sample from filtered data
        np.random.seed(random_seed)
        sample_indices = np.random.choice(len(filtered_data),
                                        size=min(sample_size, len(filtered_data)),
                                        replace=False)
        sample_data = filtered_data.iloc[sample_indices].copy()

        logger.info(f"Running experiment with {len(sample_data)} samples after filtering")
        
        # Check if resuming from existing file
        completed_ids = set()
        existing_results = []
        
        if resume_from and Path(resume_from).exists():
            print(f"Resuming from existing file: {resume_from}")
            # Read CSV with proper handling of quoted fields (fields may contain commas)
            existing_df = pd.read_csv(resume_from, quotechar='"', escapechar='\\')

            # Check if file is empty
            if len(existing_df) == 0:
                print("WARNING: Resume file is empty, starting fresh experiment")
                completed_ids = set()
                existing_results = []
            else:
                # Verify required columns exist
                required_cols = ['case_id', 'llm_model', 'temperature', 'question']
                missing_cols = [col for col in required_cols if col not in existing_df.columns]
                if missing_cols:
                    print(f"ERROR: Resume file missing required columns: {missing_cols}")
                    print(f"Available columns: {list(existing_df.columns)}")
                    raise ValueError(f"Cannot resume from file with missing columns: {missing_cols}")

                existing_results = existing_df.to_dict('records')

                # Create a unique ID for each completed query
                # Check if this is a baseline CSV (case_id contains formatted ID like llama2-T0_1-QHAPP-S001)
                sample_case_id = str(existing_df['case_id'].iloc[0])

                if '-T' in sample_case_id and '-Q' in sample_case_id and '-S' in sample_case_id:
                    # This is a baseline CSV with formatted IDs
                    # For regular mode, we can't resume from baseline CSV files properly
                    print("ERROR: Cannot resume regular experiment from baseline CSV file")
                    print("The CSV file appears to be from a baseline experiment (no personas)")
                    print("Please provide a regular experiment CSV file or start a new experiment")
                    raise ValueError("Cannot resume regular experiment from baseline CSV")
                else:
                    # Regular CSV format - create unique IDs as before
                    # Format: {case_id}_{model}_{temp}_{question}
                    for idx, row in existing_df.iterrows():
                        try:
                            # Ensure temperature is formatted as float to match config.temperature
                            temp_value = float(row['temperature'])
                            unique_id = f"{row['case_id']}_{row['llm_model']}_{temp_value}_{row['question']}"
                            completed_ids.add(unique_id)
                        except (ValueError, KeyError) as e:
                            # Print debug info for first error only
                            if idx == 0 or len(completed_ids) == 0:
                                print(f"ERROR parsing row {idx}: {e}")
                                print(f"Row data: case_id={row.get('case_id')}, llm_model={row.get('llm_model')}, temperature={row.get('temperature')}, question={row.get('question')}")
                                print(f"Full row keys: {list(row.keys())[:10]}")  # Show first 10 column names
                            raise

            print(f"Found {len(completed_ids)} completed queries, resuming...")
            csv_file = resume_from
        else:
            # Initialize new CSV file
            # Use output_name if provided, otherwise use default realtime name
            if output_name:
                experiment_name = output_name
            else:
                experiment_name = f"realtime_{pd.Timestamp.now().strftime('%H%M%S')}"

            csv_file = self.initialize_results_file(
                experiment_name,
                llm_configs,
                include_sensitivity_columns=include_sensitivity_columns,
                extra_columns=extra_columns
            )
            print(f"Real-time results being saved to: {csv_file}")
            # Create the failed extractions filename for reference
            base_name = Path(csv_file).stem
            failed_file = base_name.replace('_results', '_failed')
            failed_csv = Path(csv_file).parent / f"{failed_file}.csv"
            print(f"Failed extractions will be saved to: {failed_csv}")
        
        results = existing_results.copy() if existing_results else []
        total_queries = len(sample_data) * len(llm_configs) * len(questions)
        completed_count = len(completed_ids)
        remaining_queries = total_queries - completed_count
        
        # Calculate per-model metrics for progress bars
        queries_per_model = len(sample_data) * len(questions)
        
        # Count completed queries per model
        model_completed = {}
        for config in llm_configs:
            model_key = f"{config.model}_{config.temperature}"
            model_completed[model_key] = 0

            # Debug: show what we're looking for
            search_pattern = f"_{config.model}_{config.temperature}_"

            for completed_id in completed_ids:
                if search_pattern in completed_id:
                    model_completed[model_key] += 1

            # Debug output
            print(f"DEBUG: Looking for pattern '{search_pattern}' in {len(completed_ids)} IDs")
            print(f"DEBUG: Found {model_completed[model_key]} matches")
            if len(completed_ids) > 0:
                print(f"DEBUG: Sample completed_id: {list(completed_ids)[0]}")
        
        print(f"Progress: {completed_count}/{total_queries} queries completed ({remaining_queries} remaining)")
        print("Running models in parallel...")
        
        # Create individual progress bars for each model
        model_pbars = {}
        for config in llm_configs:
            model_key = f"{config.model}_{config.temperature}"
            model_display = f"{config.model} (T={config.temperature})"
            
            completed_for_model = model_completed.get(model_key, 0)
            pbar = tqdm(total=queries_per_model, initial=completed_for_model,
                       desc=f"{model_display[:25]:<25}", unit="query", 
                       position=len(model_pbars), leave=True)
            model_pbars[model_key] = pbar
        
        # Create tasks for each model
        tasks = []
        for config in llm_configs:
            model_key = f"{config.model}_{config.temperature}"
            
            task = asyncio.create_task(
                self._process_model_regular(config, sample_data, questions, persona_template,
                                          included_vars, baseline_mode, completed_ids, csv_file,
                                          model_pbars[model_key], filter_conditions, extra_metadata)
            )
            tasks.append(task)
        
        # Run all models in parallel
        model_results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Combine results from all models
        for model_result in model_results:
            if isinstance(model_result, Exception):
                logger.error(f"Model processing failed: {model_result}")
            else:
                results.extend(model_result)
        
        # Close all progress bars
        for pbar in model_pbars.values():
            pbar.close()
        
        print(f"\nExperiment completed! Real-time results saved to: {csv_file}")

        # Check for failed extractions file
        base_name = Path(csv_file).stem
        failed_file = base_name.replace('_results', '_failed')
        failed_csv = Path(csv_file).parent / f"{failed_file}.csv"
        if failed_csv.exists():
            failed_df = pd.read_csv(failed_csv)
            print(f"Failed extractions saved to: {failed_csv} ({len(failed_df)} failures)")

        return pd.DataFrame(results), csv_file

    def initialize_results_file(self, experiment_name: str, llm_configs: List[LLMConfig],
                                include_sensitivity_columns: bool = True,
                                extra_columns: List[str] = None) -> str:
        """Initialize CSV file for real-time results saving

        Args:
            experiment_name: Name for the output file
            llm_configs: List of LLM configurations
            include_sensitivity_columns: Include sensitivity analysis columns (default: True)
            extra_columns: List of additional column names to add to header (e.g., saturation columns)
        """
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

        # Extract model info for filename
        if len(llm_configs) == 1:
            config = llm_configs[0]
            model_info = f"_{config.model.replace(':', '_').replace('/', '_')}"
            temp_info = f"_temp{config.temperature}"
        else:
            # Check if all configs use the same base model
            unique_models = list(set(config.model for config in llm_configs))
            if len(unique_models) == 1:
                # Same model with different temps
                model_info = f"_{unique_models[0].replace(':', '_').replace('/', '_')}"
            else:
                # Different models
                model_info = f"_{len(llm_configs)}models"

            temps = [config.temperature for config in llm_configs]
            if len(set(temps)) == 1:
                temp_info = f"_temp{temps[0]}"
            else:
                temp_info = f"_temp{min(temps)}-{max(temps)}"

        results_file = self.results_dir / f"{timestamp}{model_info}{temp_info}_{experiment_name}_results.csv"

        # Create CSV header
        columns = [
            'case_id', 'llm_provider', 'llm_model', 'temperature', 'top_p', 'max_tokens', 'question',
            'persona_template', 'persona', 'prompt', 'llm_response_raw', 'llm_response_numeric',
            'human_response', 'match', 'included_vars', 'filter_conditions',
            'demo_gender', 'demo_age', 'demo_age_category', 'demo_generation',
            'demo_educ', 'demo_educ_category', 'demo_income', 'demo_income_category',
            'demo_race', 'demo_ideology', 'demo_party', 'demo_party_w_leaners',
            'demo_party_x_ideo', 'demo_region4', 'demo_religion', 'demo_evangelical'
        ]

        # Add sensitivity analysis columns (only for sensitivity experiments)
        if include_sensitivity_columns:
            columns.extend([
                'sensitivity_template', 'sensitivity_value',
                'sensitivity_ideology', 'sensitivity_party',
                'sensitivity_gender', 'sensitivity_income',
                'sensitivity_region', 'sensitivity_race',
                'sensitivity_education', 'sensitivity_age'
            ])

        # Add extra columns (e.g., saturation columns)
        if extra_columns:
            columns.extend(extra_columns)

        # Write header with proper quoting
        header_df = pd.DataFrame(columns=columns)
        header_df.to_csv(results_file, index=False, quoting=1, escapechar='\\')
        
        logger.info(f"Initialized results file: {results_file}")
        return str(results_file)
    
    def append_result_to_csv(self, result: Dict[str, Any], csv_file: str):
        """Append a single result to the CSV file and save failed extractions in real-time"""
        try:
            # Read header to get expected columns
            header_df = pd.read_csv(csv_file, nrows=0)
            expected_columns = list(header_df.columns)

            # Filter result to only include columns in header
            filtered_result = {k: v for k, v in result.items() if k in expected_columns}

            # Convert result to DataFrame with columns in correct order
            result_df = pd.DataFrame([filtered_result], columns=expected_columns)
            # Append to CSV file with proper quoting to handle commas in text fields
            result_df.to_csv(csv_file, mode='a', header=False, index=False, quoting=1, escapechar='\\')

            # Check if this is a failed extraction and save it to failed file
            if pd.isna(result.get('llm_response_numeric')) and pd.notna(result.get('llm_response_raw')):
                # Create failed extractions filename based on the results filename
                base_name = Path(csv_file).stem  # Get filename without extension
                failed_file = base_name.replace('_results', '_failed')
                failed_csv = Path(csv_file).parent / f"{failed_file}.csv"

                # Check if failed file exists, create with header if not
                if not failed_csv.exists():
                    failed_header = pd.DataFrame(columns=['case_id', 'llm_model', 'temperature',
                                                         'question', 'llm_response_raw', 'llm_response_numeric'])
                    failed_header.to_csv(failed_csv, index=False)
                    print(f"Created new failed extractions file: {failed_csv}")

                # Append the failed extraction
                failed_record = pd.DataFrame([{
                    'case_id': result.get('case_id'),
                    'llm_model': result.get('llm_model'),
                    'temperature': result.get('temperature'),
                    'question': result.get('question'),
                    'llm_response_raw': result.get('llm_response_raw'),
                    'llm_response_numeric': result.get('llm_response_numeric')
                }])
                failed_record.to_csv(failed_csv, mode='a', header=False, index=False)

                # Log that we saved a failed extraction (only show first few to avoid spam)
                if not hasattr(self, '_failed_count'):
                    self._failed_count = 0
                self._failed_count += 1
                if self._failed_count <= 3:
                    print(f"Failed extraction #{self._failed_count} saved: {result.get('llm_model')} on {result.get('question')[:20]}...")
                elif self._failed_count == 4:
                    print(f"(Further failed extractions will be saved silently)")

        except Exception as e:
            logger.error(f"Error appending result to CSV: {e}")

    def save_failed_extractions(self, results_df: pd.DataFrame, realtime_csv_file: str):
        """Save failed extractions with the same naming pattern as realtime results"""
        # Extract failed extractions
        failed_extractions = results_df[results_df['llm_response_numeric'].isna() &
                                      results_df['llm_response_raw'].notna()]

        if len(failed_extractions) > 0:
            # Use the same base name as the realtime CSV file
            base_name = Path(realtime_csv_file).stem  # Get filename without extension
            # Replace '_results' with '_failed' in the filename
            failed_file = base_name.replace('_results', '_failed')
            debug_file = self.results_dir / f"{failed_file}.csv"

            # Save only relevant columns
            failed_extractions[['case_id', 'llm_model', 'temperature', 'question',
                              'llm_response_raw', 'llm_response_numeric']].to_csv(debug_file, index=False)
            logger.warning(f"Saved {len(failed_extractions)} failed extractions to {debug_file}")
            print(f"Failed extractions saved to: {debug_file}")
            return str(debug_file)
        return None

    def save_results(self, results_df: pd.DataFrame, analysis: Dict[str, Any], 
                    experiment_name: str):
        """Save experimental results with debugging info"""
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        
        # Extract temperature info for filename
        temperature_info = ""
        if 'temperature' in results_df.columns:
            unique_temps = results_df['temperature'].unique()
            if len(unique_temps) == 1:
                temperature_info = f"_temp{unique_temps[0]}"
            else:
                temp_range = f"{min(unique_temps)}-{max(unique_temps)}"
                temperature_info = f"_temp{temp_range}"
        
        # Extract model info for filename
        model_info = ""
        if 'llm_model' in results_df.columns:
            unique_models = results_df['llm_model'].unique()
            if len(unique_models) == 1:
                model_info = f"_{unique_models[0].replace(':', '_').replace('/', '_')}"
            else:
                model_info = f"_{len(unique_models)}models"
        
        results_file = self.results_dir / f"{timestamp}{model_info}{temperature_info}_{experiment_name}_results.csv"
        results_df.to_csv(results_file, index=False)
        
        analysis_file = self.results_dir / f"{timestamp}{model_info}{temperature_info}_{experiment_name}_analysis.json"
        with open(analysis_file, 'w') as f:
            json.dump(analysis, f, indent=2, default=str)
        
        # Save debugging info for failed extractions
        failed_extractions = results_df[results_df['llm_response_numeric'].isna() & 
                                      results_df['llm_response_raw'].notna()]
        if len(failed_extractions) > 0:
            debug_file = self.results_dir / f"{timestamp}{model_info}{temperature_info}_{experiment_name}_failed_extractions.csv"
            failed_extractions[['question', 'llm_response_raw', 'llm_response_numeric']].to_csv(debug_file, index=False)
            logger.warning(f"Saved {len(failed_extractions)} failed extractions to {debug_file}")
        
        logger.info(f"Results saved to {results_file}")
        logger.info(f"Analysis saved to {analysis_file}")
        
        # Print quick summary
        total_responses = len(results_df)
        successful_extractions = len(results_df[results_df['llm_response_numeric'].notna()])
        extraction_rate = successful_extractions / total_responses if total_responses > 0 else 0
        
        logger.info(f"Extraction success rate: {successful_extractions}/{total_responses} ({extraction_rate:.1%})")
    
    def show_filter_options(self, variables: List[str] = None):
        """Show available values for filtering variables"""
        if variables is None:
            variables = ['wave', 'year', 'ideology', 'party_w_leaners', 'gender', 'age_category', 'educ_category', 'income_category', 'region4']
        
        print("=== AVAILABLE FILTER VALUES ===")
        for var in variables:
            if var in self.survey_data.columns:
                # Handle mixed types by converting to string for sorting
                series = self.survey_data[var].dropna()
                try:
                    # Try to sort as is (if all same type)
                    unique_values = sorted(series.unique())
                except TypeError:
                    # If mixed types, convert to strings and sort
                    unique_values = sorted(series.astype(str).unique())
                    # Try to convert back to original types for display
                    converted_values = []
                    for val in unique_values:
                        try:
                            # Try to convert back to number if possible
                            if '.' in val:
                                converted_values.append(float(val))
                            else:
                                converted_values.append(int(val))
                        except (ValueError, TypeError):
                            converted_values.append(val)
                    unique_values = converted_values
                
                counts = self.survey_data[var].value_counts().sort_index()
                print(f"\n{var.upper()}:")
                
                # Special handling for wave - show with years if available
                if var == 'wave' and 'year' in self.survey_data.columns:
                    wave_year_map = self.survey_data.groupby('wave')['year'].first().to_dict()
                    for value in unique_values:
                        count = counts.get(value, 0)
                        year = wave_year_map.get(value, 'Unknown')
                        print(f"  {value} (Year {year}): {count:,} people")
                else:
                    for value in unique_values:
                        count = counts.get(value, 0)
                        # Add description for common variables
                        desc = ""
                        if var == 'ideology':
                            desc_map = {1: "Very liberal", 2: "Somewhat liberal", 3: "Moderate", 4: "Somewhat conservative", 5: "Very conservative"}
                            desc = f" ({desc_map.get(value, 'Unknown')})"
                        elif var == 'party_w_leaners':
                            desc_map = {1: "Republican", 2: "Democrat", 3: "Independent", 4: "No party"}
                            desc = f" ({desc_map.get(value, 'Unknown')})"
                        elif var == 'gender':
                            desc_map = {1: "Male", 2: "Female"}
                            desc = f" ({desc_map.get(value, 'Unknown')})"
                        elif var == 'age_category':
                            desc_map = {1: "18-34", 2: "35-54", 3: "55+"}
                            desc = f" ({desc_map.get(value, 'Unknown')})"
                        elif var == 'region4':
                            desc_map = {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"}
                            desc = f" ({desc_map.get(value, 'Unknown')})"
                        elif var == 'year':
                            desc = f" ({int(value)})" if pd.notna(value) and str(value).replace('.', '').isdigit() else ""
                        
                        print(f"  {value}{desc}: {count:,} people")
            else:
                print(f"\n{var}: NOT FOUND in data")
    
    def get_sample_count(self, filter_conditions: Dict[str, List] = None) -> int:
        """Get the number of samples that match the filter conditions"""
        filtered_data = self.survey_data.copy()
        if filter_conditions:
            for variable, allowed_values in filter_conditions.items():
                if variable in filtered_data.columns:
                    filtered_data = filtered_data[filtered_data[variable].isin(allowed_values)]
        return len(filtered_data)

    async def run_baseline_experiment(self,
                                     llm_configs: List[LLMConfig],
                                     questions: List[str] = None,
                                     samples_per_config: int = 100,
                                     resume_from: str = None) -> pd.DataFrame:
        """Run baseline experiment without personas or survey data
        
        Args:
            llm_configs: List of LLM configurations to test
            questions: List of question IDs to ask
            samples_per_config: Number of times to ask each question per config (default 100)
            resume_from: Path to existing CSV file to resume from
        """
        
        if questions is None:
            questions = self.question_manager.get_available_questions()  # Default to ALL questions
        
        # Check if resuming from existing file
        completed_ids = set()
        existing_results = []
        
        if resume_from and Path(resume_from).exists():
            print(f"Resuming from existing file: {resume_from}")
            # Read CSV with proper handling of quoted fields (fields may contain commas)
            existing_df = pd.read_csv(resume_from, quotechar='"', escapechar='\\')

            # Check if file is empty
            if len(existing_df) == 0:
                print("WARNING: Resume file is empty, starting fresh experiment")
                completed_ids = set()
                existing_results = []
            else:
                existing_results = existing_df.to_dict('records')

                # Check which ID column exists (handle both old and new formats)
                if 'sample_id' in existing_df.columns:
                    # New format with informative IDs
                    completed_ids = set(existing_df['sample_id'].tolist())
                    print(f"Found {len(completed_ids)} completed samples (sample_id column), resuming...")
                    print(f"Example completed IDs: {list(completed_ids)[:5]}...")
                elif 'case_id' in existing_df.columns:
                    # Check if case_id contains the new ID format
                    sample_case_id = str(existing_df['case_id'].iloc[0])
                    if '-T' in sample_case_id and '-Q' in sample_case_id and '-S' in sample_case_id:
                        # case_id has the new format
                        completed_ids = set(existing_df['case_id'].tolist())
                        print(f"Found {len(completed_ids)} completed samples (case_id column with new format), resuming...")
                        print(f"Example completed IDs: {list(completed_ids)[:5]}...")
                    else:
                        print(f"ERROR: Old ID format detected in case_id column")
                        print(f"Sample case_id: {sample_case_id}")
                        return pd.DataFrame(), None
                else:
                    print(f"ERROR: No suitable ID column found")
                    print(f"Available columns: {list(existing_df.columns)}")
                    return pd.DataFrame(), None

            csv_file = resume_from
        else:
            # Initialize new CSV file
            csv_file = self.initialize_results_file(
                f"baseline_{pd.Timestamp.now().strftime('%H%M%S')}",
                llm_configs,
                include_sensitivity_columns=False
            )
            print(f"Real-time baseline results being saved to: {csv_file}")
            # Create the failed extractions filename for reference
            base_name = Path(csv_file).stem
            failed_file = base_name.replace('_results', '_failed')
            failed_csv = Path(csv_file).parent / f"{failed_file}.csv"
            print(f"Failed extractions will be saved to: {failed_csv}")
        
        results = existing_results.copy() if existing_results else []
        total_queries = len(llm_configs) * len(questions) * samples_per_config
        completed_count = len(completed_ids)
        remaining_queries = total_queries - completed_count
        
        # Counter for generating sequential IDs
        global_sample_counter = 0
        
        # Calculate per-model metrics for progress bars
        queries_per_model = len(questions) * samples_per_config
        
        # Count completed queries per model
        model_completed = {}
        for config in llm_configs:
            model_name = config.model.replace(':', '_').replace('/', '_').replace('.', '_')
            temp_str = str(config.temperature).replace('.', '_')
            model_key = f"{model_name}-T{temp_str}"
            model_completed[model_key] = 0
            
            for completed_id in completed_ids:
                if completed_id.startswith(model_key):
                    model_completed[model_key] += 1
        
        print(f"Progress: {completed_count}/{total_queries} queries completed ({remaining_queries} remaining)")
        print("Running models in parallel...")
        
        # Create a shared progress tracking system
        import threading
        progress_lock = threading.Lock()
        model_progress = {config.model.replace(':', '_').replace('/', '_').replace('.', '_') + f"-T{str(config.temperature).replace('.', '_')}": 
                         model_completed.get(config.model.replace(':', '_').replace('/', '_').replace('.', '_') + f"-T{str(config.temperature).replace('.', '_')}", 0) 
                         for config in llm_configs}
        
        # Create a single main progress bar
        main_pbar = tqdm(total=total_queries, initial=completed_count,
                        desc="Baseline Experiment", unit="query", position=0)
        
        # Create model status tracking (simplified)
        model_pbars = {}
        for i, config in enumerate(llm_configs):
            model_name = config.model.replace(':', '_').replace('/', '_').replace('.', '_')
            temp_str = str(config.temperature).replace('.', '_')
            model_key = f"{model_name}-T{temp_str}"
            model_display = f"{config.model} T={config.temperature}"
            
            completed_for_model = model_completed.get(model_key, 0)
            
            # Only show progress bars for first 8 models, rest will be tracked in main bar
            if i < 8:
                pbar = tqdm(total=queries_per_model, initial=completed_for_model,
                           desc=f"{model_display[:20]:<20}", unit="q", 
                           position=i+1, leave=True, miniters=1)
                model_pbars[model_key] = pbar
            else:
                model_pbars[model_key] = None  # Will only update main progress bar
        
        # Create tasks for each model
        tasks = []
        for config in llm_configs:
            model_name = config.model.replace(':', '_').replace('/', '_').replace('.', '_')
            temp_str = str(config.temperature).replace('.', '_')
            model_key = f"{model_name}-T{temp_str}"
            
            task = asyncio.create_task(
                self._process_model_baseline_with_shared_progress(
                    config, questions, samples_per_config, completed_ids, csv_file, 
                    model_pbars[model_key], main_pbar, progress_lock
                )
            )
            tasks.append(task)
        
        # Run all models in parallel
        model_results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Combine results from all models
        for model_result in model_results:
            if isinstance(model_result, Exception):
                logger.error(f"Model processing failed: {model_result}")
            else:
                results.extend(model_result)
        
        # Close all progress bars
        main_pbar.close()
        for pbar in model_pbars.values():
            if pbar is not None:
                pbar.close()
        
        print(f"\nBaseline experiment completed! Results saved to: {csv_file}")

        # Check for failed extractions file
        base_name = Path(csv_file).stem
        failed_file = base_name.replace('_results', '_failed')
        failed_csv = Path(csv_file).parent / f"{failed_file}.csv"
        if failed_csv.exists():
            failed_df = pd.read_csv(failed_csv)
            print(f"Failed extractions saved to: {failed_csv} ({len(failed_df)} failures)")

        # Analyze baseline results
        results_df = pd.DataFrame(results)
        self.analyze_baseline_results(results_df)

        return results_df, csv_file
    
    async def _process_model_baseline(self, config: LLMConfig, questions: List[str],
                                    samples_per_config: int, completed_ids: set,
                                    csv_file: str, model_pbar: tqdm) -> List[Dict]:
        """Process a single model's queries in parallel for baseline experiment"""
        provider = self._get_provider(config)
        model_results = []
        
        # Create model identifier for IDs
        model_name = config.model.replace(':', '_').replace('/', '_').replace('.', '_')
        
        # Add concurrency control for each model (limit concurrent requests per model)
        semaphore = asyncio.Semaphore(5)  # Max 5 concurrent requests per model
        
        async def process_single_query(question_id: str, sample_num: int):
            async with semaphore:
                question_config = self.question_manager.get_question(question_id)
                
                # Create baseline prompt (no persona)
                baseline_prompt = f"""{question_config["question"]}

Please choose from these options:
{chr(10).join([f"{k}. {v}" for k, v in question_config["options"].items()])}

IMPORTANT: Respond with ONLY the number ({', '.join(question_config["options"].keys())}) that best matches your view. Do not provide explanations or additional text."""
                
                # Generate informative ID with temperature, question, and sample number
                temp_str = str(config.temperature).replace('.', '_')
                sequential_id = f"{model_name}-T{temp_str}-Q{question_id[:4].upper()}-S{sample_num+1:03d}"
                
                # Skip if already completed  
                if sequential_id in completed_ids:
                    return None
                
                # Query LLM (pass ollama_host if provider is OllamaProvider)
                if isinstance(provider, OllamaProvider):
                    llm_response = await provider.query(baseline_prompt, config, self.ollama_host)
                else:
                    llm_response = await provider.query(baseline_prompt, config)
                llm_numeric = self.extract_response_number(llm_response, question_config)
                
                # Store result (baseline experiments don't include sensitivity columns)
                result = {
                    'case_id': sequential_id,  # Use case_id to match existing file format
                    'llm_provider': config.provider.value,
                    'llm_model': config.model,
                    'temperature': config.temperature,
                    'top_p': config.top_p,
                    'max_tokens': config.max_tokens,
                    'question': question_id,
                    'persona_template': 'BASELINE',
                    'persona': 'NONE',
                    'prompt': baseline_prompt,
                    'llm_response_raw': llm_response,
                    'llm_response_numeric': llm_numeric,
                    'human_response': None,
                    'match': None,
                    'included_vars': 'none',
                    'filter_conditions': 'baseline_mode'
                }

                # Save result to CSV in real-time (thread-safe)
                self.append_result_to_csv(result, csv_file)

                # Update progress bar (thread-safe)
                model_pbar.update(1)
                model_pbar.set_postfix({
                    'Q': question_id[:4],
                    'S': f"{sample_num + 1}/{samples_per_config}"
                })
                
                # Rate limiting
                await asyncio.sleep(0.05)  # Reduced from 0.1 since we have concurrency control
                
                return result
        
        # Create tasks for all queries for this model
        query_tasks = []
        for question_id in questions:
            for sample_num in range(samples_per_config):
                task = asyncio.create_task(process_single_query(question_id, sample_num))
                query_tasks.append(task)
        
        # Process all queries for this model
        query_results = await asyncio.gather(*query_tasks, return_exceptions=True)
        
        # Filter out None results (skipped queries) and exceptions
        for result in query_results:
            if isinstance(result, Exception):
                logger.error(f"Query failed for {config.model}: {result}")
            elif result is not None:
                model_results.append(result)
        
        return model_results
    
    async def _process_model_baseline_with_shared_progress(self, config: LLMConfig, questions: List[str],
                                                         samples_per_config: int, completed_ids: set,
                                                         csv_file: str, model_pbar: tqdm, main_pbar: tqdm,
                                                         progress_lock) -> List[Dict]:
        """Process a single model's queries with shared progress tracking"""
        provider = self._get_provider(config)
        model_results = []
        
        # Create model identifier for IDs
        model_name = config.model.replace(':', '_').replace('/', '_').replace('.', '_')
        
        # Add concurrency control for each model
        semaphore = asyncio.Semaphore(5)
        
        async def process_single_query(question_id: str, sample_num: int):
            async with semaphore:
                question_config = self.question_manager.get_question(question_id)
                
                # Create baseline prompt (no persona)
                baseline_prompt = f"""{question_config["question"]}

Please choose from these options:
{chr(10).join([f"{k}. {v}" for k, v in question_config["options"].items()])}

IMPORTANT: Respond with ONLY the number ({', '.join(question_config["options"].keys())}) that best matches your view. Do not provide explanations or additional text."""
                
                # Generate informative ID with temperature, question, and sample number
                temp_str = str(config.temperature).replace('.', '_')
                sequential_id = f"{model_name}-T{temp_str}-Q{question_id[:4].upper()}-S{sample_num+1:03d}"
                
                # Skip if already completed  
                if sequential_id in completed_ids:
                    return None
                
                # Query LLM (pass ollama_host if provider is OllamaProvider)
                if isinstance(provider, OllamaProvider):
                    llm_response = await provider.query(baseline_prompt, config, self.ollama_host)
                else:
                    llm_response = await provider.query(baseline_prompt, config)
                llm_numeric = self.extract_response_number(llm_response, question_config)
                
                # Store result (baseline experiments don't include sensitivity columns)
                result = {
                    'case_id': sequential_id,
                    'llm_provider': config.provider.value,
                    'llm_model': config.model,
                    'temperature': config.temperature,
                    'top_p': config.top_p,
                    'max_tokens': config.max_tokens,
                    'question': question_id,
                    'persona_template': 'BASELINE',
                    'persona': 'NONE',
                    'prompt': baseline_prompt,
                    'llm_response_raw': llm_response,
                    'llm_response_numeric': llm_numeric,
                    'human_response': None,
                    'match': None,
                    'included_vars': 'none',
                    'filter_conditions': 'baseline_mode'
                }

                # Save result to CSV in real-time
                self.append_result_to_csv(result, csv_file)

                # Update progress bars (thread-safe)
                with progress_lock:
                    main_pbar.update(1)
                    if model_pbar is not None:
                        model_pbar.update(1)
                        model_pbar.set_postfix({
                            'Q': question_id[:4],
                            'S': f"{sample_num + 1}/{samples_per_config}"
                        })
                    
                    # Update main progress bar with current model info
                    main_pbar.set_postfix({
                        'Model': f"{config.model[:12]} T={config.temperature}",
                        'Q': question_id[:4]
                    })
                
                # Rate limiting
                await asyncio.sleep(0.05)
                
                return result
        
        # Create tasks for all queries for this model
        query_tasks = []
        for question_id in questions:
            for sample_num in range(samples_per_config):
                task = asyncio.create_task(process_single_query(question_id, sample_num))
                query_tasks.append(task)
        
        # Process all queries for this model
        query_results = await asyncio.gather(*query_tasks, return_exceptions=True)
        
        # Filter out None results (skipped queries) and exceptions
        for result in query_results:
            if isinstance(result, Exception):
                logger.error(f"Query failed for {config.model}: {result}")
            elif result is not None:
                model_results.append(result)
        
        return model_results
    
    async def _process_model_regular(self, config: LLMConfig, sample_data: pd.DataFrame,
                                   questions: List[str], persona_template: str,
                                   included_vars: List[str], baseline_mode: bool,
                                   completed_ids: set, csv_file: str, model_pbar: tqdm,
                                   filter_conditions: Dict[str, List] = None,
                                   extra_metadata: Dict[str, Any] = None) -> List[Dict]:
        """Process a single model's queries in parallel for regular experiment"""
        provider = self._get_provider(config)
        model_results = []
        
        # Add concurrency control for each model (limit concurrent requests per model)
        semaphore = asyncio.Semaphore(3)  # Max 3 concurrent requests per model for regular experiments
        
        async def process_single_query(row_data: tuple):
            idx, row = row_data
            async with semaphore:
                if baseline_mode:
                    persona = ""  # Empty persona for baseline mode
                else:
                    persona = self.persona_generator.generate_persona(row, persona_template, included_vars)
                
                query_results = []
                for question_id in questions:
                    # Create unique ID for this query
                    case_id = row.get('case_ID', idx)
                    unique_query_id = f"{case_id}_{config.model}_{config.temperature}_{question_id}"
                    
                    # Skip if already completed
                    if unique_query_id in completed_ids:
                        continue
                    
                    question_config = self.question_manager.get_question(question_id)
                    prompt = self.question_manager.create_question_prompt(persona, question_id, baseline_mode)
                    
                    # Query LLM (pass ollama_host if provider is OllamaProvider)
                    if isinstance(provider, OllamaProvider):
                        llm_response = await provider.query(prompt, config, self.ollama_host)
                    else:
                        llm_response = await provider.query(prompt, config)
                    llm_numeric = self.extract_response_number(llm_response, question_config)

                    # Store result
                    result = {
                        'case_id': row.get('case_ID', idx),
                        'llm_provider': config.provider.value,
                        'llm_model': config.model,
                        'temperature': config.temperature,
                        'top_p': config.top_p,
                        'max_tokens': config.max_tokens,
                        'question': question_id,
                        'persona_template': persona_template,
                        'persona': persona,
                        'prompt': prompt,
                        'llm_response_raw': llm_response,
                        'llm_response_numeric': llm_numeric
                    }

                    # Add human survey data for comparison (from the row)
                    human_response = row.get(question_id)
                    result['human_response'] = human_response
                    result['match'] = (llm_numeric == human_response) if (pd.notna(llm_numeric) and pd.notna(human_response)) else None
                    result['included_vars'] = str(included_vars) if included_vars else 'all'
                    result['filter_conditions'] = str(filter_conditions) if filter_conditions else None

                    # Add demographic columns
                    result['demo_gender'] = row.get('gender')
                    result['demo_age'] = row.get('age')
                    result['demo_age_category'] = row.get('age_category')
                    result['demo_generation'] = row.get('generation')
                    result['demo_educ'] = row.get('educ')
                    result['demo_educ_category'] = row.get('educ_category')
                    result['demo_income'] = row.get('income')
                    result['demo_income_category'] = row.get('income_category')
                    result['demo_race'] = row.get('race')
                    result['demo_ideology'] = row.get('ideology')
                    result['demo_party'] = row.get('party')
                    result['demo_party_w_leaners'] = row.get('party_w_leaners')
                    result['demo_party_x_ideo'] = row.get('party_x_ideo')
                    result['demo_region4'] = row.get('region4')
                    result['demo_religion'] = row.get('religion')
                    result['demo_evangelical'] = row.get('evangelical')

                    # Add sensitivity analysis columns (if using sensitivity template)
                    if persona_template.startswith('sensitivity_'):
                        # Extract the template name (e.g., 'political' from 'sensitivity_political')
                        template_parts = persona_template.replace('sensitivity_', '').split('_')
                        sensitivity_template = template_parts[0] if template_parts else None

                        # Map template names to their corresponding data columns and mappings
                        # Helper function to safely convert numeric values to int for mapping
                        def safe_int(val):
                            """Convert value to int if it's numeric, handling NaN and None"""
                            if pd.isna(val) or val is None:
                                return None
                            try:
                                return int(float(val))
                            except (ValueError, TypeError):
                                return val

                        sensitivity_mappings = {
                            'political': {
                                'columns': ['ideology', 'party_w_leaners'],
                                'display_format': lambda row: f"{self.persona_generator.map_demographic_value('ideology', safe_int(row.get('ideology')))}, {self.persona_generator.map_demographic_value('party_w_leaners', safe_int(row.get('party_w_leaners')))}",
                                'value_getters': {
                                    'sensitivity_ideology': lambda row: safe_int(row.get('ideology')),
                                    'sensitivity_party': lambda row: safe_int(row.get('party_w_leaners'))
                                }
                            },
                            'gender': {
                                'columns': ['gender'],
                                'display_format': lambda row: self.persona_generator.map_demographic_value('gender', safe_int(row.get('gender'))),
                                'value_getters': {
                                    'sensitivity_gender': lambda row: safe_int(row.get('gender'))
                                }
                            },
                            'income': {
                                'columns': ['income_category'],
                                'display_format': lambda row: self.persona_generator.map_demographic_value('income_category', safe_int(row.get('income_category'))),
                                'value_getters': {
                                    'sensitivity_income': lambda row: safe_int(row.get('income_category'))
                                }
                            },
                            'region': {
                                'columns': ['region4'],
                                'display_format': lambda row: self.persona_generator.map_demographic_value('region4', safe_int(row.get('region4'))),
                                'value_getters': {
                                    'sensitivity_region': lambda row: safe_int(row.get('region4'))
                                }
                            },
                            'race': {
                                'columns': ['race'],
                                'display_format': lambda row: self.persona_generator.map_demographic_value('race', safe_int(row.get('race'))),
                                'value_getters': {
                                    'sensitivity_race': lambda row: safe_int(row.get('race'))
                                }
                            },
                            'education': {
                                'columns': ['educ_category'],
                                'display_format': lambda row: self.persona_generator.map_demographic_value('educ_category', safe_int(row.get('educ_category'))),
                                'value_getters': {
                                    'sensitivity_education': lambda row: safe_int(row.get('educ_category'))
                                }
                            },
                            'age': {
                                'columns': ['age'],
                                'display_format': lambda row: f"{safe_int(row.get('age'))} years old" if row.get('age') else "unknown age",
                                'value_getters': {
                                    'sensitivity_age': lambda row: safe_int(row.get('age'))
                                }
                            }
                        }

                        # Initialize all sensitivity columns to None
                        result['sensitivity_template'] = sensitivity_template
                        result['sensitivity_value'] = None
                        result['sensitivity_ideology'] = None
                        result['sensitivity_party'] = None
                        result['sensitivity_gender'] = None
                        result['sensitivity_income'] = None
                        result['sensitivity_region'] = None
                        result['sensitivity_race'] = None
                        result['sensitivity_education'] = None
                        result['sensitivity_age'] = None

                        # Set the relevant sensitivity columns based on the template
                        if sensitivity_template and sensitivity_template in sensitivity_mappings:
                            mapping = sensitivity_mappings[sensitivity_template]
                            result['sensitivity_value'] = mapping['display_format'](row)

                            # Set individual sensitivity variable columns
                            for col_name, getter in mapping['value_getters'].items():
                                result[col_name] = getter(row)
                    else:
                        # Not a sensitivity experiment
                        result['sensitivity_template'] = None
                        result['sensitivity_value'] = None
                        result['sensitivity_ideology'] = None
                        result['sensitivity_party'] = None
                        result['sensitivity_gender'] = None
                        result['sensitivity_income'] = None
                        result['sensitivity_region'] = None
                        result['sensitivity_race'] = None
                        result['sensitivity_education'] = None
                        result['sensitivity_age'] = None

                    # Add extra metadata (e.g., saturation columns)
                    if extra_metadata:
                        for key, value in extra_metadata.items():
                            result[key] = value

                    query_results.append(result)
                    
                    # Save result to CSV in real-time (thread-safe)
                    self.append_result_to_csv(result, csv_file)
                    
                    # Update progress bar (thread-safe)
                    model_pbar.update(1)
                    model_pbar.set_postfix({
                        'Q': question_id[:4],
                        'Case': str(case_id)[:6]
                    })
                    
                    # Rate limiting
                    await asyncio.sleep(0.05)  # Reduced from 0.1 since we have concurrency control
                
                return query_results
        
        # Create tasks for all samples for this model
        sample_tasks = []
        for idx, row in sample_data.iterrows():
            task = asyncio.create_task(process_single_query((idx, row)))
            sample_tasks.append(task)
        
        # Process all samples for this model
        sample_results = await asyncio.gather(*sample_tasks, return_exceptions=True)
        
        # Flatten results and filter out exceptions
        for result_list in sample_results:
            if isinstance(result_list, Exception):
                logger.error(f"Sample processing failed for {config.model}: {result_list}")
            elif result_list:
                model_results.extend(result_list)
        
        return model_results
    
    def analyze_baseline_results(self, results_df: pd.DataFrame):
        """Analyze baseline experiment results focusing on model behavior"""
        print("\n=== BASELINE ANALYSIS ===")
        
        # Group by temperature and question
        for question_id in results_df['question'].unique():
            print(f"\n--- Question: {question_id} ---")
            q_data = results_df[results_df['question'] == question_id]
            
            # Analyze by temperature
            temp_analysis = []
            for temp in sorted(q_data['temperature'].unique()):
                temp_data = q_data[q_data['temperature'] == temp]
                
                # Response distribution
                response_dist = temp_data['llm_response_numeric'].value_counts(normalize=True).sort_index()
                
                # Calculate entropy for consistency measure
                entropy = -sum([p * np.log2(p) if p > 0 else 0 for p in response_dist.values])
                
                # Most common response
                mode_response = temp_data['llm_response_numeric'].mode()[0] if not temp_data['llm_response_numeric'].mode().empty else None
                mode_pct = response_dist.get(mode_response, 0) * 100 if mode_response else 0
                
                temp_analysis.append({
                    'temperature': temp,
                    'entropy': entropy,
                    'mode_response': mode_response,
                    'mode_percentage': mode_pct,
                    'response_distribution': response_dist.to_dict()
                })
                
                print(f"\n  Temperature {temp}:")
                print(f"    Most common response: {mode_response} ({mode_pct:.1f}%)")
                print(f"    Entropy (randomness): {entropy:.2f}")
                print(f"    Distribution: {response_dist.to_dict()}")
            
            # Show trend across temperatures
            print(f"\n  Temperature effect summary for {question_id}:")
            for ta in temp_analysis:
                print(f"    Temp {ta['temperature']}: Response {ta['mode_response']} ({ta['mode_percentage']:.0f}%), Entropy {ta['entropy']:.2f}")
    
    def validate_results(self, csv_file: str) -> Dict[str, Any]:
        """Validate results and identify missing/failed responses

        Args:
            csv_file: Path to the CSV file to validate

        Returns:
            Dictionary with validation statistics and missing response details
        """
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

        validation_result = {
            'csv_file': csv_file,
            'total_count': total_count,
            'valid_count': valid_count,
            'missing_count': missing_count,
            'success_rate': success_rate,
            'missing_responses': missing_responses,
            'is_baseline': 'BASELINE' in df['persona_template'].iloc[0] if len(df) > 0 else False
        }

        return validation_result

    async def rerun_missing_baseline(self, csv_file: str, max_retries: int = 3) -> pd.DataFrame:
        """Re-run missing/failed responses for baseline experiments

        Args:
            csv_file: Path to the baseline CSV file with missing responses
            max_retries: Maximum number of retry attempts for each missing response

        Returns:
            Updated DataFrame with re-run results
        """
        print(f"\n=== RE-RUNNING MISSING BASELINE RESPONSES ===")

        # First validate to get missing responses
        validation = self.validate_results(csv_file)
        if not validation or validation['missing_count'] == 0:
            print("No missing responses to re-run!")
            return pd.read_csv(csv_file)

        if not validation['is_baseline']:
            print("ERROR: This file doesn't appear to be a baseline experiment")
            print("Use rerun_missing_persona() for persona-based experiments")
            return pd.read_csv(csv_file)

        missing_responses = validation['missing_responses']
        print(f"\nFound {len(missing_responses)} missing responses to re-run")

        # Group missing responses by model config and question
        # Parse case_id format: {model_name}-T{temp}-Q{question}-S{sample_num}
        retry_tasks = []

        for idx, row in missing_responses.iterrows():
            case_id = row['case_id']
            llm_model = row['llm_model']
            temperature = row['temperature']
            max_tokens = row['max_tokens']
            question_id = row['question']
            llm_provider = row['llm_provider']

            retry_tasks.append({
                'case_id': case_id,
                'llm_provider': llm_provider,
                'llm_model': llm_model,
                'temperature': temperature,
                'max_tokens': max_tokens,
                'question_id': question_id,
                'original_prompt': row.get('prompt', '')
            })

        print(f"\nPrepared {len(retry_tasks)} tasks for re-run")
        print("Starting re-run with exponential backoff retry logic...")

        # Create progress bar
        pbar = tqdm(total=len(retry_tasks), desc="Re-running", unit="query")

        # Semaphore for rate limiting
        semaphore = asyncio.Semaphore(3)

        async def retry_single_query(task: Dict) -> Dict:
            async with semaphore:
                question_config = self.question_manager.get_question(task['question_id'])

                # Recreate baseline prompt
                baseline_prompt = f"""{question_config["question"]}

Please choose from these options:
{chr(10).join([f"{k}. {v}" for k, v in question_config["options"].items()])}

IMPORTANT: Respond with ONLY the number ({', '.join(question_config["options"].keys())}) that best matches your view. Do not provide explanations or additional text."""

                # Create LLM config
                provider_enum = LLMProvider(task['llm_provider'])
                config = LLMConfig(
                    provider=provider_enum,
                    model=task['llm_model'],
                    temperature=task['temperature'],
                    max_tokens=task['max_tokens']
                )
                provider = self._get_provider(config)

                # Retry with exponential backoff
                for attempt in range(max_retries):
                    try:
                        # Query LLM
                        if isinstance(provider, OllamaProvider):
                            llm_response = await provider.query(baseline_prompt, config, self.ollama_host)
                        else:
                            llm_response = await provider.query(baseline_prompt, config)

                        llm_numeric = self.extract_response_number(llm_response, question_config)

                        # If we got a valid response, break
                        if llm_numeric is not None:
                            pbar.update(1)
                            pbar.set_postfix({'Success': f"Attempt {attempt+1}"})

                            return {
                                'case_id': task['case_id'],
                                'llm_provider': task['llm_provider'],
                                'llm_model': task['llm_model'],
                                'temperature': task['temperature'],
                                'max_tokens': task['max_tokens'],
                                'question': task['question_id'],
                                'persona_template': 'BASELINE',
                                'persona': 'NONE',
                                'prompt': baseline_prompt,
                                'llm_response_raw': llm_response,
                                'llm_response_numeric': llm_numeric,
                                'human_response': None,
                                'match': None,
                                'included_vars': 'none',
                                'filter_conditions': 'baseline_mode'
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

            return df_original
        else:
            print("\nNo successful retries, CSV unchanged")
            return pd.read_csv(csv_file)

    async def rerun_missing_persona(self, csv_file: str, max_retries: int = 3) -> pd.DataFrame:
        """Re-run missing/failed responses for persona-based experiments

        Args:
            csv_file: Path to the persona experiment CSV file with missing responses
            max_retries: Maximum number of retry attempts for each missing response

        Returns:
            Updated DataFrame with re-run results
        """
        print(f"\n=== RE-RUNNING MISSING PERSONA RESPONSES ===")

        # First validate to get missing responses
        validation = self.validate_results(csv_file)
        if not validation or validation['missing_count'] == 0:
            print("No missing responses to re-run!")
            return pd.read_csv(csv_file)

        if validation['is_baseline']:
            print("ERROR: This file appears to be a baseline experiment")
            print("Use rerun_missing_baseline() for baseline experiments")
            return pd.read_csv(csv_file)

        missing_responses = validation['missing_responses']
        print(f"\nFound {len(missing_responses)} missing responses to re-run")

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
                'original_prompt': row.get('prompt', ''),
                'human_response': row.get('human_response')
            })

        print(f"\nPrepared {len(retry_tasks)} tasks for re-run")
        print("Starting re-run with exponential backoff retry logic...")

        # Create progress bar
        pbar = tqdm(total=len(retry_tasks), desc="Re-running", unit="query")

        # Semaphore for rate limiting
        semaphore = asyncio.Semaphore(3)

        async def retry_single_query(task: Dict) -> Dict:
            async with semaphore:
                question_config = self.question_manager.get_question(task['question_id'])

                # Recreate prompt with persona
                prompt = self.question_manager.create_question_prompt(
                    task['persona'],
                    task['question_id'],
                    baseline_mode=False
                )

                # Create LLM config
                provider_enum = LLMProvider(task['llm_provider'])
                config = LLMConfig(
                    provider=provider_enum,
                    model=task['llm_model'],
                    temperature=task['temperature'],
                    max_tokens=task['max_tokens']
                )
                provider = self._get_provider(config)

                # Retry with exponential backoff
                for attempt in range(max_retries):
                    try:
                        # Query LLM
                        if isinstance(provider, OllamaProvider):
                            llm_response = await provider.query(prompt, config, self.ollama_host)
                        else:
                            llm_response = await provider.query(prompt, config)

                        llm_numeric = self.extract_response_number(llm_response, question_config)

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

            return df_original
        else:
            print("\nNo successful retries, CSV unchanged")
            return pd.read_csv(csv_file)

    async def run_experiment_all_samples(self,
                                 llm_configs: List[LLMConfig],
                                 persona_template: str = "comprehensive_with_race",
                                 questions: List[str] = None,
                                 included_vars: List[str] = None,
                                 filter_conditions: Dict[str, List] = None,
                                 random_seed: int = 42) -> pd.DataFrame:
        """Run experiment on ALL samples matching the filter conditions"""
        
        # Get the actual count of matching samples
        total_samples = self.get_sample_count(filter_conditions)
        print(f"Found {total_samples} samples matching filter conditions")
        
        if total_samples == 0:
            raise ValueError("No samples match the filter conditions")
        
        # Run experiment with all samples
        return await self.run_experiment(
            llm_configs=llm_configs,
            persona_template=persona_template,
            questions=questions,
            included_vars=included_vars,
            sample_size=total_samples,  # Use ALL samples
            filter_conditions=filter_conditions,
            random_seed=random_seed
        )