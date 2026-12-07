"""Restore the survey-derived columns that were removed from the public results files.

The public results files keep each model response and the respondent's case_id, but
not the columns that come from the Climate Change in the American Mind (CCAM) survey:
human_response, match, the demo_* columns, the sensitivity_* values, persona, and prompt.
CCAM data are not ours to redistribute, so this script rebuilds those columns from a
copy of the CCAM data that you download yourself (https://osf.io/jw79p/).

Usage, from the repository root, after expanding results.tar.gz:

    python scripts/restore_ccam_columns.py --ccam data/climate_survey_sample.csv

The script rewrites every file listed in results/restore_spec.json in place, after which
analysis/analysis.Rmd can be knitted. With the CCAM file used in the paper, every column
the analysis reads is rebuilt exactly, and the 48 Appendix D.5 files come back
byte-identical. Two known differences remain, neither of which the analysis reads:

- match in all_persona.csv. In the original file it was missing for four of the six
  models and does not follow from the other columns, so the rebuilt values differ.
  Everywhere else match is recomputed exactly; --match empty leaves it blank instead.
- demo_religion in all_single_test.csv and all_saturation.csv, and the religiosity
  sentence for two respondents in all_saturation.csv, came from an earlier version of
  the survey extract with a different religion coding.

How the pipeline loaded the survey data depended on the pandas version: pandas 2 turned
text-typed columns such as region4 into decimals, pandas 3 left them as text. The main,
single-variable, and saturation runs used pandas 2; the Appendix D.5 runs used pandas 3.
restore_spec.json records which behaviour produced each file, and this script reproduces
it whichever pandas version is installed.
"""
import argparse
import fnmatch
import functools
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.base import ConfigManager, PersonaGenerator, QuestionManager, SurveyReplicator  # noqa: E402

MISSING = {"NA", '""', ""}


def raw_records(text):
    """Split CSV text into records, keeping each field's exact text (quotes included)."""
    i, n = 0, len(text)
    fields, start, inq = [], 0, False
    while i < n:
        c = text[i]
        if inq:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                if i + 1 < n and text[i + 1] == '"':
                    i += 2
                    continue
                inq = False
            i += 1
            continue
        if c == '"':
            inq = True
        elif c == ",":
            fields.append(text[start:i])
            start = i + 1
        elif c in "\r\n":
            fields.append(text[start:i])
            eol = "\r\n" if text[i:i + 2] == "\r\n" else c
            yield fields, eol
            i += len(eol)
            start, fields = i, []
            continue
        i += 1
    if start < n or fields:
        fields.append(text[start:n])
        yield fields, ""


def unquote(raw):
    return raw[1:-1].replace('""', '"') if raw.startswith('"') else raw


def to_int(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return value


def fmt(value, rule):
    """Write a value the way the original file wrote that column."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        if rule["na"] is not None:
            return rule["na"]
        return '""' if rule["quote"] else "NA"  # quoted files write missing values as ""
    if isinstance(value, bool):
        text = ("1" if value else "0") if rule.get("bool") == "01" else str(value)
    elif isinstance(value, (int, float)) and float(value).is_integer():
        text = str(int(value))
    else:
        text = str(value)
    return '"' + text.replace('"', '""') + '"' if rule["quote"] else text


def load_saturation_templates():
    """Read the ablation templates from src/run_sensitivity_saturation.py without running it."""
    import ast
    source = (ROOT / "src" / "run_sensitivity_saturation.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "update"
                and node.args and isinstance(node.args[0], ast.Dict)):
            templates = ast.literal_eval(node.args[0])
            if any(str(k).startswith("saturation_") for k in templates):
                return templates
    raise RuntimeError("Could not find the saturation templates in run_sensitivity_saturation.py")


def sensitivity_columns(template, row, persona_generator):
    """Rebuild the sensitivity_* columns exactly as src/base.py writes them."""
    cols = {k: None for k in ["sensitivity_value", "sensitivity_ideology", "sensitivity_party",
                              "sensitivity_gender", "sensitivity_income", "sensitivity_region",
                              "sensitivity_race", "sensitivity_education", "sensitivity_age"]}
    if not template.startswith("sensitivity_"):
        return cols
    kind = template.replace("sensitivity_", "").split("_")[0]
    m = persona_generator.map_demographic_value
    getters = {
        "political": {"sensitivity_ideology": "ideology", "sensitivity_party": "party_w_leaners"},
        "gender": {"sensitivity_gender": "gender"},
        "income": {"sensitivity_income": "income_category"},
        "region": {"sensitivity_region": "region4"},
        "race": {"sensitivity_race": "race"},
        "education": {"sensitivity_education": "educ_category"},
        "age": {"sensitivity_age": "age"},
    }
    if kind not in getters:
        return cols
    for col, var in getters[kind].items():
        cols[col] = to_int(row.get(var))
    if kind == "political":
        cols["sensitivity_value"] = (f"{m('ideology', to_int(row.get('ideology')))}, "
                                     f"{m('party_w_leaners', to_int(row.get('party_w_leaners')))}")
    elif kind == "age":
        cols["sensitivity_value"] = f"{to_int(row.get('age'))} years old" if row.get("age") else "unknown age"
    else:
        var = list(getters[kind].values())[0]
        cols["sensitivity_value"] = m(var, to_int(row.get(var)))
    return cols


def load_ccam(path, behaviour):
    """Load the survey data the way the pipeline did under pandas 2 or pandas 3."""
    loader = object.__new__(SurveyReplicator)
    df = pd.read_csv(path, low_memory=False)
    text_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) in ("str", "string")]
    for c in text_cols:  # plain Python strings, as pandas 2 held them
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    if behaviour == "pandas2":  # the pipeline's cleaning converts these columns to numbers
        for c in loader._detect_numeric_columns(df):
            df[c] = loader._safe_numeric_conversion(df[c], c)
    elif behaviour != "pandas3":  # pandas 3 reads them as "str", which the cleaning skips
        raise ValueError(f"unknown loader behaviour {behaviour}")
    return {to_int(cid): row for cid, row in zip(df["case_ID"], df.to_dict("records"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ccam", default=str(ROOT / "data" / "climate_survey_sample.csv"),
                        help="CCAM survey data as CSV (default: data/climate_survey_sample.csv)")
    parser.add_argument("--results", default=str(ROOT / "results"), help="expanded results folder")
    parser.add_argument("--out", default=None, help="write rebuilt files here instead of in place")
    parser.add_argument("--only", default="*", help="restore only files matching this pattern")
    parser.add_argument("--match", choices=["recompute", "empty"], default="recompute",
                        help="recompute match from the restored columns (default) or leave it empty")
    args = parser.parse_args()

    results = Path(args.results)
    out = Path(args.out) if args.out else results
    spec = json.loads((results / "restore_spec.json").read_text())
    ccam = {}  # survey data by loader behaviour, loaded on first use

    config = ConfigManager(str(ROOT / "config"))
    persona_config = config.load_config("personas")
    personas = PersonaGenerator(config.load_config("demographics"), persona_config)
    personas.templates.update(load_saturation_templates())
    questions = QuestionManager(config.load_config("questions"), persona_config)
    # Compile each template once instead of once per row.
    for env in (personas.jinja_env, questions.jinja_env):
        env.from_string = functools.lru_cache(maxsize=None)(env.from_string)
    persona_cache = {}

    for name, info in spec.items():
        if not fnmatch.fnmatch(name, args.only):
            continue
        header = [unquote(h) for h in info["header"]]
        dropped = info["dropped"]
        drop_idx = {rule["index"] for rule in dropped.values()}
        kept_names = [h for i, h in enumerate(header) if i not in drop_idx]
        text = (results / name).read_text(encoding="utf-8")
        recs = list(raw_records(text))
        assert [unquote(h) for h in recs[0][0]] == kept_names, f"{name}: unexpected columns"

        behaviour = info.get("loader", "pandas2")
        if behaviour not in ccam:
            ccam[behaviour] = load_ccam(args.ccam, behaviour)
        ccam_by_id = ccam[behaviour]

        lines = [",".join(info["header"]) + recs[0][1]]
        missing_ids = set()
        for kept, eol in recs[1:]:
            k = dict(zip(kept_names, kept))
            case_id = to_int(unquote(k["case_id"]))
            question = unquote(k["question"])
            template = unquote(k["persona_template"])
            llm = unquote(k["llm_response_numeric"])
            llm = None if k["llm_response_numeric"] in MISSING else to_int(llm)
            row = ccam_by_id.get(case_id)
            if row is None:
                missing_ids.add(case_id)
                row = {}
            human = row.get(question)
            human = None if human is None or (not isinstance(human, str) and pd.isna(human)) else human
            match = None
            if args.match == "recompute" and llm is not None and human is not None:
                match = llm == human
            values = {"human_response": human, "match": match}
            for col in dropped:
                if col.startswith("demo_"):
                    values[col] = row.get(col[len("demo_"):])
            values.update(sensitivity_columns(template, row, personas))
            key = (behaviour, case_id, template)
            if key not in persona_cache:
                persona_cache[key] = personas.generate_persona(pd.Series(row), template, None)
            persona = persona_cache[key]
            values["persona"] = persona
            values["prompt"] = questions.create_question_prompt(persona, question, False)

            fields, it = [], iter(kept)
            for i, col in enumerate(header):
                fields.append(fmt(values[col], dropped[col]) if i in drop_idx else next(it))
            lines.append(",".join(fields) + eol)

        if missing_ids:
            raise SystemExit(f"{name}: {len(missing_ids)} case_id values not found in {args.ccam}")
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(lines), encoding="utf-8", newline="")
        print(f"restored {name} ({len(recs) - 1} rows)")


if __name__ == "__main__":
    main()
