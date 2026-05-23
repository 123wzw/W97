import json
import os
from typing import List, Dict, Optional

from language_support import (
    get_parser,
    scan_language_files,
    get_supported_languages,
    LONG_METHOD_THRESHOLD,
    COMPLEX_CONDITION_THRESHOLD,
)
from preprocess import clean_code_by_language


def _element_to_sample(element, language: str) -> Dict:
    cleaned_code = clean_code_by_language(element.code, language)
    return {
        "code": cleaned_code,
        "label": 1 if element.metadata.get("is_smell", False) else 0,
        "smell_type": element.metadata["smell_type"],
        "line_start": element.line_start,
        "line_end": element.line_end,
        "file": element.metadata.get("file", ""),
        "function_name": element.metadata.get("function_name", ""),
        "line_count": element.metadata.get("line_count", 0),
        "condition_text": element.metadata.get("condition_text", ""),
        "complexity_score": element.metadata.get("complexity_score", 0),
        "logical_ops": element.metadata.get("logical_ops", 0),
        "comparisons": element.metadata.get("comparisons", 0),
    }


def process_file(filepath: str, language: str = "python") -> List[Dict]:
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            source = f.read()
        source_lines = source.splitlines()
    except (IOError, OSError):
        return []

    parser = get_parser(language)
    method_elements = parser.parse_methods(source, source_lines, filepath)
    condition_elements = parser.parse_conditions(source, source_lines, filepath)

    samples = []
    for elem in method_elements:
        samples.append(_element_to_sample(elem, language))
    for elem in condition_elements:
        samples.append(_element_to_sample(elem, language))
    return samples


def scan_directory(root_dir: str, language: str = "python") -> List[str]:
    return scan_language_files(root_dir, language)


def generate_dataset(
    source_dir: str,
    output_path: str,
    language: str = "python",
    max_samples_per_type: Optional[int] = None,
) -> Dict:
    py_files = scan_directory(source_dir, language)
    print(f"Found {len(py_files)} {language.upper()} files in {source_dir}")

    all_samples = []
    long_method_count = 0
    complex_condition_count = 0

    for i, filepath in enumerate(py_files):
        samples = process_file(filepath, language)
        for s in samples:
            if s["smell_type"] == "long_method" and s["label"] == 1:
                long_method_count += 1
            elif s["smell_type"] == "complex_condition" and s["label"] == 1:
                complex_condition_count += 1
        all_samples.extend(samples)

        if (i + 1) % 500 == 0:
            print(f"  Processed {i + 1}/{len(py_files)} files...")

    print(f"Total samples: {len(all_samples)}")
    print(f"  Long method (smell): {long_method_count}")
    print(f"  Complex condition (smell): {complex_condition_count}")

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for sample in all_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"Dataset saved to: {output_path}")

    return {
        "language": language,
        "total_files": len(py_files),
        "total_samples": len(all_samples),
        "long_method_smell": long_method_count,
        "complex_condition_smell": complex_condition_count,
    }


def generate_dataset_from_files(
    file_paths: List[str],
    output_path: str,
    language: str = "python",
) -> Dict:
    all_samples = []
    long_method_count = 0
    complex_condition_count = 0

    for i, filepath in enumerate(file_paths):
        samples = process_file(filepath, language)
        for s in samples:
            if s["smell_type"] == "long_method" and s["label"] == 1:
                long_method_count += 1
            elif s["smell_type"] == "complex_condition" and s["label"] == 1:
                complex_condition_count += 1
        all_samples.extend(samples)

        if (i + 1) % 500 == 0:
            print(f"  Processed {i + 1}/{len(file_paths)} files...")

    print(f"Total samples: {len(all_samples)}")
    print(f"  Long method (smell): {long_method_count}")
    print(f"  Complex condition (smell): {complex_condition_count}")

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for sample in all_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"Dataset saved to: {output_path}")

    return {
        "language": language,
        "total_files": len(file_paths),
        "total_samples": len(all_samples),
        "long_method_smell": long_method_count,
        "complex_condition_smell": complex_condition_count,
    }
