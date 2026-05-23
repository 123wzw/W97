import json
import os
import sys
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional

import click
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from language_support import (
    get_parser,
    get_supported_languages,
    CodeElement,
    LONG_METHOD_THRESHOLD,
    COMPLEX_CONDITION_THRESHOLD,
)
from preprocess import clean_code_by_language


DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "model"
)
MAX_LENGTH = 512
BATCH_SIZE = 32
SMELL_LABELS = {1: "long_method", 3: "complex_condition"}
SMELL_NAMES = {
    "long_method": "长方法 (Long Method)",
    "complex_condition": "复杂条件 (Complex Condition)",
}


@dataclass
class SmellFinding:
    file: str
    smell_type: str
    smell_name: str
    line_start: int
    line_end: int
    confidence: float
    code_snippet: str = ""
    extra_info: Dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass
class Candidate:
    code: str
    category: str
    line_start: int
    line_end: int
    extra: Dict = field(default_factory=dict)
    raw_code: str = ""


def _element_to_candidate(
    element: CodeElement, language: str, filepath: str
) -> Candidate:
    raw_code = element.code
    cleaned_code = clean_code_by_language(raw_code, language)
    extra = dict(element.metadata)
    extra["file"] = filepath
    return Candidate(
        code=cleaned_code,
        category=element.element_type,
        line_start=element.line_start,
        line_end=element.line_end,
        extra=extra,
        raw_code=raw_code,
    )


def extract_candidates(filepath: str, language: str) -> List[Candidate]:
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            source = f.read()
        source_lines = source.splitlines()
    except (IOError, OSError) as e:
        print(f"Warning: Cannot read {filepath}: {e}", file=sys.stderr)
        return []

    parser = get_parser(language)
    try:
        method_elements = parser.parse_methods(source, source_lines, filepath)
        condition_elements = parser.parse_conditions(source, source_lines, filepath)
    except Exception as e:
        print(f"Warning: Cannot parse {filepath}: {e}", file=sys.stderr)
        return []

    candidates = []
    for elem in method_elements:
        candidates.append(_element_to_candidate(elem, language, filepath))
    for elem in condition_elements:
        candidates.append(_element_to_candidate(elem, language, filepath))

    return candidates


def classify_candidates(
    candidates: List[Candidate],
    model,
    tokenizer,
    device,
    batch_size: int = BATCH_SIZE,
    confidence_threshold: float = 0.5,
) -> List[SmellFinding]:
    if not candidates:
        return []

    findings = []

    for i in range(0, len(candidates), batch_size):
        batch = candidates[i:i + batch_size]
        codes = [c.code for c in batch]

        encodings = tokenizer(
            codes,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        encodings = {k: v.to(device) for k, v in encodings.items()}

        with torch.no_grad():
            outputs = model(**encodings)
            probs = torch.softmax(outputs.logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

        for j, candidate in enumerate(batch):
            pred_label = preds[j].item()
            confidence = probs[j][pred_label].item()

            if pred_label in SMELL_LABELS and confidence >= confidence_threshold:
                smell_type = SMELL_LABELS[pred_label]

                if smell_type == "long_method" and candidate.category != "method":
                    continue
                if smell_type == "complex_condition" and candidate.category != "condition":
                    continue

                snippet_source = candidate.raw_code if candidate.raw_code else candidate.code
                snippet_lines = snippet_source.split('\n')[:5]
                snippet = "\n".join(snippet_lines)
                if len(snippet_source.split('\n')) > 5:
                    snippet += "\n..."

                findings.append(SmellFinding(
                    file=candidate.extra.get("file", ""),
                    smell_type=smell_type,
                    smell_name=SMELL_NAMES[smell_type],
                    line_start=candidate.line_start,
                    line_end=candidate.line_end,
                    confidence=round(confidence, 4),
                    code_snippet=snippet,
                    extra_info=candidate.extra,
                ))

    return findings


def detect_smells_in_file(
    filepath: str,
    model,
    tokenizer,
    device,
    language: str,
    confidence_threshold: float = 0.5,
) -> List[SmellFinding]:
    candidates = extract_candidates(filepath, language)
    findings = classify_candidates(
        candidates, model, tokenizer, device,
        confidence_threshold=confidence_threshold,
    )
    findings.sort(key=lambda f: (f.line_start, f.smell_type))
    return findings


def detect_smells_in_dir(
    dirpath: str,
    model,
    tokenizer,
    device,
    language: str,
    confidence_threshold: float = 0.5,
    recursive: bool = True,
) -> List[SmellFinding]:
    parser = get_parser(language)
    extensions = parser.get_file_extensions()
    code_files = []
    if recursive:
        for dp, _, fnames in os.walk(dirpath):
            for fn in fnames:
                for ext in extensions:
                    if fn.endswith(ext):
                        code_files.append(os.path.join(dp, fn))
                        break
    else:
        for fn in os.listdir(dirpath):
            for ext in extensions:
                if fn.endswith(ext):
                    code_files.append(os.path.join(dirpath, fn))
                    break

    all_findings = []
    for fp in sorted(code_files):
        findings = detect_smells_in_file(
            fp, model, tokenizer, device, language, confidence_threshold
        )
        all_findings.extend(findings)

    return all_findings


def format_findings_text(findings: List[SmellFinding]) -> str:
    if not findings:
        return "未检测到代码异味。"

    lines = []
    lines.append("=" * 70)
    lines.append(f"检测到 {len(findings)} 个代码异味")
    lines.append("=" * 70)

    by_file: Dict[str, List[SmellFinding]] = {}
    for f in findings:
        by_file.setdefault(f.file, []).append(f)

    for filepath, file_findings in sorted(by_file.items()):
        lines.append(f"\n📄 文件: {filepath}")
        lines.append("-" * 50)

        for f in file_findings:
            lines.append(f"  ⚠️  {f.smell_name}")
            lines.append(f"      位置: 第 {f.line_start}-{f.line_end} 行")
            lines.append(f"      置信度: {f.confidence:.2%}")

            if f.smell_type == "long_method":
                lc = f.extra_info.get("line_count", "?")
                lines.append(f"      方法名: {f.extra_info.get('function_name', '?')}")
                lines.append(f"      行数: {lc}")
            elif f.smell_type == "complex_condition":
                lines.append(f"      条件复杂度: {f.extra_info.get('complexity_score', '?')}")
                lines.append(f"      条件表达式: {f.extra_info.get('condition_text', '?')}")

            if f.code_snippet:
                lines.append(f"      代码片段:")
                for sl in f.code_snippet.split('\n'):
                    lines.append(f"        | {sl}")
            lines.append("")

    return "\n".join(lines)


def format_findings_json(findings: List[SmellFinding]) -> str:
    data = [f.to_dict() for f in findings]
    return json.dumps(data, ensure_ascii=False, indent=2)


@click.command()
@click.argument(
    "path",
    type=click.Path(exists=True, dir_okay=True, file_okay=True),
)
@click.option(
    "--model", "model_path",
    type=click.Path(file_okay=False, dir_okay=True),
    default=DEFAULT_MODEL_PATH,
    help=f"模型目录路径 (默认: {DEFAULT_MODEL_PATH})",
)
@click.option(
    "--lang", "--language", "language",
    type=click.Choice(get_supported_languages(), case_sensitive=False),
    default="python",
    help="代码语言: python 或 java (默认: python)",
)
@click.option(
    "--confidence", "-c",
    type=click.FloatRange(0.0, 1.0),
    default=0.5,
    help="置信度阈值 (默认: 0.5)",
)
@click.option(
    "--recursive/--no-recursive",
    default=True,
    help="是否递归扫描子目录 (默认: 递归)",
)
@click.option(
    "--format", "output_format",
    type=click.Choice(["text", "json"], case_sensitive=False),
    default="text",
    help="输出格式: text 或 json (默认: text)",
)
@click.option(
    "--output", "-o",
    type=click.Path(dir_okay=False, file_okay=True),
    default=None,
    help="将结果写入文件 (默认: 输出到控制台)",
)
def main(path, model_path, language, confidence, recursive, output_format, output):
    """代码异味检测工具 - 检测长方法和复杂条件异味"""

    if not os.path.isdir(model_path):
        click.echo(
            f"错误: 模型目录不存在: {model_path}\n"
            f"请先使用 train.py 训练模型，或通过 --model 指定模型路径。",
            err=True,
        )
        sys.exit(1)

    click.echo(f"加载模型: {model_path}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
    except Exception as e:
        click.echo(f"错误: 无法加载模型: {e}", err=True)
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    click.echo(f"使用设备: {device}")
    click.echo(f"目标语言: {language.upper()}")
    click.echo(f"置信度阈值: {confidence:.0%}")
    click.echo("")

    if os.path.isfile(path):
        findings = detect_smells_in_file(
            path, model, tokenizer, device, language, confidence
        )
    else:
        findings = detect_smells_in_dir(
            path, model, tokenizer, device, language, confidence, recursive
        )

    if output_format == "json":
        result_text = format_findings_json(findings)
    else:
        result_text = format_findings_text(findings)

    if output:
        with open(output, 'w', encoding='utf-8') as f:
            f.write(result_text)
        click.echo(f"结果已写入: {output}")
    else:
        click.echo(result_text)

    if findings:
        click.echo("")
        click.echo(f"共检测到 {len(findings)} 个代码异味。")
    else:
        click.echo("未检测到代码异味。")


if __name__ == "__main__":
    main()
