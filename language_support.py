import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple


@dataclass
class CodeElement:
    code: str
    element_type: str
    line_start: int
    line_end: int
    metadata: Dict = field(default_factory=dict)


class LanguageParser(ABC):
    @abstractmethod
    def parse_methods(self, source: str, source_lines: List[str], filepath: str) -> List[CodeElement]:
        pass

    @abstractmethod
    def parse_conditions(self, source: str, source_lines: List[str], filepath: str) -> List[CodeElement]:
        pass

    @abstractmethod
    def get_file_extensions(self) -> List[str]:
        pass

    @abstractmethod
    def get_name(self) -> str:
        pass


LONG_METHOD_THRESHOLD = 30
COMPLEX_CONDITION_THRESHOLD = 3


def _get_node_text_from_lines(source_lines: List[str], start_line: int, end_line: int) -> str:
    return "\n".join(source_lines[start_line - 1:end_line])


class PythonParser(LanguageParser):
    def get_name(self) -> str:
        return "python"

    def get_file_extensions(self) -> List[str]:
        return [".py"]

    def parse_methods(self, source: str, source_lines: List[str], filepath: str) -> List[CodeElement]:
        import ast
        elements = []
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return elements

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                line_start = node.lineno
                line_end = getattr(node, 'end_lineno', node.lineno)
                code = _get_node_text_from_lines(source_lines, line_start, line_end)
                line_count = line_end - line_start + 1
                elements.append(CodeElement(
                    code=code,
                    element_type="method",
                    line_start=line_start,
                    line_end=line_end,
                    metadata={
                        "smell_type": "long_method",
                        "line_count": line_count,
                        "file": filepath,
                        "function_name": node.name,
                        "is_smell": line_count >= LONG_METHOD_THRESHOLD,
                    },
                ))
        return elements

    def parse_conditions(self, source: str, source_lines: List[str], filepath: str) -> List[CodeElement]:
        import ast
        elements = []
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return elements

        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                test = node.test
                logical_count = sum(1 for c in ast.walk(test) if isinstance(c, (ast.And, ast.Or)))
                comparison_count = sum(
                    len(c.ops) for c in ast.walk(test) if isinstance(c, ast.Compare)
                )
                complexity = logical_count + comparison_count

                try:
                    condition_text = ast.unparse(test)
                except Exception:
                    condition_text = source_lines[node.lineno - 1].strip()

                line_start = node.lineno
                line_end = getattr(node, 'end_lineno', node.lineno)
                code = _get_node_text_from_lines(source_lines, line_start, line_end)

                elements.append(CodeElement(
                    code=code,
                    element_type="condition",
                    line_start=line_start,
                    line_end=line_end,
                    metadata={
                        "smell_type": "complex_condition",
                        "file": filepath,
                        "condition_text": condition_text,
                        "complexity_score": complexity,
                        "logical_ops": logical_count,
                        "comparisons": comparison_count,
                        "is_smell": complexity >= COMPLEX_CONDITION_THRESHOLD,
                    },
                ))
        return elements


class JavaParser(LanguageParser):
    def get_name(self) -> str:
        return "java"

    def get_file_extensions(self) -> List[str]:
        return [".java"]

    def _count_bracket_depth(self, line: str) -> int:
        depth = 0
        in_string = False
        string_char = None
        for ch in line:
            if in_string:
                if ch == string_char:
                    in_string = False
            elif ch in ('"', "'"):
                in_string = True
                string_char = ch
            elif ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
        return depth

    def _find_matching_brace(self, source_lines: List[str], start_line: int,
                             start_col: int = 0) -> int:
        depth = 0
        found_open = False
        for i in range(start_line - 1, len(source_lines)):
            line = source_lines[i]
            col = start_col if i == start_line - 1 else 0
            for j in range(col, len(line)):
                ch = line[j]
                if ch == '"' or ch == "'":
                    j += 1
                    while j < len(line) and line[j] != ch:
                        if line[j] == '\\':
                            j += 1
                        j += 1
                    continue
                if ch == '{':
                    depth += 1
                    found_open = True
                elif ch == '}':
                    depth -= 1
                    if found_open and depth == 0:
                        return i + 1
        return start_line

    def _find_if_end(self, source_lines: List[str], start_line: int) -> int:
        i = start_line - 1
        paren_depth = 0
        in_condition = False
        found_if = False
        while i < len(source_lines):
            line = source_lines[i]
            for ch in line:
                if ch == '(':
                    if not found_if:
                        in_condition = True
                        found_if = True
                    paren_depth += 1
                elif ch == ')':
                    paren_depth -= 1
                    if paren_depth == 0 and found_if:
                        in_condition = False
                        i += 1
                        if i < len(source_lines):
                            return i
                        break
            if not in_condition and found_if:
                break
            i += 1
        return start_line

    def _count_condition_complexity(self, condition_text: str) -> Tuple[int, int, int]:
        logical_count = len(re.findall(r'\&\&|\|\|', condition_text))
        comparison_count = len(re.findall(
            r'==|!=|<=|>=|<|>|instanceof', condition_text
        ))
        return logical_count + comparison_count, logical_count, comparison_count

    def _extract_java_condition(self, source_lines: List[str], start_line: int) -> str:
        i = start_line - 1
        if i >= len(source_lines):
            return ""
        line = source_lines[i]
        if_match = re.search(r'\bif\s*\(', line)
        if not if_match:
            return ""
        start = if_match.end()
        depth = 1
        chars = []
        j = start
        in_string = False
        string_char = None
        while i < len(source_lines):
            line_text = source_lines[i]
            while j < len(line_text):
                ch = line_text[j]
                if in_string:
                    if ch == string_char and line_text[j - 1] != '\\':
                        in_string = False
                    j += 1
                    continue
                if ch in ('"', "'"):
                    in_string = True
                    string_char = ch
                    j += 1
                    continue
                if ch == '(':
                    depth += 1
                elif ch == ')':
                    depth -= 1
                    if depth == 0:
                        return ''.join(chars)
                chars.append(ch)
                j += 1
            i += 1
            j = 0
        return ''.join(chars)

    def parse_methods(self, source: str, source_lines: List[str], filepath: str) -> List[CodeElement]:
        elements = []
        method_pattern = re.compile(
            r'^[\s]*'
            r'(?:(?:public|private|protected|static|final|synchronized|abstract|native|strictfp)\s+)*'
            r'(?:<[^>]+>\s+)?'
            r'(?:[\w<>\[\],\s]+\s+)?'
            r'(\w+)\s*\([^)]*\)\s*'
            r'(?:throws\s+[\w,\s]+)?\s*'
            r'\{'
        )
        i = 0
        while i < len(source_lines):
            line = source_lines[i]
            match = method_pattern.match(line)
            if match:
                method_name = match.group(1)
                if method_name in ('if', 'for', 'while', 'switch', 'catch', 'synchronized'):
                    i += 1
                    continue
                line_start = i + 1
                brace_line = i
                brace_col = line.rfind('{')
                line_end = self._find_matching_brace(source_lines, line_start, brace_col)
                code = _get_node_text_from_lines(source_lines, line_start, line_end)
                line_count = line_end - line_start + 1
                elements.append(CodeElement(
                    code=code,
                    element_type="method",
                    line_start=line_start,
                    line_end=line_end,
                    metadata={
                        "smell_type": "long_method",
                        "line_count": line_count,
                        "file": filepath,
                        "function_name": method_name,
                        "is_smell": line_count >= LONG_METHOD_THRESHOLD,
                    },
                ))
                i = line_end
            else:
                i += 1
        return elements

    def parse_conditions(self, source: str, source_lines: List[str], filepath: str) -> List[CodeElement]:
        elements = []
        if_pattern = re.compile(r'^[\s]*\bif\s*\(')
        i = 0
        while i < len(source_lines):
            line = source_lines[i]
            if if_pattern.match(line):
                line_start = i + 1
                condition_text = self._extract_java_condition(source_lines, line_start)
                if condition_text:
                    complexity, logical_count, comparison_count = \
                        self._count_condition_complexity(condition_text)
                else:
                    complexity, logical_count, comparison_count = 0, 0, 0

                line_end = self._find_matching_brace(source_lines, line_start)
                if line_end == line_start:
                    line_end = line_start + 1
                code = _get_node_text_from_lines(source_lines, line_start, line_end)

                elements.append(CodeElement(
                    code=code,
                    element_type="condition",
                    line_start=line_start,
                    line_end=line_end,
                    metadata={
                        "smell_type": "complex_condition",
                        "file": filepath,
                        "condition_text": condition_text,
                        "complexity_score": complexity,
                        "logical_ops": logical_count,
                        "comparisons": comparison_count,
                        "is_smell": complexity >= COMPLEX_CONDITION_THRESHOLD,
                    },
                ))
                i = line_end
            else:
                i += 1
        return elements


PARSERS = {
    "python": PythonParser(),
    "java": JavaParser(),
}


def get_parser(language: str) -> LanguageParser:
    language = language.lower().strip()
    if language not in PARSERS:
        raise ValueError(
            f"Unsupported language: {language}. "
            f"Supported: {list(PARSERS.keys())}"
        )
    return PARSERS[language]


def get_supported_languages() -> List[str]:
    return list(PARSERS.keys())


def scan_language_files(root_dir: str, language: str) -> List[str]:
    parser = get_parser(language)
    extensions = parser.get_file_extensions()
    files = []
    import os
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            for ext in extensions:
                if fname.endswith(ext):
                    files.append(os.path.join(dirpath, fname))
                    break
    return files
