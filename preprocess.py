import io
import re
import tokenize
from typing import Tuple


def _get_string_placeholder(token_string: str) -> str:
    stripped = token_string.strip()
    if stripped.startswith('"""') or stripped.startswith("'''"):
        quote = stripped[:3]
        return quote + "STR" + quote
    elif stripped.startswith('f"""') or stripped.startswith("f'''"):
        quote = stripped[:4]
        return quote + "STR" + quote[1:]
    elif stripped.startswith('f"') or stripped.startswith("f'"):
        prefix = stripped[:2]
        quote = stripped[1]
        return prefix + "STR" + quote
    elif stripped.startswith('r"""') or stripped.startswith("r'''"):
        quote = stripped[:4]
        return quote + "STR" + quote[1:]
    elif stripped.startswith('r"') or stripped.startswith("r'"):
        prefix = stripped[:2]
        quote = stripped[1]
        return prefix + "STR" + quote
    elif stripped.startswith('b"""') or stripped.startswith("b'''"):
        quote = stripped[:4]
        return quote + "STR" + quote[1:]
    elif stripped.startswith('b"') or stripped.startswith("b'"):
        prefix = stripped[:2]
        quote = stripped[1]
        return prefix + "STR" + quote
    elif stripped.startswith('"') or stripped.startswith("'"):
        quote = stripped[0]
        return quote + "STR" + quote
    else:
        return '"STR"'


def clean_code(source: str, remove_comments: bool = True,
               replace_strings: bool = True) -> str:
    if not source:
        return source

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except tokenize.TokenError:
        return source

    result_parts = []
    prev_end = (1, 0)

    for tok in tokens:
        tok_type, tok_string, start, end, _ = tok

        if tok_type == tokenize.COMMENT and remove_comments:
            continue
        elif tok_type == tokenize.STRING and replace_strings:
            placeholder = _get_string_placeholder(tok_string)
            row_offset = start[0] - prev_end[0]
            if row_offset > 0:
                col_offset = start[1]
            else:
                col_offset = start[1] - prev_end[1]
            if row_offset > 0:
                result_parts.append('\n' * row_offset)
                result_parts.append(' ' * col_offset)
            elif col_offset > 0:
                result_parts.append(' ' * col_offset)
            result_parts.append(placeholder)
            prev_end = (end[0], end[1] - len(tok_string) + len(placeholder))
            continue
        elif tok_type == tokenize.ENCODING or tok_type == tokenize.ENDMARKER:
            continue

        if start[0] != prev_end[0]:
            result_parts.append('\n' * (start[0] - prev_end[0]))
            result_parts.append(' ' * start[1])
        elif start[1] > prev_end[1]:
            result_parts.append(' ' * (start[1] - prev_end[1]))

        result_parts.append(tok_string)
        prev_end = end

    cleaned = ''.join(result_parts)
    cleaned_lines = []
    for line in cleaned.split('\n'):
        stripped = line.rstrip()
        if stripped.strip() != '':
            cleaned_lines.append(stripped)
        else:
            cleaned_lines.append('')

    return '\n'.join(cleaned_lines)


def clean_code_preserve_comments(source: str) -> str:
    return clean_code(source, remove_comments=True, replace_strings=True)


def remove_comments_only(source: str) -> str:
    return clean_code(source, remove_comments=True, replace_strings=False)


def replace_strings_only(source: str) -> str:
    return clean_code(source, remove_comments=False, replace_strings=True)


def clean_java_code(source: str, remove_comments: bool = True,
                    replace_strings: bool = True) -> str:
    if not source:
        return source

    result = source
    if remove_comments:
        result = re.sub(r'//[^\n]*', '', result)
        result = re.sub(r'/\*.*?\*/', '', result, flags=re.DOTALL)

    if replace_strings:
        result = re.sub(r'"(?:\\.|[^"\\])*"', '"STR"', result)
        result = re.sub(r"'(?:\\.|[^'\\])*'", "'STR'", result)

    cleaned_lines = []
    for line in result.split('\n'):
        stripped = line.rstrip()
        if stripped.strip() != '':
            cleaned_lines.append(stripped)
        else:
            cleaned_lines.append('')

    return '\n'.join(cleaned_lines)


def clean_code_by_language(source: str, language: str) -> str:
    if language.lower() == 'java':
        return clean_java_code(source)
    return clean_code(source)
