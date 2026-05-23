import json
import os
import sys

from data_generator import generate_dataset_from_files, process_file
from language_support import get_supported_languages

SAMPLE_PYTHON = os.path.join(os.path.dirname(__file__), "sample_smells.py")
SAMPLE_JAVA = os.path.join(os.path.dirname(__file__), "sample_smells.java")
TRAIN_DIR = os.path.join(os.path.dirname(__file__), "data")


def demo_data_generation(language="python"):
    print("=" * 60)
    print(f"步骤 1: 生成 {language.upper()} 训练数据")
    print("=" * 60)

    sample_file = SAMPLE_PYTHON if language == "python" else SAMPLE_JAVA
    output_path = os.path.join(TRAIN_DIR, f"sample_dataset_{language}.jsonl")

    result = generate_dataset_from_files([sample_file], output_path, language)

    print(f"\n生成结果: {json.dumps(result, indent=2)}")

    samples = []
    with open(output_path, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line))

    print(f"\n样本预览 (前3条):")
    for s in samples[:3]:
        print(f"  类型: {s['smell_type']}, 标签: {s['label']}, "
              f"行: {s['line_start']}-{s['line_end']}")

    print(f"\n样本统计:")
    smell_count = sum(1 for s in samples if s['label'] == 1)
    clean_count = sum(1 for s in samples if s['label'] == 0)
    long_method_count = sum(1 for s in samples if s['smell_type'] == 'long_method')
    complex_condition_count = sum(1 for s in samples if s['smell_type'] == 'complex_condition')
    print(f"  总样本数: {len(samples)}")
    print(f"  有异味: {smell_count}")
    print(f"  无异味: {clean_count}")
    print(f"  长方法样本: {long_method_count}")
    print(f"  复杂条件样本: {complex_condition_count}")


def demo_detection_with_ast(language="python"):
    print("\n" + "=" * 60)
    print(f"步骤 2: {language.upper()} AST 启发式检测 (基线方法)")
    print("=" * 60)

    sample_file = SAMPLE_PYTHON if language == "python" else SAMPLE_JAVA
    results = process_file(sample_file, language)

    smells = [r for r in results if r['label'] == 1]
    print(f"\n检测到 {len(smells)} 个代码异味:")
    for s in smells:
        print(f"  [{s['smell_type']}: 第 {s['line_start']}-{s['line_end']} 行")
        if s['smell_type'] == 'long_method':
            print(f"    方法: {s.get('function_name', '?')}, 行数: {s.get('line_count', '?')}")
        else:
            cond_text = s.get('condition_text', '?')
            if len(cond_text) > 80:
                cond_text = cond_text[:80] + "..."
            print(f"    条件: {cond_text}")
            print(f"    复杂度得分: {s.get('complexity_score', '?')}")

    return results


def demo_model_training_info():
    print("\n" + "=" * 60)
    print("步骤 3: 模型训练说明")
    print("=" * 60)

    print(f"""
支持语言: {', '.join(get_supported_languages())}

要训练 CodeBERT 模型，请执行:

  # Python 代码
  python train.py --data data/sample_dataset_python.jsonl --output ./model_python --lang python

  # Java 代码
  python train.py --data data/sample_dataset_java.jsonl --output ./model_java --lang java

训练参数:
  --data        训练数据路径 (JSONL 格式)
  --output       模型输出目录
  --lang         目标语言 (python / java)
  --model         基础模型 (默认: microsoft/codebert-base)
  --epochs        训练轮数 (默认: 3)
  --batch-size    批大小 (默认: 16)
  --lr            学习率 (默认: 2e-5)
  --no-balance    禁用数据平衡
  --max-samples   最大样本数

训练完成后，使用检测器:

  # 检测 Python 文件
  python detector.py sample_smells.py --lang python

  # 检测 Java 文件
  python detector.py sample_smells.java --lang java

  # 检测整个目录
  python detector.py ./src --lang java --recursive

输出 JSON 格式:

  python detector.py sample_smells.py --lang python --format json

调整置信度阈值:

  python detector.py sample_smells.py --lang python --confidence 0.8
""")


def main():
    print("\n" + "=" * 60)
    print("  代码异味检测工具 - 端到端演示")
    print("=" * 60)
    print("  检测类型: 长方法 (Long Method)")
    print("            复杂条件 (Complex Condition)")
    print("  模型: CodeBERT (microsoft/codebert-base)")
    print(f"  支持语言: {', '.join(get_supported_languages())}")
    print("=" * 60)\n")

    for language in get_supported_languages():
        try:
            demo_data_generation(language)
        except Exception as e:
            print(f"数据生成失败 ({language}): {e}")
            import traceback
            traceback.print_exc()

        try:
            demo_detection_with_ast(language)
        except Exception as e:
            print(f"AST 检测失败 ({language}): {e}")
            import traceback
            traceback.print_exc()

    demo_model_training_info()

    print("\n" + "=" * 60)
    print("演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
