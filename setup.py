from setuptools import setup, find_packages

setup(
    name="codesmell-detector",
    version="0.2.0",
    description="代码异味检测工具 - 基于 CodeBERT 微调 (支持 Python 和 Java)",
    packages=find_packages(),
    py_modules=["data_generator", "train", "detector", "demo",
                "preprocess", "language_support"],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "datasets>=2.13.0",
        "accelerate>=0.20.0",
        "click>=8.1.0",
        "tqdm>=4.65.0",
        "scikit-learn>=1.2.0",
    ],
    extras_require={
        "java": ["javalang>=0.13.0"],
    },
    entry_points={
        "console_scripts": [
            "codesmell=detector:main",
        ],
    },
)
