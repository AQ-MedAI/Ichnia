# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0

from setuptools import find_namespace_packages, setup

setup(
    name="ichnia",
    version="0.1.0",
    packages=find_namespace_packages(include=["agentic", "agentic.*", "recipe", "recipe.*", "rollout_runtime", "rollout_runtime.*"]),
    include_package_data=True,
    package_data={
        "agentic": ["config/*.yaml", "model_assets/*.yaml"],
        "recipe.web_search": ["configs/*.yaml"],
        "recipe.wide_search": ["configs/*.yaml"],
    },
    install_requires=[
        "aiofiles",
        "httpx",
        "json-repair",
        "jsonschema",
        "openai>=1.0",
        "pydantic>=2.0",
        "pyyaml",
    ],
    extras_require={
        "dev": ["pre-commit", "pytest", "ruff"],
        "dashboard": ["altair", "pandas", "plotly", "streamlit"],
        "inference": ["datasets", "huggingface-hub", "pandas", "tqdm", "transformers"],
        "deployment": ["aiohttp", "psutil", "requests", "datasets", "huggingface-hub", "pandas", "tqdm", "transformers"],
        "serving": ["vllm; sys_platform == 'linux'"],
        "sandbox": ["e2b-code-interpreter"],
        "wide_search": ["dateparser", "numpy", "pandas"],
    },
    python_requires=">=3.12",
    description="Extensible runtime and trajectory-collection framework for long-horizon AI agents.",
    license="Apache-2.0",
    author="Ichnia Team",
    url="https://github.com/Ichnia/Ichnia",
    project_urls={
        "Documentation": "https://github.com/Ichnia/Ichnia#documentation",
        "Technical Report": "https://github.com/Ichnia/Ichnia",
    },
)
