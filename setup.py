"""STARE installation script."""

from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).parent
LONG_DESCRIPTION = (ROOT / "README.md").read_text() if (ROOT / "README.md").exists() else ""
REQUIREMENTS = [
    line.strip()
    for line in (ROOT / "requirements.txt").read_text().splitlines()
    if line.strip() and not line.lstrip().startswith("#")
]

setup(
    name="stare",
    version="0.1.0",
    description=(
        "STARE: Step-wise Temporal Alignment & Red-teaming Engine for "
        "multi-modal toxicity attacks."
    ),
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    url="https://github.com/<your-org>/STARE",
    packages=find_packages(exclude=("scripts", "scripts.*", "configs", "tests")),
    python_requires=">=3.10",
    install_requires=REQUIREMENTS,
    extras_require={
        "dev": ["black==24.2.0", "pytest>=8", "ipython"],
    },
    classifiers=[
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
