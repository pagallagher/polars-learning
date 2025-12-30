# Polars Learning Repository

A simple learning project to explore the [Polars](https://www.pola-rs.org/) data manipulation library in Python.

## Overview

This repository contains examples and exercises for learning Polars, a fast and expressive DataFrame library written in Rust. The project uses datasets from scikit-learn to practice common data manipulation and exploratory data analysis tasks.

## Getting Started

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) - Python package installer

### Installation

Clone the repository and install dependencies using uv:

```bash
cd polars-learning
uv sync
```

This will install all required packages in an isolated virtual environment.

## Project Structure

```
polars-learning/
├── main.py           # Main script with EDA examples
├── pyproject.toml    # Project configuration and dependencies
├── uv.lock          # Lock file for reproducible installs
└── README.md        # This file
```

## Dependencies

- **polars** (1.36.1) - Fast DataFrame library
- **scikit-learn** (1.8.0) - Machine learning datasets and tools

## Usage

Run the main script to perform exploratory data analysis on the Iris dataset:

The script demonstrates:
- Loading data from scikit-learn into Polars DataFrames
- Dataset overview and structure inspection
- Descriptive statistics
- Correlation analysis
- Grouping and aggregation
- Data exploration and visualization

## Learning Goals

- Understanding Polars API and syntax
- Data loading and transformation
- Exploratory Data Analysis (EDA) techniques
- Statistical operations in Polars
- Working with categorical and numeric data
- Comparing Polars performance and syntax with pandas

## Notes

The project uses the Iris dataset from scikit-learn as a simple, well-known dataset for learning purposes.

## References

- [Polars Documentation](https://docs.pola-rs.org/)
- [Polars GitHub](https://github.com/pola-rs/polars)
- [Scikit-learn Datasets](https://scikit-learn.org/stable/modules/datasets/)
