import polars as pl
from sklearn import datasets


def main():
    # Load the iris dataset from sklearn
    iris = datasets.load_iris()

    # Create a polars DataFrame from the sklearn dataset
    df = pl.DataFrame({
        'sepal_length': iris.data[:, 0],
        'sepal_width': iris.data[:, 1],
        'petal_length': iris.data[:, 2],
        'petal_width': iris.data[:, 3],
        'target': iris.target
    })

    # Map target numbers to species names
    species_map = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
    df = df.with_columns(
        pl.col('target').map_elements(lambda x: species_map[x]).alias('species')
    )

    print("=" * 70)
    print("IRIS DATASET - EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    # 1. Dataset Overview
    print("\n1. DATASET OVERVIEW")
    print("-" * 70)
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"\nFirst 5 rows:")
    print(df.head())

    # 2. Data Types and Info
    print("\n2. DATA TYPES AND INFO")
    print("-" * 70)
    print(f"Schema:\n{df.schema}")
    
    # Check for null values
    null_counts = df.null_count()
    print(f"\nNull counts:\n{null_counts}")

    # 3. Descriptive Statistics
    print("\n3. DESCRIPTIVE STATISTICS")
    print("-" * 70)
    print(df.describe())

    # 4. Numeric Columns Statistics
    print("\n4. DETAILED NUMERIC STATISTICS")
    print("-" * 70)
    numeric_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    for col in numeric_cols:
        print(f"\n{col}:")
        print(f"  Mean: {df.select(pl.col(col).mean())[0, 0]:.4f}")
        print(f"  Median: {df.select(pl.col(col).median())[0, 0]:.4f}")
        print(f"  Std Dev: {df.select(pl.col(col).std())[0, 0]:.4f}")
        print(f"  Min: {df.select(pl.col(col).min())[0, 0]:.4f}")
        print(f"  Max: {df.select(pl.col(col).max())[0, 0]:.4f}")

    # 5. Target Variable Distribution
    print("\n5. TARGET VARIABLE DISTRIBUTION")
    print("-" * 70)
    species_counts = df.group_by('species').agg(pl.len().alias('count')).sort('count', descending=True)
    print(species_counts)

    # 6. Correlation Matrix
    print("\n6. CORRELATION MATRIX")
    print("-" * 70)
    correlation_matrix = df.select(numeric_cols).pearson_corr()
    print(correlation_matrix)

    # 7. Group Statistics by Species
    print("\n7. STATISTICS BY SPECIES")
    print("-" * 70)
    grouped_stats = df.group_by('species').agg([
        pl.col('sepal_length').mean().alias('sepal_length_mean'),
        pl.col('sepal_width').mean().alias('sepal_width_mean'),
        pl.col('petal_length').mean().alias('petal_length_mean'),
        pl.col('petal_width').mean().alias('petal_width_mean'),
        pl.len().alias('count')
    ])
    print(grouped_stats)

    # 8. Distribution Summary
    print("\n8. VALUE DISTRIBUTIONS")
    print("-" * 70)
    print(f"Unique species: {df.select('species').n_unique()[0, 0]}")
    for col in numeric_cols:
        unique_count = df.select(col).n_unique()[0, 0]
        print(f"Unique values in {col}: {unique_count}")


if __name__ == "__main__":
    main()
