"""
Cars24 Hyperlocal Marketplace - Exploratory Data Analysis (EDA)
Author: Siddharth Verma
Performs data sanitization, feature engineering, and statistical visualization.
"""

import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set visual styling
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.size": 11, "figure.autolayout": True})

PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)


def load_and_clean_data(csv_path: str = "Cars24_Lucknow_Dataset.csv") -> pd.DataFrame:
    """Loads raw scraped dataset, handles missing values, and sanitizes columns."""
    if not os.path.exists(csv_path):
        # Fallback if CSV is stored inside a data/ subfolder
        csv_path = os.path.join("data", "Cars24_Lucknow_Dataset.csv")

    print(f"[*] Ingesting raw dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    # 1. Clean KM_Driven: remove commas, 'km', whitespace -> float/int
    def clean_km(val):
        if pd.isna(val):
            return np.nan
        digits = re.sub(r"[^\d]", "", str(val))
        return float(digits) if digits else np.nan

    df["KM_Driven_Num"] = df["KM_Driven"].apply(clean_km)

    # 2. Clean Price: extract float value in Lakhs
    def clean_price(val):
        if pd.isna(val):
            return np.nan
        match = re.search(r"(\d+(?:\.\d+)?)", str(val).replace(",", ""))
        return float(match.group(1)) if match else np.nan

    df["Price_Lakh"] = df["Price"].apply(clean_price)

    # 3. Clean Year & Feature Engineer Vehicle Age
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df = df.dropna(subset=["Price_Lakh", "KM_Driven_Num", "Year"])
    df["Year"] = df["Year"].astype(int)
    df["Vehicle_Age"] = 2026 - df["Year"]

    # 4. Standardize Categorical Attributes
    df["Brand"] = df["Brand"].str.strip().str.title()
    df["Fuel_Type"] = df["Fuel_Type"].str.strip().str.upper()
    df["Transmission"] = df["Transmission"].str.strip().str.upper()

    print(f"[+] Data sanitization complete. Active structured records: {len(df)}")
    return df


def generate_summary_statistics(df: pd.DataFrame):
    """Prints numerical and categorical summaries to console."""
    print("\n" + "=" * 55)
    print("           DATASET SUMMARY STATISTICS              ")
    print("=" * 55)
    print(df[["Price_Lakh", "KM_Driven_Num", "Vehicle_Age"]].describe().round(2))
    print("\n--- Brand Frequency ---")
    print(df["Brand"].value_counts())
    print("\n--- Fuel Type Distribution ---")
    print(df["Fuel_Type"].value_counts())
    print("\n--- Transmission Distribution ---")
    print(df["Transmission"].value_counts())
    print("=" * 55 + "\n")


def plot_univariate_distributions(df: pd.DataFrame):
    """Plots univariate distributions: Price, Kilometers Driven, and Vehicle Age."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Price Distribution
    sns.histplot(df["Price_Lakh"], kde=True, ax=axes[0], color="#2563EB", bins=15)
    axes[0].set_title("Marketplace Price Distribution", fontweight="bold")
    axes[0].set_xlabel("Listing Price (₹ Lakhs)")
    axes[0].set_ylabel("Vehicle Count")

    # 2. Mileage Distribution
    sns.histplot(df["KM_Driven_Num"] / 1000, kde=True, ax=axes[1], color="#059669", bins=15)
    axes[1].set_title("Odometer Reading Distribution", fontweight="bold")
    axes[1].set_xlabel("Distance Driven ('000s km)")
    axes[1].set_ylabel("Vehicle Count")

    # 3. Manufacturing Year Distribution
    sns.countplot(data=df, x="Year", ax=axes[2], palette="Blues_d")
    axes[2].set_title("Inventory by Manufacturing Year", fontweight="bold")
    axes[2].set_xlabel("Model Year")
    axes[2].set_ylabel("Vehicle Count")

    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, "01_univariate_distributions.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[+] Saved: {save_path}")


def plot_categorical_counts(df: pd.DataFrame):
    """Plots market volume by Manufacturer Brand and Fuel / Transmission breakdown."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 1. Inventory by Brand
    brand_order = df["Brand"].value_counts().index
    sns.countplot(data=df, y="Brand", order=brand_order, ax=axes[0], palette="viridis")
    axes[0].set_title("Market Inventory by Manufacturer", fontweight="bold")
    axes[0].set_xlabel("Total Active Listings")
    axes[0].set_ylabel("Brand")

    # 2. Fuel Type vs Transmission composition
    sns.countplot(data=df, x="Fuel_Type", hue="Transmission", ax=axes[1], palette="Set2")
    axes[1].set_title("Fuel Type vs Transmission Segmentation", fontweight="bold")
    axes[1].set_xlabel("Fuel Type")
    axes[1].set_ylabel("Vehicle Count")

    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, "02_categorical_breakdown.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[+] Saved: {save_path}")


def plot_brand_price_boxplots(df: pd.DataFrame):
    """Evaluates price spread and median values across automotive manufacturers."""
    plt.figure(figsize=(14, 6))
    median_price_order = df.groupby("Brand")["Price_Lakh"].median().sort_values(ascending=False).index

    sns.boxplot(
        data=df,
        x="Brand",
        y="Price_Lakh",
        order=median_price_order,
        palette="coolwarm"
    )
    plt.title("Resale Price Valuation by Brand (Sorted by Median)", fontweight="bold", fontsize=14)
    plt.xlabel("Manufacturer Brand")
    plt.ylabel("Price (₹ Lakhs)")
    plt.xticks(rotation=20)

    save_path = os.path.join(PLOTS_DIR, "03_price_by_brand_boxplot.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[+] Saved: {save_path}")


def plot_depreciation_and_mileage(df: pd.DataFrame):
    """Visualizes depreciation curve (Age vs Price) and Mileage vs Fuel Type."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 1. Vehicle Age vs Price (Depreciation Trendline)
    sns.regplot(
        data=df,
        x="Vehicle_Age",
        y="Price_Lakh",
        ax=axes[0],
        scatter_kws={"alpha": 0.65, "color": "#1D4ED8"},
        line_kws={"color": "#DC2626", "linewidth": 2}
    )
    axes[0].set_title("Depreciation Curve: Vehicle Age vs Listing Price", fontweight="bold")
    axes[0].set_xlabel("Vehicle Age (Years)")
    axes[0].set_ylabel("Price (₹ Lakhs)")

    # 2. Mileage Driven by Fuel Type
    sns.boxplot(
        data=df,
        x="Fuel_Type",
        y="KM_Driven_Num",
        ax=axes[1],
        palette="pastel"
    )
    axes[1].set_title("Usage Patterns: Odometer KM by Fuel Type", fontweight="bold")
    axes[1].set_xlabel("Fuel Type")
    axes[1].set_ylabel("Kilometers Driven")

    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, "04_depreciation_and_usage.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[+] Saved: {save_path}")


def plot_correlation_heatmap(df: pd.DataFrame):
    """Calculates and visualizes Pearson correlation matrix between numerical metrics."""
    plt.figure(figsize=(8, 6))
    corr = df[["Year", "Vehicle_Age", "KM_Driven_Num", "Price_Lakh"]].corr()

    sns.heatmap(
        corr,
        annot=True,
        cmap="Blues",
        fmt=".2f",
        linewidths=1.0,
        square=True
    )
    plt.title("Pearson Correlation Matrix", fontweight="bold", fontsize=13)

    save_path = os.path.join(PLOTS_DIR, "05_correlation_heatmap.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[+] Saved: {save_path}")


def run_full_eda_pipeline():
    """Executes end-to-end exploratory analysis."""
    df = load_and_clean_data()
    generate_summary_statistics(df)

    print("[*] Generating statistical visualization suite...")
    plot_univariate_distributions(df)
    plot_categorical_counts(df)
    plot_brand_price_boxplots(df)
    plot_depreciation_and_mileage(df)
    plot_correlation_heatmap(df)

    print("\n[SUCCESS] EDA complete. All 5 visualization figures saved in './plots/' folder.")


if __name__ == "__main__":
    run_full_eda_pipeline()