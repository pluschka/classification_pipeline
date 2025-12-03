import pandas as pd
import numpy as np
import math
import itertools
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
from scipy.stats import boxcox, skew, zscore
from sklearn.preprocessing import PowerTransformer
from sklearn.utils import resample
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, roc_curve, confusion_matrix
)

"""
This file contains the following functions:

generate_data()
---------------------
- Generates synthetic data with certain properties.
- Output: Data Frame of synthetic data

stats()
---------
- Combines describe(), isna(), skew(), var()
- Output: Data Frame of descriptive statistics

missing_values_summary()
--------------------------
- Table of .isnull().sum()
- Output: Data Frame of Missing counts for .isnull()

handle_missing()
-------------------------------------------------
- Treats each value identified as missing with .isna() by deleting, replacing
them with 0 or their mean value.
- Output: Data Frame, without any .isnull()

plot_heatmap()
----------------
- Plots a heat map of the df and saves it in the folder Graphs.
- Output: Graphs/Heatmap.png

print_high_correlations()
-------------------------
- Prints variable pairs whose absolute correlation exceeds the threshold.
    Additionally prints correlation of each variable with the target if
    neither variable is the target.
- output: Print statements on correlations

print_low_var
-------------
- Calculates the variance of each feature and prints those who exceeds the
    threshold.
- Output: Print statements on low variance variables

count_outlier()
---------------
- counts outliers for each numeric column using the 1.5 * IQR rule.

- Output: Data Frame with name and amount of outlier

comparing_outlier_strategy()
----------------------------
- Compares the distribution of a each variable with an outlier visually by
    plotting each strategy applied to a copy of the variable.

- Output: png file in Graphs/outlier_analysis_{var}.png"

remove_outlier()
----------------
- Calculates the outliers of each feature and treats them according to
    preferences. The default strategy applies either replacing the outlier
    with 0, replacing the outlier with the mean value of the feature or
    deletes the complete row with the outlier. If necessary, variables can
    also be passed within a list if there are exceptions to the default
    strategy. For example, all variables are replaced with the average
    except for x, which is replaced with 0.
- Output: Data Frame with treated outliers

distribution_overview(df):
--------------------------
- Overview on skewness of each numerical variable before and after
    transformation:

    - log(x)
    - log1p(x)
    - sqrt(x)
    - boxcox(x)
    - -log1p(x)
    - log(max - x + 1)
    - power_transform (Yeo-Johnson)

- Output: Data Frame with skewness and transformation overview

balance():
----------
- Balances the amount of the target = 1 with a random sample of target = 0
- Output data frame with balanced data set

scale():
--------
- Applies z-score on the list of variables. Per default all variables will be
    scaled, that are numeric.
- Output: data frame with scaled data and print statements on scaled variables


scatterplot():
--------------
- Makes scatterplot for all combinations of variables.
- Output: png file, Graphs/scatter_{variable}.png

diagram():
----------
- Produces boxplot or histograms for each variable in the df or only for the
    variable in the list.
- Output: png file, "Graphs/save_as"

null_analysis(df):
------------------
- Gives an overview on variables that have a lot of 0.
- Output: data frame on 0 distribution of the features

lm_rm():
--------
- Trains and evaluates a Logistic Regression and Random Forest model on the
    provided dataframe. Produces performance metrics, ROC curves, normalized
    confusion matrices, feature importance tables, and a decision tree plot.
- Process:
    - Splits data into train/test sets
    - Trains Logistic Regression and Random Forest
    - Computes metrics: Accuracy, ROC AUC, Precision, Recall
    - Plots ROC curves for all models
    - Computes and visualizes normalized confusion matrices
    - Extracts and displays model-specific feature importances
    - Calculates coefficients, odds ratios, and effect sizes for Logistic
        Regression
    - Plots a sample decision tree from the Random Forest

- Output:
    - ROC plots
    - Confusion matrix heatmaps
    - Decision tree visualization as "tree_plot.png"
    - dict containing:
        - trained_models (dict): fitted Logistic Regression & Random Forest
        - results_df (pd.DataFrame): performance metrics for each model
        - feature_importances (pd.DataFrame): feature importance comparison
        - odds_ratio_table (pd.DataFrame): coefficients & odds ratios for
            Logistic Regression
"""


def generate_data(n=30):
    """
    Generates synthetic data with certain properties.

    Input:
        n (integer): Number of observations/rows in data

    Output:
        df (pd.DataFrame): synthetic data
    """
    target = np.random.binomial(1, 0.018606, size=n)

    active_customer = np.where(
        target == 1,  # if target then smaller probability for 0
        np.random.binomial(1, 0.1, size=n),  # churn and active unlikely
        np.random.binomial(1, 0.5, size=n)  # customer and active likelier
    )

    has_depot = np.where(
        target == 1,  # if target then smaller probability for 0
        np.random.binomial(1, 0.08, size=n),  # churn and has no depot unlikely
        np.random.binomial(1, 0.6, size=n)  # customer and depot likelier
    )
    pays_internet = np.where(
        target == 1,  # if target then smaller probability for 0

        # churn and pays internet unlikely
        np.random.binomial(1, 0.1, size=n),

        # customer & no internet payment likelier
        np.random.binomial(1, 0.5, size=n)
    )

    pays_rent = np.where(
        target == 1,  # if target then smaller probability for 0

        # churn and pays rent unlikely
        np.random.binomial(1, 0.08, size=n),

        # customer & no rent payment likelier
        np.random.binomial(1, 0.4, size=n)
    )

    number_of_products = np.random.randint(10, size=n).astype(float)

    # introducing missings
    missing_mask = np.random.rand(n) < 0.05
    number_of_products[missing_mask] = np.nan

    # variables with outliers
    age = np.random.normal(loc=40, scale=15, size=n)
    age = np.round(age).astype(int)
    age = np.clip(age, 0, 80)
    num_outliers = max(1, int(n * 0.05))
    outliers = np.random.choice([170, 180, 190, 200], size=num_outliers)
    positions = np.random.choice(n, size=num_outliers, replace=False)
    age[positions] = outliers

    outlier_var = np.random.normal(loc=40, scale=15, size=n)
    outlier_var = np.round(outlier_var).astype(int)
    outlier_var = np.clip(outlier_var, 0, 10000)
    num_outliers = max(1, int(n * 0.05))
    outliers = np.random.choice([170000, 180000, 190000, 200000],
                                size=num_outliers)
    positions = np.random.choice(n, size=num_outliers, replace=False)
    outlier_var[positions] = outliers

    # variables with high correlation
    noise = np.random.normal(0, 0.1, n)
    high_cor_var_one = (target * 5 + noise).round().astype(int)

    noise = np.random.normal(0, 0.2, n)
    high_cor_var_two = (target * 5 + noise).round().astype(int)

    # variable with low variance
    low_var_col = np.where(
        target == 0,
        np.random.binomial(1, 0.05, size=n).astype(float),
        0
    )

    return pd.DataFrame({
        'target': target,
        'active_customer': active_customer,
        'has_depot': has_depot,
        'pays_internet': pays_internet,
        'pays_rent': pays_rent,
        'number_of_products': number_of_products,
        'age': age,
        'outlier_var': outlier_var,
        'high_cor_var_one': high_cor_var_one,
        'high_cor_var_two': high_cor_var_two,
        'low_var_col': low_var_col
    })


"""
df = generate_data(n=300000)

df.to_csv("sample_data.csv", index=False)

"""


def stats(df):
    """
    Combines describe(), isna(), skew(), var(), and dtypes.

    For Excel double-check:
    - skew() in Excel corresponds to =SCHIEFE(A2:A11)
    - var() corresponds to VARIANZ() in Excel for binary variables
    and VAR.P() for other numerical variables.

    Input:
        df (pd.DataFrame): Synthetic data from generate_data.py

    Output:
        descriptive_stats (pd.DataFrame): descriptive statistics and missing
        counts
    """

    # describe()
    description = df.describe(include="all").T

    # skew()
    skew = pd.DataFrame(df.select_dtypes(include=[np.number]).skew(),
                        columns=["skew"])

    # var()
    var = pd.DataFrame(df.select_dtypes(include=[np.number]).var(),
                       columns=["var"])

    # dtypes
    dtypes = pd.DataFrame(df.dtypes, columns=['dtype'])

    # isna().sum()
    na_counts = pd.DataFrame(df.isna().sum(), columns=['na_count'])

    # join everything
    descriptive_stats = (
        dtypes
        .join(na_counts)
        .join(description)
        .join(skew)
        .join(var)
    )

    # change display format for floats, as variance in scientific notation
    descriptive_stats['var'] = descriptive_stats['var'].apply(
        lambda x: f"{x:.6f}" if pd.notnull(x) else x)

    return descriptive_stats


def missing_values_summary(df):
    """
    Table of .isnull().sum()

    Input:
        df (pd.DataFrame): Synthetic data from generate_data.py

    Output:
        missing_df (pd.DataFrame): Missing counts for .isnull()
    """
    total = df.isnull().sum()
    percent = (total / len(df)) * 100
    missing_df = pd.DataFrame({
        'Count isnull()': total,
        'Percent isnull()': percent.round(2)
    })
    missing_df = missing_df[missing_df['Count isnull()'] > 0]
    missing_df = missing_df.sort_values(by='Percent isnull()', ascending=False)

    return missing_df


def handle_missing(df, replace_0=None, replace_mean=None):
    """
    Treats each value identified as missing with .isna() per default by
    deleting them. Alternatively, exceptions can be defined for variables:

        replace_0: replaces .isna() in this column with 0
        replace_mean: replaces .isna() in this column with its mean value

    i.e.:  df_without_missing = handle_missing(df,
                   replace_0=["variable_1", "variable_2"],
                   replace_mean=["variable_3", "variable_4"])

    Input:
        df (pd.DataFrame): Synthetic data from generate_data.py

    Output:
        df_without_missing (pd.DataFrame): without any .isnull()
    """
    if replace_0 is None:
        replace_0 = []
    if replace_mean is None:
        replace_mean = []

    df_without_missing = df.copy()

    for col in df_without_missing.columns:
        if col in replace_0:
            df_without_missing[col] = df_without_missing[col].fillna(0)

        elif col in replace_mean:
            df_without_missing[col] = df_without_missing[col]\
                .fillna(df_without_missing[col].mean())

        else:
            df_without_missing = df_without_missing[df_without_missing[col]
                                                    .notna()]

    count_missings = missing_values_summary(df_without_missing)

    return df_without_missing, count_missings


def plot_heatmap(df):
    """
    Plots a heat map of the df and saves it in the folder Graphs.

    Input:
        df (pd.DataFrame): Synthetic data from generate_data.py

    Output:
        df_without_missing (pd.DataFrame): without any .isnull()
    """
    corr_matrix = df.corr().abs()
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, cmap='coolwarm', center=0)
    plt.savefig("Graphs/heatmap.png", dpi=300)
    plt.show()


def print_high_correlations(df, target_col, threshold=0.7):
    """
    Prints variable pairs whose absolute correlation exceeds the threshold.
    Additionally prints correlation of each variable with the target if
    neither variable is the target.

    Input:
        df (pd.DataFrame): numeric dataframe
        target_col (str): name of target column
        threshold (float): threshold for correlation

    Output:
        print statements on correlations
    """

    corr = df.corr(numeric_only=True)

    # iterate over upper triangle of matrix (avoid duplicates)
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i+1, len(cols)):
            var1 = cols[i]
            var2 = cols[j]
            cor_val = corr.loc[var1, var2]

            if abs(cor_val) >= threshold:
                no_corr = True
                print(f"{var1} and {var2} correlates with a value of {cor_val:.3f}")

                # if neither variable is target, print correlation to target
                if var1 != target_col and var2 != target_col:
                    cor1 = corr.loc[var1, target_col]
                    cor2 = corr.loc[var2, target_col]

                    print(f"{var1} correlates with {target_col} a value of {cor1:.3f}")
                    print(f"{var2} correlates with {target_col} a value of {cor2:.3f}")
                print()  # spacing

        if not no_corr:
            print(f"No correlations above the threshold of {threshold}.")


# print_high_correlations(df, target_col='target', threshold=0.7)


def print_low_var(df, variance_threshold=0.1):
    """
    Calculates the variance of each feature and prints those who exceeds the
    threshold.
    for excel double check:
        var() is aquivalent to VARIANZA() in excel for binary variables and
        VAR.P() for other numerical variables in excel.

    Input:
        df (pd.DataFrame): synthetic data from generate_data.py
        variance_threshold (float): threshold for variance
        df_name (string): Name of df

    Output:
        print statements on low variance variables
    """
    # ddof=1 für sample variance; 0 population variance
    variances = df.var(skipna=True, ddof=1)

    low_variance_columns = list(variances[(variances < variance_threshold)]
                                .index)

    if low_variance_columns is None:
        print(f"No variable with variance smaller than {variance_threshold}.")
    else:
        for var in low_variance_columns:
            print(f"{var} has low a variance of {variances[var]:.6f}")


def count_outlier(df, target_col="target"):
    """
    Counts outliers for each numeric column using the 1.5 * IQR rule.

    Input:
        df (pd.DataFrame): synthetic data from generate_data.py
        target_col (string): name of target variable

    Output:
        Data Frame: synthetic data from generate_data.py
    """

    results = []

    for col in df.columns:
        if col == target_col:
            continue
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        outlier_count = ((df[col] < lower) | (df[col] > upper)).sum()

        if outlier_count > 0:
            results.append({"variable": col, "outliers": outlier_count})

    if len(results) == 0:
        print("No outliers detected in any variable.")
        return pd.DataFrame(columns=["variable", "outliers"])

    return pd.DataFrame(results)


def comparing_outlier_strategy(df, target="target"):
    """
    Compares the distribution of a each variable with an outlier visually by
    plotting each strategy applied to a copy of the variable.

    Input:
        df (pd.DataFrame): synthetic data from generate_data.py
        target_col (string): name of target variable

    Output:
         png file in Graphs/outlier_analysis_{var}.png"
    """
    df = df.astype(float)
    variablen = df.select_dtypes(include='number').columns.tolist()

    for var in variablen:
        s = df[var].astype(float).dropna()
        Q1 = s.quantile(0.25)
        Q3 = s.quantile(0.75)
        IQR = Q3 - Q1

        if IQR == 0:
            continue

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        count = int(((s < lower) | (s > upper)).sum())

        if count == 0:
            continue

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        fig.suptitle(f"{var} (Count Outlier: {count})", fontsize=16)

        # outliers replaced with 0
        df1 = remove_outlier(df.copy(),
                             default_outlier_strategy="replace_0",
                             except_replace_0=[],
                             except_replace_mean=[],
                             except_delete=[],
                             ignore=[])

        # outliers replaced with their mean
        df2 = remove_outlier(df.copy(),
                             default_outlier_strategy="replace_mean",
                             except_replace_0=[],
                             except_replace_mean=[],
                             except_delete=[],
                             ignore=[])

        # outliers deleted
        df3 = remove_outlier(df.copy(),
                             default_outlier_strategy="delete",
                             except_replace_0=[],
                             except_replace_mean=[],
                             except_delete=[],
                             ignore=[])

        dfs = [df, df1, df2, df3]
        title = ["original with outlier", "replaced with 0",
                 "replaced with mean", "deleted"]

        for i in range(4):
            ax = axes[i]
            if target is None:
                sns.histplot(data=dfs[i], x=var, bins=30, kde=False, ax=ax)
            else:
                sns.histplot(data=dfs[i],
                             x=var,
                             hue=target,
                             bins=30,
                             kde=False,
                             ax=ax)
            ax.set_title(title[i])

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(f"Graphs/outlier_analysis_{var}.png", dpi=300)
        plt.show()


def remove_outlier(df,
                   default_outlier_strategy="delete",
                   except_replace_0=None,
                   except_replace_mean=None,
                   except_delete=None,
                   ignore=None):
    """
    Calculates the outliers of each feature and treats them according to
    preferences. The default strategy applies either replacing the outlier
    with 0, replacing the outlier with the mean value of the feature or
    deletes the complete row with the outlier. If necessary, variables can
    also be passed within a list if there are exceptions to the default
    strategy. For example, all variables are replaced with the average
    except for x, which is replaced with 0.

    df = remove_outlier(df,
                   default_outlier_strategy="replace_mean",
                   except_replace_0=["outlier_var_two"],
                   except_replace_mean=[],
                   except_delete=[],
                   ignore=[])

    Input:
        df (pd.DataFrame): synthetic data from generate_data.py
        default_outlier_strategy (string):
            "replace_0", "replace_mean" or "delete"
            treats all features per default this way, if they are not in
            except lists
        except_replace_0 (string): List of column names
        except_replace_mean (string): List of column names
        except_delete (string): List of column names
        ignore (string): List of column names

    Output:
        df (pd.DataFrame): With treated outliers
    """

    if except_replace_0 is None:
        except_replace_0 = []
    if except_replace_mean is None:
        except_replace_mean = []
    if except_delete is None:
        except_delete = []
    if ignore is None:
        ignore = []

    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for column in numeric_cols:
        if column in ignore:
            continue

        df[column] = df[column].astype(float)
        series = df[column]

        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1

        if IQR == 0:
            continue

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        mask_outlier = (series < lower_bound) | (series > upper_bound)

        if not mask_outlier.any():
            continue

        # if exceptions
        if column in except_replace_0:
            df.loc[mask_outlier, column] = 0.0

        elif column in except_replace_mean:
            mean_val = series[~mask_outlier].mean()
            df.loc[mask_outlier, column] = mean_val

        elif column in except_delete:
            df = df.loc[~mask_outlier]

        # else default
        else:
            if default_outlier_strategy == "replace_0":
                df.loc[mask_outlier, column] = 0.0

            elif default_outlier_strategy == "replace_mean":
                mean_val = series[~mask_outlier].mean()
                df.loc[mask_outlier, column] = mean_val

            elif default_outlier_strategy == "delete":
                df = df.loc[~mask_outlier]

    return df


def distribution_overview(df):
    """
    Overview on skewness of each numerical variable before and after
    transformation:

    - log(x)
    - log1p(x)
    - sqrt(x)
    - boxcox(x)
    - -log1p(x)
    - log(max - x + 1)
    - power_transform (Yeo-Johnson)

    log(x) und boxcox(x) not on negative values

    Whenever a transformation not possible is '-' printed.

    Input:
        df (pd.DataFrame): synthetic data from generate_data.py
    Output:
        pd.DataFrame: skewness and transformation overview
    """
    results = []

    for col in df.columns:
        if df[col].dtype == bool:
            results.append({
                "column": col,
                "original": "-",
                "log(x)": "-",
                "log1p": "-",
                "sqrt": "-",
                "boxcox": "-",
                "power_transform": "-"

            })
            continue

        series = pd.to_numeric(df[col], errors='coerce')
        row = {"column": col}

        # original
        try:
            # condition: enough  unique values and not constant distribution
            if series.nunique() <= 1:
                row["original"] = "not calculable"
            elif series.var() < 1e-8:
                row["original"] = "almost constant"
            else:
                row["original"] = round(skew(series), 3)

        except Exception:
            row["original"] = "-"

        # log(x) nur für x > 0
        try:
            if (series <= 0).any():
                row["log(x)"] = "not applicable, because <=0"
            else:
                transformed = np.log(series)
                if len(transformed) <= 1:
                    row["log(x)"] = "not calculable"
                elif np.var(transformed) < 1e-8:
                    row["log(x)"] = "almost constant"
                else:
                    row["log(x)"] = round(skew(transformed), 3)
        except Exception:
            row["log(x)"] = "-"

        # log1p(x) nur für x > -1
        try:
            if (series <= -1).any():
                row["log1p"] = "not applicable, because <= -1"
            else:
                transformed = np.log1p(series)
                row["log1p"] = round(skew(transformed), 3)
        except Exception:
            row["log1p"] = "-"

        # sqrt(x) nur für x ≥ 0
        try:
            if (series < 0).any():
                row["sqrt"] = "not applicable, because <=0"
            else:
                transformed = np.sqrt(series)
                row["sqrt"] = round(skew(transformed), 3)
        except Exception:
            row["sqrt"] = "-"

        # boxcox(x) nur für x > 0
        try:
            if (series <= 0).any():
                row["boxcox"] = "not applicable, because <=0"
            else:
                # second output value (lambda) ignored with ,_
                transformed, _ = boxcox(series)
                row["boxcox"] = round(skew(transformed), 3)
        except Exception:
            row["boxcox"] = "-"

        # power_transform (Yeo-Johnson)
        try:
            pt = PowerTransformer(method="yeo-johnson", standardize=False)
            transformed = (
                pt.fit_transform(series.values.reshape(-1, 1)).flatten()
            )
            row["power_transform"] = round(skew(transformed), 3)
        except Exception:
            row["power_transform"] = "-"

        results.append(row)

    return pd.DataFrame(results)


def balance(df, target="target"):
    """
    Balances the amount of the target = 1 with a random sample of target = 0

    Input:
        df (pd.DataFrame): synthetic data from generate_data.py

    Output:
        pd.DataFrame: balanced data set
    """
    df_balanced = df.copy()
    df_balanced[target] = df_balanced[target].astype(int)
    df_majority = df_balanced[df_balanced[target] == 0]
    df_minority = df_balanced[df_balanced[target] == 1]

    # random sample of majority class in the same amount as minority class
    df_majority_downsampled = resample(df_majority,
                                       replace=False,
                                       n_samples=len(df_minority),
                                       random_state=42)

    # union
    df_balanced = pd.concat([df_majority_downsampled, df_minority])

    diagram(df_balanced, diagram="histplot",
            variable="target",
            target=None,
            save_as=None)

    return df_balanced


def scale(df, scale_strategy="all", variable=None):
    """
    Applies z-score on the list of variables. Per default all variables will
    be scaled, that are numeric.

    Input:
        df (pd.DataFrame): synthetic data from generate_data.py
        scale_strategy (string): "all" oder "chosen"
        variable (list): Name of columns ["variable_1", "variable_1"]

    Output:
        pd.DataFrame: scaled data
        Print Statement: information on scaled variables
    """
    df = df.copy()
    if scale_strategy == "all":
        columns = df.select_dtypes(include=['number']).columns
    elif scale_strategy == "chosen":
        columns = variable

    for var in columns:
        df[var] = zscore(df[var])
        print(f"{var} has been zscored.")

    stats(df)

    return df


def scatterplot(df, variable=None, target="target"):
    """
    Makes scatterplot for all combinations of variables.

    Input:
        df (pd.DataFrame): synthetic data from generate_data.py
        variable (list): optional, if none all variables will be plotted
        target (str): optional, target for Hue
    Output:
        png file, Graphs/scatter_{v}.png
    """

    if variable is not None:
        x, y = variable
        sns.scatterplot(data=df, x=x, y=y, hue=target if target in df.columns
                        else None)
        plt.tight_layout()
        plt.savefig(f"Graphs/scatter_{x}_and_{y}.png", dpi=300)
        plt.close()

        return

    # scatterplot for all variables
    variablen = df.select_dtypes(include='number').columns.tolist()
    combination = list(itertools.combinations(variablen, 2))

    # for each v own grid
    for v in variablen:
        relevant_combination = [(x_var, y_var) for x_var, y_var in combination
                                if v in (x_var, y_var)]

        fig, axes = plt.subplots(nrows=5, ncols=5, figsize=(20, 20))
        axes = axes.flatten()

        for idx, (x_var, y_var) in enumerate(relevant_combination):
            if idx >= len(axes):
                break
            sns.scatterplot(
                data=df,
                x=x_var,
                y=y_var,
                hue=target if target in df.columns else None,
                ax=axes[idx]
            )

        for ax in axes[len(relevant_combination):]:
            fig.delaxes(ax)

        plt.tight_layout()
        plt.savefig(f"Graphs/scatter_{v}.png", dpi=300)
        plt.close()


def diagram(df,
            diagram="boxplot",
            variable=None,
            target="target",
            save_as="plotname.png",
            title=None):
    """
    Produces boxplot or histograms for each variable in the df or only for the
    variable in the list.

    Input:
        df (pd.DataFrame): synthetic data from generate_data.py
        diagram (string): "boxplot" or "histplot"
        variable (list): optional, list of variables to plot
        target (string): optional, group data by target
        save_as (string): optional, name for saving the plot

    Output:
        png file, "Graphs/save_as"
    """
    if variable is not None:
        plt.figure(figsize=(6, 4))
        if diagram == "boxplot":
            if target is None:
                ax = sns.boxplot(y=df[variable])
            else:
                ax = sns.boxplot(data=df, x=target, y=variable)
        elif diagram == "histplot":
            if target is None:
                ax = sns.histplot(data=df, x=variable, bins=30, kde=False)
            else:
                ax = sns.histplot(data=df,
                                  x=variable,
                                  hue=target,
                                  bins=30,
                                  kde=False)
        title_text = f"{variable}" if title is None else f"{variable} -\
              {title}"
        ax.set_title(title_text)

        plt.tight_layout()
        if save_as:
            plt.savefig(f"Graphs/{save_as}", dpi=300)
        plt.show()

    # plots all variables
    else:

        variablen = df.select_dtypes(include='number').columns.tolist()
        if target in variablen:
            variablen.remove(target)

        variable_count = len(variablen)
        row = math.ceil(variable_count / 3)

        fig, axes = plt.subplots(row, 3, figsize=(3 * 5, row * 4))
        axes = axes.flatten()  # 2D-array to 1D-list

        for i, var in enumerate(variablen):
            ax = axes[i]
            if diagram == "boxplot":
                if target is None:
                    sns.boxplot(y=df[var], ax=ax)
                else:
                    sns.boxplot(data=df, x=target, y=var, ax=ax)

            elif diagram == "histplot":
                if target is None:
                    sns.histplot(data=df, x=var, bins=30, kde=False, ax=ax)
                else:
                    sns.histplot(data=df,
                                 x=var,
                                 hue=target,
                                 bins=30,
                                 kde=False,
                                 ax=ax)

            # title for each subplot
            if title:
                ax.set_title(f"{var} - {title}")

        # delete empty
        for j in range(i+1, len(axes)):
            axes[j].set_visible(False)

        plt.tight_layout()
        if save_as is not None:
            plt.savefig(f"Graphs/{save_as}", dpi=300)

    plt.show()


def null_analysis(df):
    """
    Gives an overview on variables that have a lot of 0.

    Input:
        df (pd.DataFrame): synthetic data from generate_data.py

    Output:
        df (pd.DataFrame): table on 0 distribution of the features
    """
    df0 = df.astype(int)
    # portion of 0 as value in distribution of variable
    zero_all = (df0 == 0).sum() / len(df0) * 100

    # portion target = 1
    target_count = (df0["target"] == 1).sum()

    # count of target = 1 and other variable = 0 in variable / target_count
    zero_and_target = (df0[df0["target"] == 1] == 0).sum() / target_count * 100

    zero_df = pd.DataFrame({
        'variable': df0.columns,
        'percentage of variable = 0': zero_all.round(2).values,
        'How many of target = 1 are variable = 0?': zero_and_target.round(2)
        .values
    })

    zero_df = zero_df.sort_values(
        by='percentage of variable = 0',
        ascending=False
    ).reset_index(drop=True)

    zero_df["critical variables"] = (
        (zero_df['percentage of variable = 0'] > 99)
        &
        (zero_df['How many of target = 1 are variable = 0?'] > 99)
    )

    # cross tab for critical variables
    critical_vars = zero_df.loc[zero_df["critical variables"], 'variable']\
        .tolist()

    # for each critical variable
    for var in critical_vars:
        print(f"\ncross tab for {var}:\n")
        table = pd.crosstab(
            df[var] == 0,
            df['target'],
            rownames=[f"{var}"],
            colnames=['target'],
            margins=True  # adds sum
        )
        print(table)
    return zero_df


def rm_lr(df):
    """
    Trains and evaluates a Logistic Regression and Random Forest model on the
    provided dataframe. Produces performance metrics, ROC curves, normalized
    confusion matrices, feature importance tables, and a decision tree plot.

    Input:
        df (pd.DataFrame): preprocessed data

    Process:
        - Splits data into train/test sets
        - Trains Logistic Regression and Random Forest
        - Computes metrics: Accuracy, ROC AUC, Precision, Recall
        - Plots ROC curves for all models
        - Computes and visualizes normalized confusion matrices
        - Extracts and displays model-specific feature importances
        - Calculates coefficients, odds ratios, and effect sizes for Logistic
            Regression
        - Plots a sample decision tree from the Random Forest

    Output:
        - ROC plots
        - Confusion matrix heatmaps
        - Decision tree visualization as "tree_plot.png"
        - dict containing:
            - trained_models (dict): fitted Logistic Regression & Random Forest
            - results_df (pd.DataFrame): performance metrics for each model
            - feature_importances (pd.DataFrame): feature importance comparison
            - odds_ratio_table (pd.DataFrame): coefficients & odds ratios for
                Logistic Regression
    """

    y = df['target']
    x_columns = [col for col in df.columns if col != "target"]
    X = df[x_columns]

    # split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.33, random_state=42
    )

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=1200,
            max_depth=10,
            max_features="sqrt",
            min_samples_split=20,
            min_samples_leaf=10,
            class_weight=None,
            bootstrap=True,
            oob_score=True,
            n_jobs=-1,
            random_state=42
        ),
        "Logistic Regression": LogisticRegression(max_iter=10000)
    }

    trained_models = {}

    # training
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[model_name] = model

    results = []

    plt.figure(figsize=(7, 5))
    for model_name, model in trained_models.items():
        y_pred = model.predict(X_test)
        y_pred_prob = model.predict_proba(X_test)[:, 1]

        # metrics
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_prob)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_pred_prob)

        results.append({
            "Modell": model_name,
            "Accuracy": accuracy,
            "ROC AUC": roc_auc,
            "Precision": precision,
            "Recall": recall
        })

        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')

    results_df = pd.DataFrame(results)
    print(results_df)

    # ROC
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC curve')
    plt.legend(loc="lower right")
    plt.show()

    # confusion matrix for each model
    for model_name, model in trained_models.items():
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        df_cm = pd.DataFrame(
            cm,
            index=['Actual: target = 0', 'Actual: target = 1'],
            columns=['Predicted: target = 0', 'Predicted: target = 1']
        )

        cm_values = df_cm.values.astype('float')
        cm_normalized = cm_values / cm_values.sum(axis=1)[:, np.newaxis]

        df_cm_normalized = pd.DataFrame(
            cm_normalized,
            index=df_cm.index,
            columns=df_cm.columns
        )

        plt.figure(figsize=(6, 4))
        heatmap = sns.heatmap(df_cm_normalized,
                              annot=True,
                              fmt='.2f',
                              cmap="Blues")

        heatmap.yaxis.set_ticklabels(
            heatmap.yaxis.get_ticklabels(),
            rotation=0,
            ha='right'
        )
        heatmap.xaxis.set_ticklabels(
            heatmap.xaxis.get_ticklabels(),
            rotation=45,
            ha='right'
        )

        plt.ylabel('true label')
        plt.xlabel('predicted label')
        plt.title(f'normalized confusion matrix - {model_name}')
        plt.show()

    # Feature-Importances
    feature_importances = pd.DataFrame(index=X_train.columns)

    # Logistic Regression: coefficients
    if "Logistic Regression" in trained_models:
        log_reg = trained_models["Logistic Regression"]
        feature_importances["Logistic Regression"] = np.abs(log_reg.coef_[0])

    # Random Forest: feature_importances_
    if "Random Forest" in trained_models:
        rf = trained_models["Random Forest"]
        feature_importances["Random Forest"] = rf.feature_importances_

    feature_importances = feature_importances.sort_values(
        by="Logistic Regression", ascending=False
    )
    print("feature importance for each model:")
    print(feature_importances)

    log_reg = trained_models["Logistic Regression"]
    coefs = pd.Series(log_reg.coef_[0], index=X_train.columns)
    or_ = np.exp(coefs)

    or_table = pd.DataFrame({
        "Coefficient": coefs,
        "Odds Ratio": or_,
    })

    or_table["% probability of target/not target"] = np.where(
        or_table["Odds Ratio"] >= 1,
        (or_table["Odds Ratio"] - 1) * 100,
        -(1 - or_table["Odds Ratio"]) * 100
    ).round(1)

    or_table = or_table.reindex(
        or_table["Coefficient"].abs().sort_values(ascending=False).index
    )

    if "Random Forest" in trained_models:
        rf = trained_models["Random Forest"]
        estimator = rf.estimators_[0]

        fig, ax = plt.subplots(figsize=(10, 10), dpi=300)
        fn = list(X_train.columns)
        cn = [str(cls) for cls in np.unique(y_train)]

        plot_tree(
            estimator,
            feature_names=fn,
            class_names=cn,
            filled=True,
            fontsize=3,
            ax=ax
        )

        fig.savefig("Graphs/tree_plot.png", dpi=300, bbox_inches='tight')
        plt.show()

    return {
        "trained_models": trained_models,
        "results_df": results_df,
        "feature_importances": feature_importances,
        "odds_ratio_table": or_table
    }
