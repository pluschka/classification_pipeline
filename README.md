# Classification Pipeline  

This code originally comes from my work at a bank, where I conducted a customer churn prediction analysis. I adapted the code for uploading and created synthetic data to demonstrate its functionality.
You can brows through the folder Graphs to get an idea of what happens.

The main notebook uses the following functions, which can be found in functions.py:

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
