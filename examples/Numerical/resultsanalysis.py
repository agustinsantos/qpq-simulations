import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor

num_cluster1 = 1
num_cluster2 = 3

# File path
file_path = f"lambda_optimization_results-{num_cluster1}-{num_cluster2}.csv"

# Check if the file exists
if not os.path.exists(file_path):
    print(f"File {file_path} does not exist.")
else:
    # Read the CSV file
    results_df = pd.read_csv(file_path)

    # Ensure necessary columns are present
    required_columns = ["utility_deviation", "tasks_deviation", "lambda1", "lambda2"]
    if not all(col in results_df.columns for col in required_columns):
        print("Required columns are missing from the file.")
    else:
        print("File successfully loaded and validated.")

        # Analyze the change of lambdas when one deviation is fixed
        fixed_deviation = 0.0

        # Filter data for fixed utility_deviation
        lambda_vs_tasks = results_df[np.isclose(results_df["utility_deviation"], fixed_deviation, atol=1e-3)]
        lambda_vs_tasks = lambda_vs_tasks.sort_values(by="tasks_deviation")

        # Filter data for fixed tasks_deviation
        lambda_vs_utility = results_df[np.isclose(results_df["tasks_deviation"], fixed_deviation, atol=1e-3)]
        lambda_vs_utility = lambda_vs_utility.sort_values(by="utility_deviation")

        # Polynomial regression for lambda1 and lambda2 (tasks_deviation fixed)
        X_tasks = lambda_vs_tasks[["tasks_deviation"]]
        y_lambda1_tasks = lambda_vs_tasks["lambda1"]
        y_lambda2_tasks = lambda_vs_tasks["lambda2"]

        model_lambda1_tasks = GradientBoostingRegressor(n_estimators=30, max_depth=3, random_state=42)
        model_lambda1_tasks.fit(X_tasks, y_lambda1_tasks)

        model_lambda2_tasks = GradientBoostingRegressor(n_estimators=30, max_depth=3, random_state=42)
        model_lambda2_tasks.fit(X_tasks, y_lambda2_tasks)

        model_lambda1_tasks = GradientBoostingRegressor(n_estimators=30, max_depth=3, random_state=42)
        model_lambda1_tasks.fit(X_tasks, y_lambda1_tasks)

        model_lambda2_tasks = GradientBoostingRegressor(n_estimators=30, max_depth=3, random_state=42)
        model_lambda2_tasks.fit(X_tasks, y_lambda2_tasks)

        # Predictions for visualization
        X_tasks_range = np.linspace(X_tasks.min(), X_tasks.max(), 100).reshape(-1, 1)
        y_pred_lambda1_tasks = model_lambda1_tasks.predict(X_tasks_range)
        y_pred_lambda2_tasks = model_lambda2_tasks.predict(X_tasks_range)

        # Plot for tasks deviation fixed
        plt.figure(figsize=(10, 6))
        plt.plot(X_tasks, y_lambda1_tasks, 'o', label="Lambda1 (observed)", color="blue")
        plt.plot(X_tasks_range, y_pred_lambda1_tasks, '-', label="Lambda1 (regression)", color="darkblue")
        plt.plot(X_tasks, y_lambda2_tasks, 'o', label="Lambda2 (observed)", color="orange")
        plt.plot(X_tasks_range, y_pred_lambda2_tasks, '-', label="Lambda2 (regression)", color="darkorange")
        title = f"Change in Lambda Values with Tasks Deviation (Utility Deviation = {fixed_deviation})"
        plt.title(title)
        plt.xlabel("Tasks Deviation")
        plt.ylabel("Lambda Values")
        plt.legend()
        file = "./images/" + title + f"{num_cluster1}-{num_cluster2}.png"
        plt.savefig(file, dpi=600, bbox_inches="tight")
        print(f"Plot saved to {file}")
        plt.show()

        # Non-linear regression using Gradient Boosting for lambda1 and lambda2 (utility_deviation fixed)
        X_utility = lambda_vs_utility[["utility_deviation"]].values
        y_lambda1_utility = lambda_vs_utility["lambda1"].values
        y_lambda2_utility = lambda_vs_utility["lambda2"].values

        model_lambda1_utility = GradientBoostingRegressor(n_estimators=500, max_depth=3, random_state=42)
        model_lambda1_utility.fit(X_utility, y_lambda1_utility)

        model_lambda2_utility = GradientBoostingRegressor(n_estimators=500, max_depth=3, random_state=42)
        model_lambda2_utility.fit(X_utility, y_lambda2_utility)

        # Predictions for visualization
        X_utility_range = np.linspace(X_utility.min(), X_utility.max(), 100).reshape(-1, 1)
        y_pred_lambda1_utility = model_lambda1_utility.predict(X_utility_range)
        y_pred_lambda2_utility = model_lambda2_utility.predict(X_utility_range)

        # Plot for utility deviation fixed
        plt.figure(figsize=(10, 6))
        plt.plot(X_utility, y_lambda1_utility, 'o', label="Lambda1 (observed)", color="blue")
        plt.plot(X_utility_range, y_pred_lambda1_utility, '-', label="Lambda1 (regression)", color="darkblue")
        plt.plot(X_utility, y_lambda2_utility, 'o', label="Lambda2 (observed)", color="orange")
        plt.plot(X_utility_range, y_pred_lambda2_utility, '-', label="Lambda2 (regression)", color="darkorange")
        title = f"Change in Lambda Values with Utility Deviation (Tasks Deviation = {fixed_deviation})"
        plt.title(title)
        plt.xlabel("Utility Deviation")
        plt.ylabel("Lambda Values")
        plt.legend()
        file = "./images/" + title + f"{num_cluster1}-{num_cluster2}.png"
        plt.savefig(file, dpi=600, bbox_inches="tight")
        print(f"Plot saved to {file}")
        plt.show()

        # Spectrum of Lambda1 and Lambda2 for specific deviations
        representative_deviations = [-0.03,-0.02, -0.01, 0.0, 0.01, 0.02, 0.03]
        plt.figure(figsize=(10, 8))

        for deviation in representative_deviations:
            subset = results_df[np.isclose(results_df["tasks_deviation"], deviation, atol=1e-3)]
            plt.scatter(subset["lambda1"], subset["lambda2"], label=f"Tasks Deviation = {deviation:.2f}")

        # Add the special point (1, 0)
        plt.scatter([1], [0], color="red", label="(Lambda1=1, Lambda2=0)", s=100, marker="x")

        title = "Spectrum of Lambda1 and Lambda2 for Tasks Deviations"
        plt.title(title)
        plt.xlabel("Lambda1")
        plt.ylabel("Lambda2")
        plt.legend()
        plt.grid()
        file = "./images/" + title + f"{num_cluster1}-{num_cluster2}.png"
        plt.savefig(file, dpi=600, bbox_inches="tight")
        print(f"Plot saved to {file}")
        plt.show()

        for deviation in representative_deviations:
            subset = results_df[np.isclose(results_df["utility_deviation"], deviation, atol=1e-3)]
            plt.scatter(subset["lambda1"], subset["lambda2"], label=f"Utility Deviation = {deviation:.2f}")

        # Add the special point (1, 0)
        plt.scatter([1], [0], color="red", label="(Lambda1=1, Lambda2=0)", s=100, marker="x")

        title = "Spectrum of Lambda1 and Lambda2 for Utility Deviations"
        plt.title(title)
        plt.xlabel("Lambda1")
        plt.ylabel("Lambda2")
        plt.legend()
        plt.grid()
        file = "./images/" + title + f"{num_cluster1}-{num_cluster2}.png"
        plt.savefig(file, dpi=600, bbox_inches="tight")
        print(f"Plot saved to {file}")
        plt.show()