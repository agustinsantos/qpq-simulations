import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.animation as animation

class SystemPlotter:
    def __init__(self, x_range=(-2, 4), y_range=(-2, 4), levels=20, resolution=400):
        """
        Initializes the SystemPlotter instance.

        Parameters:
        - x_range (tuple): Range for x-axis.
        - y_range (tuple): Range for y-axis.
        - levels (int): Number of contour levels.
        - resolution (int): Resolution of the grid (number of points along each axis).
        """
        self.x_range = x_range
        self.y_range = y_range
        self.levels = levels
        self.resolution = resolution

    def plot(
        self, 
        objective_func, 
        constraint_funcs=None, 
        constraint_labels=None, 
        show_objective=True, 
        show_constraints=True, 
        solution_point=None, 
        output_file=None, 
        threshold=0.1,
        title="System Plot with Constraints and Solution Point",
        xlabel="Slope",
        ylabel="Intersect",
        objective_colorbar_label="Objective Function Values",
        solution_label="Maximum"
    ):
        """
        Plots the objective function and optionally the constraints, highlighting a solution point if provided.
        Saves the plot to a file if output_file is specified.

        Parameters:
        - objective_func (function): Objective function to plot.
        - constraint_funcs (list of functions or None): List of constraint functions. Default is None.
        - constraint_labels (list of str or None): List of labels for the constraints. If None, generic names will be used.
        - show_objective (bool): Whether to display the objective function. Default is True.
        - show_constraints (bool): Whether to display constraints. Default is True.
        - solution_point (tuple or None): Coordinates of the solution point as (x, y). Default is None.
        - output_file (str or None): Path to save the plot. If None, the plot is not saved. Default is None.
        - threshold (float): Threshold for constraint satisfaction. Default is 0.1.
        - title (str): Title of the plot. Default is "System Plot with Constraints and Solution Point".
        - xlabel (str): Label for the x-axis. Default is "x".
        - ylabel (str): Label for the y-axis. Default is "y".
        - objective_colorbar_label (str): Label for the objective function colorbar. Default is "Objective Function Values".
        - solution_label (str): Label for the solution point in the legend. Default is "Solution Point".
        """
        import numpy as np
        import matplotlib.pyplot as plt
        
        # Define the range for the parameters
        x1_vals = np.linspace(*self.x_range, self.resolution)
        x2_vals = np.linspace(*self.y_range, self.resolution)
        X1, X2 = np.meshgrid(x1_vals, x2_vals)

        # Initialize arrays for the function values and constraint status
        Z = np.zeros_like(X1)
        
        # Evaluate the objective function
        if show_objective:
            for i in range(X1.shape[0]):
                for j in range(X1.shape[1]):
                    Z[i, j] = np.mean(objective_func([X1[i, j], X2[i, j]]))

        # Plot
        plt.figure(figsize=(10, 8))
        
        # Objective function contour
        if show_objective:
            contour = plt.contour(X1, X2, Z, levels=self.levels, cmap="viridis", alpha=0.5)
            plt.clabel(contour, inline=True, fontsize=10)
            contour_filled = plt.contourf(X1, X2, Z, levels=self.levels, cmap="coolwarm", alpha=0.8)
            plt.colorbar(contour_filled, label=objective_colorbar_label)

        # Constraints as contours
        if show_constraints and constraint_funcs is not None:
            # Define a list of unique colormaps for each constraint
            colormaps = [
                "Wistia", "Greens", "cool",
                "RdYlBu", "Blues", "Greens", "ocean", 
                "piper", "inferno", "magma", "cividis", 
                "coolwarm", "PuOr"
            ]

            # Use provided labels or generate generic ones
            if constraint_labels is None:
                constraint_labels = [f"Constraint {idx + 1}" for idx in range(len(constraint_funcs))]
            
            for idx, constraint in enumerate(constraint_funcs):
                constraint_values = np.vectorize(lambda x, y: np.abs(constraint([x, y])))(X1, X2)
                levels = np.linspace(0, threshold, num=10)
                
                # Select a colormap for the current constraint
                cmap = colormaps[idx % len(colormaps)]

                # Get the label from the provided list
                label = constraint_labels[idx] if idx < len(constraint_labels) else f"Constraint {idx + 1}"
                plt.contour(X1, X2, constraint_values, levels=levels, cmap=cmap, alpha=0.7, label=label)
                #plt.colorbar(label=f"{label} Deviation")

        # Plot the solution point if provided
        if solution_point is not None:
            plt.scatter(*solution_point, color="blue", label=solution_label, zorder=5, edgecolor='black')

        # Add labels and title
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.legend(loc="upper right")

        # Save to file if specified
        if output_file is not None:
            plt.savefig(output_file, dpi=600, bbox_inches="tight")
            print(f"Plot saved to {output_file}")

        # Show the plot
        plt.show()

    def plot3D(
        self,
        objective_func, 
        constraint_funcs=None, 
        show_objective=True, 
        show_constraints=True, 
        solution_point=None, 
        output_file=None
    ):
        """
        Plots the objective function and optionally the constraints in 3D, highlighting a solution point if provided.
        Saves the plot to a file if output_file is specified.

        Parameters:
        - objective_func (function): Objective function to plot.
        - constraint_funcs (list of functions or None): List of constraint functions. Default is None.
        - show_objective (bool): Whether to display the objective function. Default is True.
        - show_constraints (bool): Whether to display constraints. Default is True.
        - solution_point (tuple or None): Coordinates of the solution point as (x, y). Default is None.
        - output_file (str or None): Path to save the plot. If None, the plot is not saved. Default is None.
        """
        # Define the range for the parameters
        x1_vals = np.linspace(*self.x_range, self.resolution)
        x2_vals = np.linspace(*self.y_range, self.resolution)
        X1, X2 = np.meshgrid(x1_vals, x2_vals)

        # Initialize arrays for the function values and constraint status
        Z = np.zeros_like(X1)
        constraint_mask = np.ones_like(X1, dtype=bool)  # True by default (all feasible)

        # Evaluate the objective function
        if show_objective:
            for i in range(X1.shape[0]):
                for j in range(X1.shape[1]):
                    Z[i, j] = np.mean(objective_func([X1[i, j], X2[i, j]]))

        # Evaluate the constraints
        if show_constraints and constraint_funcs is not None:
            for constraint in constraint_funcs:
                current_mask = np.vectorize(lambda x, y: constraint([x, y]) == 0)(X1, X2)
                constraint_mask &= current_mask

        # Apply mask for feasible region if constraints are enabled
        if show_constraints:
            Z = np.ma.masked_where(~constraint_mask, Z)

        # Create the 3D plot
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')

        # Plot the objective function surface
        if show_objective:
            surf = ax.plot_surface(X1, X2, Z, cmap="viridis", edgecolor="none", alpha=0.8)
            fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label="Objective Function Values")

        # Plot the constraints
        if show_constraints and constraint_funcs is not None:
            ax.contour(
                X1, X2, constraint_mask.astype(int),
                levels=[0.5],
                colors="red",
                linestyles="--",
                linewidths=2
            )

        # Highlight the solution point if provided
        if solution_point is not None:
            x, y = solution_point
            z = np.mean(objective_func([x, y]))
            ax.scatter(x, y, z, color="blue", label="Solution Point", s=100, edgecolor="black")

        # Add labels and title
        ax.set_title("3D Plot of System with Solution Point")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("Objective Function Value")
        if solution_point is not None or (show_constraints and constraint_funcs is not None):
            ax.legend()

        # Save to file if specified
        if output_file is not None:
            plt.savefig(output_file, dpi=300, bbox_inches="tight")
            print(f"3D Plot saved to {output_file}")

        # Show the plot
        plt.show()

    def plot_system_without_solutions(self, objective_func, constraint_funcs):
        """
        Plots a system to optimize with multiple constraints.

        Parameters:
        - objective_func (function): Objective function.
        - constraint_funcs (list of functions): List of constraint functions to visualize.
        """
        # Define the range for the parameters
        x1_vals = np.linspace(*self.x_range, self.resolution)  # Range of x values
        x2_vals = np.linspace(*self.y_range, self.resolution)  # Range of y values
        X1, X2 = np.meshgrid(x1_vals, x2_vals)  # Create a 2D grid for x and y values

        # Initialize arrays for the function values and constraint status
        Z = np.zeros_like(X1)  # To store function values
        constraint_mask = np.zeros_like(X1, dtype=bool)  # To store feasible points

        # Evaluate the function and the constraints
        for i in range(X1.shape[0]):
            for j in range(X1.shape[1]):
                # Evaluate objective function at the current grid point
                samples = objective_func([X1[i, j], X2[i, j]])
                # Use the mean as the representative value
                Z[i, j] = np.mean(samples)
                # Check if the point satisfies all constraints
                constraint_mask[i, j] = all(constraint([X1[i, j], X2[i, j]]) == 0 for constraint in constraint_funcs)

        # Apply the mask to exclude infeasible points
        Z_masked = np.ma.masked_where(~constraint_mask, Z)

        # Plot the contour
        plt.figure(figsize=(10, 8))

        # Contour plot for the empirical function
        contour = plt.contour(X1, X2, Z, levels=self.levels, cmap='viridis', alpha=0.5)
        plt.clabel(contour, inline=True, fontsize=10)

        # Contour plot for the masked (feasible) area
        contour_filled = plt.contourf(X1, X2, Z_masked, levels=self.levels, cmap='coolwarm', alpha=0.8)

        # Add a colorbar to represent the function values
        plt.colorbar(contour_filled, label="Mean value (Feasible Area)")

        # Highlight the feasible region boundary (constraint)
        plt.contour(
            X1, X2, constraint_mask.astype(int),
            levels=[0.5],
            colors="red",
            linestyles="--",
            linewidths=2
        )

        # Add title and axis labels
        plt.title("Contour Plot with Constraints")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.legend(["Constraint Boundary"])
        # Display the plot
        plt.show()

    # Visualization function
    def plot_trajectories_multiple_constraints(self, 
        solutions_list, labels, objective_func,
        constraint_funcs=None, 
        constraint_labels=None,
        show_objective=True, 
        show_constraints=True, 
        objective_colorbar_label="Objective Function Values",
        threshold=0.1,
    ):
        """
        Plots trajectories of optimization algorithms with multiple constraints.

        Parameters:
        - solutions_list (list of lists): Solutions for different methods.
        - labels (list of str): Labels for the trajectories.
        - constraint_funcs (list of functions): List of constraint functions to visualize.
        - objective_func (function): Objective function.
        - constraint_funcs (list of functions or None): List of constraint functions. Default is None.
        - constraint_labels (list of str or None): List of labels for the constraints. If None, generic names will be used.
        """
        x1_vals = np.linspace(*self.x_range, 400)
        x2_vals = np.linspace(*self.y_range, 400)
        X1, X2 = np.meshgrid(x1_vals, x2_vals)

        plt.figure(figsize=(10, 8))
        
        # Initialize arrays for the function values and constraint status
        Z = np.zeros_like(X1)
        
        # Evaluate the objective function
        if show_objective:
            for i in range(X1.shape[0]):
                for j in range(X1.shape[1]):
                    Z[i, j] = np.mean(objective_func([X1[i, j], X2[i, j]]))

            contour = plt.contour(X1, X2, Z, levels=self.levels, cmap="viridis", alpha=0.5)
            plt.clabel(contour, inline=True, fontsize=10)
            contour_filled = plt.contourf(X1, X2, Z, levels=self.levels, cmap="coolwarm", alpha=0.8)
            plt.colorbar(contour_filled, label=objective_colorbar_label)

        # Plotting trajectories of solutions
        for solutions, label in zip(solutions_list, labels):
            plt.plot([sol[0] for sol in solutions], [sol[1] for sol in solutions], marker='o', label=label)

        # Constraints as contours
        if show_constraints and constraint_funcs is not None:
            # Define a list of unique colormaps for each constraint
            colormaps = [
                "RdYlBu", "Blues", "Greens", "ocean", "piper", "inferno", "magma", "cividis", 
                "coolwarm", "PuOr"
            ]

            # Use provided labels or generate generic ones
            if constraint_labels is None:
                constraint_labels = [f"Constraint {idx + 1}" for idx in range(len(constraint_funcs))]
            
            for idx, constraint in enumerate(constraint_funcs):
                constraint_values = np.vectorize(lambda x, y: np.abs(constraint([x, y])))(X1, X2)
                levels = np.linspace(0, threshold, num=10)
                
                # Select a colormap for the current constraint
                cmap = colormaps[idx % len(colormaps)]

                # Get the label from the provided list
                label = constraint_labels[idx] if idx < len(constraint_labels) else f"Constraint {idx + 1}"
                plt.contour(X1, X2, constraint_values, levels=levels, cmap=cmap, alpha=0.7, label=label)
                #plt.colorbar(label=f"{label} Deviation")

        plt.title("Trajectories: Optimization Methods with Multiple Constraints")
        plt.xlabel("$x_0$")
        plt.ylabel("$x_1$")
        plt.legend()
        plt.grid(True)
        plt.show()


    def plotv2(
        self, 
        objective_func, 
        constraint_funcs=None, 
        constraint_labels=None, 
        show_objective=True, 
        show_constraints=True, 
        solution_point=None, 
        output_file=None, 
        threshold=0.1,
        title="System Plot with Constraints and Solution Point",
        xlabel="Slope",
        ylabel="Intersect",
        objective_colorbar_label="Objective Function Values",
        solution_label="Maximum"
    ):
        """
        Plots the objective function and optionally the constraints, highlighting a solution point if provided.
        Saves the plot to a file if output_file is specified.

        Additional functionality: Fits and plots a straight line through constraint evaluations.
        """
        # Define the range for the parameters
        x1_vals = np.linspace(*self.x_range, self.resolution)
        x2_vals = np.linspace(*self.y_range, self.resolution)
        X1, X2 = np.meshgrid(x1_vals, x2_vals)

        # Initialize arrays for the function values and constraint status
        Z = np.zeros_like(X1)
        
        # Evaluate the objective function
        if show_objective:
            for i in range(X1.shape[0]):
                for j in range(X1.shape[1]):
                    Z[i, j] = np.mean(objective_func([X1[i, j], X2[i, j]]))

        # Plot
        plt.figure(figsize=(10, 8))
        
        # Objective function contour
        if show_objective:
            contour = plt.contour(X1, X2, Z, levels=self.levels, cmap="viridis", alpha=0.5)
            plt.clabel(contour, inline=True, fontsize=10)
            contour_filled = plt.contourf(X1, X2, Z, levels=self.levels, cmap="coolwarm", alpha=0.8)
            plt.colorbar(contour_filled, label=objective_colorbar_label)

        # Constraints as contours
        if show_constraints and constraint_funcs is not None:
            if constraint_labels is None:
                constraint_labels = [f"Constraint {idx + 1}" for idx in range(len(constraint_funcs))]
            
            interpolated_lines = []  # Store interpolation data for legend
            for idx, constraint in enumerate(constraint_funcs):
                # Evaluate the constraint over the grid
                constraint_values = np.vectorize(lambda x, y: np.abs(constraint([x, y])))(X1, X2)
                levels = np.linspace(0, threshold, num=10)
                
                # Plot constraint as a contour
                plt.contour(X1, X2, constraint_values, levels=levels, cmap="Wistia", alpha=0.7)
                
                # Gather boundary points where constraint is satisfied
                satisfied_points = np.argwhere(constraint_values < threshold)
                if satisfied_points.size > 0:
                    x_satisfied = X1[satisfied_points[:, 0], satisfied_points[:, 1]]
                    y_satisfied = X2[satisfied_points[:, 0], satisfied_points[:, 1]]

                    # Fit a straight line
                    if len(x_satisfied) > 1 and len(y_satisfied) > 1:
                        coeffs = np.polyfit(x_satisfied, y_satisfied, deg=1)
                        line_label = f"{constraint_labels[idx]} (fit: y = {coeffs[0]:.2f}x + {coeffs[1]:.2f})"
                        interpolated_lines.append((coeffs, line_label))
                        plt.plot(
                            x1_vals,
                            coeffs[0] * x1_vals + coeffs[1],  # Line equation: y = mx + b
                            label=line_label,
                            linestyle='--',
                            linewidth=2
                        )
        
        # Plot the solution point if provided
        if solution_point is not None:
            plt.scatter(*solution_point, color="blue", label=solution_label, zorder=5, edgecolor='black')

        # Add labels and title
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)

        # Add legend
        plt.legend(loc="upper right")

        # Save to file if specified
        if output_file is not None:
            plt.savefig(output_file, dpi=600, bbox_inches="tight")
            print(f"Plot saved to {output_file}")

        # Show the plot
        plt.show()