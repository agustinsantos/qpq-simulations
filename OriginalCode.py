import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import random_correlation
import seaborn as sns

#!pip install pycop --quiet

from pycop import simulation

def calculate_numerical_gradients(u, compute_score, initial_weight_vector,
                                  epsilon,
                                  penalty, goal_utils, goal_tasks
                                  ):
  '''
    Calculate numerical gradients
    Parameters:
    - u: coefs. point  to compute
    - compute_score
    - initial_weight_vector:
    - epsilon = 1e-4
    - penalty: function to compute the penalty for constraints
    - kwargs: parameters to penalty function
  '''
  perturb_vector = np.zeros(initial_weight_vector.shape)
  numerical_gradients_vector = [0, 0]

  #Calculate the numerical gradient for each weight (2xplayers).
  for i in range(2, len(initial_weight_vector)):
    #print("i:", i)
    perturb_vector[i] = epsilon

    temp_vector = initial_weight_vector - perturb_vector
    costOne = compute_score(u, temp_vector, penalty, goal_utils, goal_tasks)
    #print("CostOne:",  costOne)

    temp_vector = initial_weight_vector + perturb_vector
    costTwo = compute_score(u, temp_vector, penalty, goal_utils, goal_tasks)
    #print("CostTwo:",  costTwo)

    ls = (costTwo - costOne)/(2*epsilon)
    #print("Gradient:",  ls)
    numerical_gradients_vector.append(ls)
    perturb_vector[i] = 0

  numerical_gradients_vector = np.array(numerical_gradients_vector)
  #print("Gradient vector:",  numerical_gradients_vector)
  return numerical_gradients_vector.ravel()

# gradient descent algorithm with adam
# https://machinelearningmastery.com/adam-optimization-from-scratch/
def adam(g, m, v, t, learning_rate, beta1 = 0.8, beta2= 0.999, eps=1e-8):
  '''
  # g: Gradient vector
  # m, v: array for the first and second moments
  # t: iteration number
  # learning_rate: learning rate. Recomended = 0.2
  # factor for average gradient
  beta1 = 0.8
  # factor for average squared gradient
  beta2 = 0.999
  '''
  diff = [0.0 for _ in range(g.shape[0])]
  # build a solution one variable at a time
  for i in range(2, g.shape[0]):
    # m(t) = beta1 * m(t-1) + (1 - beta1) * g(t)
    m[i] = beta1 * m[i] + (1.0 - beta1) * g[i]
    # v(t) = beta2 * v(t-1) + (1 - beta2) * g(t)^2
    v[i] = beta2 * v[i] + (1.0 - beta2) * g[i]**2
    # mhat(t) = m(t) / (1 - beta1(t))
    mhat = m[i] / (1.0 - beta1**(t+1))
    # vhat(t) = v(t) / (1 - beta2(t))
    vhat = v[i] / (1.0 - beta2**(t+1))

    # x(t) = x(t-1) - alpha * mhat(t) / (sqrt(vhat(t)) + eps)
    diff[i] = - learning_rate * mhat / (np.sqrt(vhat) + eps)

  return diff

def sgd(vals, qpq_cost, goal_utils, goal_tasks, calculate_gradients,
        start, learn_rate=0.1, batch_size=1, n_iter=50,
        tolerance=1e-06, dtype="float64",
        method = "Adam", random_state=None):

    # Checking if the calculate_gradients is callable
    if not callable(calculate_gradients):
        raise TypeError("'calculate_gradients' must be callable")

    # Checking if the cost of QPQ is callable
    if not callable(qpq_cost):
        raise TypeError("'qpq_cost' must be callable")

    # Setting up the data type for NumPy arrays
    dtype_ = np.dtype(dtype)

    n_players = vals.shape[0]
    n_obs = vals.shape[1]
    xy = vals

    # Initializing the random number generator
    seed = None if random_state is None else int(random_state)
    rng = np.random.default_rng(seed=seed)

    # Initializing the values of the variables
    vector = np.array(start, dtype=dtype_)

    # Setting up and checking the learning rate
    learn_rate = np.array(learn_rate, dtype=dtype_)
    if np.any(learn_rate <= 0):
        raise ValueError("'learn_rate' must be greater than zero")

    # Setting up and checking the size of minibatches
    batch_size = int(batch_size)
    if not 0 < batch_size <= n_obs:
        raise ValueError(
            "'batch_size' must be greater than zero and less than "
            "or equal to the number of observations"
        )

    # Setting up and checking the maximal number of iterations
    n_iter = int(n_iter)
    if n_iter <= 0:
        raise ValueError("'n_iter' must be greater than zero")

    # Setting up and checking the tolerance
    tolerance = np.array(tolerance, dtype=dtype_)
    if np.any(tolerance <= 0):
        raise ValueError("'tolerance' must be greater than zero")

    history_score = []
    history_coefs = []

    if (method == "Adam"):
      # initialize first and second moments
      num_coefs = len(start)
      m = [0.0 for _ in range(num_coefs)]
      v = [0.0 for _ in range(num_coefs)]
      t = 0

    # Performing the gradient descent loop
    for iter in range(n_iter):
        # Shuffle x and y
        rng.shuffle(xy)

        # Performing minibatch moves
        for start in range(0, n_obs, batch_size):
            stop = start + batch_size
            #print("start=", start, "stop=", stop, "n_obs=", n_obs)
            x_batch, y_batch = xy[0, start:stop], xy[1, start:stop]
            #print("batchs:", x_batch, y_batch)

            # calculating QPQ score
            score = qpq(u, vector, penalty, goal_utils, goal_tasks)

            history_score.append(score)

            #print("Score history:", history_score)
            #print("Coefs history: ", history_coefs)

            grad = calculate_gradients(u, qpq, vector, 1e-4, penalty, goal_utils, goal_tasks)

            if (method == "Adam"):
              diff = adam(grad, m, v, t, learn_rate)
              t += 1
            else: # Standard
              diff = -learn_rate * grad

            # Updating the values of the variables
            vector += diff
            #print("Diff", diff)
            #print("Vector", vector)

            history_coefs.append(vector.copy())
            #print("history_coefs", history_coefs)
            # Checking if the absolute difference is small enough
            if np.all(np.abs(diff) <= tolerance):
                break

        if (iter % 5 == 0 or iter == n_iter-1):
            print("iteraction:", iter, "last gradient", grad, "vector:", vector, "and score", score)
    return vector if vector.shape else vector.item(), history_score, history_coefs

# psitransform is a vectorized function that applies linear transformations to
# an array of data.
# lambdas is a matrix with the coefs of the linear transformation for each player
def psitransform(a, lambdas, player):
    return lambdas[player][0]*a + lambdas[player][1]

# apply_transform applies the linear transformation to a matrix of players values
def apply_transform(vals, lambdas):
  tmp_lambdas = lambdas.reshape((int(len(lambdas)/2),2))
  u_transformed = np.array([[psitransform(v, tmp_lambdas, index) for v in row] for index, row in enumerate(vals)])
  return u_transformed

# for instance
# l = [2, 3, 10, 2]
# print(apply_transform(u, l))

def penalty(utils, counts, q, goal_utils, goal_tasks):
  w = 5.0
  # print(utils, counts, goal_utils, goal_tasks)
  return w*(np.power(utils - goal_utils, q).sum() + np.power(counts - goal_tasks, q).sum())
  #return w*(np.power(utils - goal_utils, q).sum())

# Aplica QPQ a los valores declarados por los jugadores
# y calcula el coste de la solución a minimizar
# utiliza funciones de penalización para las restricciones
# vals:  valores de los jugadores. una matriz de jugadoresxmuestras
# lambdas is a matrix with the coefs of the linear transformation for each player
# penalty: una función para aplicar las constraints
def qpq(vals, lambdas,  penalty, goal_utils, goal_tasks, debug=False):

  # Se aplica la trasformada a los valores declarados
  vals_transformed = apply_transform(vals, lambdas)

  # Se determina el jugador ganador por ronda
  winners = np.argmin(vals_transformed, axis=0, keepdims=True)

  # Se obtiene el valor ganador. Es decir el menor valors transformado
  min_vals = np.take_along_axis(vals, winners, axis=0).flatten()

  # Se determina cuantas veces a ganado cada jugador y su utilidad
  values, counts = np.unique(winners, return_counts=True)
  # print(values, counts)

  players = vals.shape[0]
  rounds = vals.shape[1]
  winners = winners.flatten()
  utilities = np.zeros(players)
  for k in range(rounds):
    utilities[winners[k]] += vals[winners[k]][k]

  final_utility = min_vals.sum()/rounds
  tasks_per_player = np.zeros(players)
  for p in range(players):
    # find first index position where values is equal to player p
    # and compute the % of tasks
    indpos = np.where(values==p)
    #print(indpos)
    if (indpos[0].size > 0):
      #print(indpos[0][0], counts[indpos[0][0]])
      tasks_per_player = counts[np.where(values==p)[0][0]]/rounds

  utility_per_player = utilities/rounds
  mean_utility_per_player = utility_per_player/final_utility

  score = final_utility + penalty(mean_utility_per_player, tasks_per_player, 2, goal_utils, goal_tasks)

  if (debug):
    print("Valores declarados:", vals)
    print("Valores transformados:", vals_transformed)
    print("Asignación al jugador:", winners)
    print("Vector de utilidades finales", utilities)

    print("Utilidad final del sistema:", final_utility)
    print("Media de tareas por jugador:", tasks_per_player)
    print("Media de utilidad por jugador:", utility_per_player)
    print("Valor a optimizar:", score)

  return score

players = 2 # dimension
samples = 50000 # sample size

from scipy.stats import random_correlation
seed = 1234567890
rng = np.random.default_rng(seed)
rho1 = 0.0 #-0.5
corrMatrix = np.array([[1, rho1], [rho1, 1]])
print(corrMatrix)

u = simulation.simu_gaussian(players, samples, corrMatrix)

goal_utils = [1/2, 1/2]
goal_tasks = [1/2, 1/2]
# define the total iterations
n_iter = 50
# steps size
learn_rate = 0.02
vector, history_score, history_psi = sgd(u, qpq, goal_utils, goal_tasks, calculate_numerical_gradients, start=[1, 0, 0.5, 0.5], learn_rate=learn_rate, batch_size=2500, n_iter=n_iter, method = "SGD", random_state=seed)

