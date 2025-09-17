import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import os

# # Load your data
# current_directory = os.getcwd()  # Get the current working directory
# parent_directory = os.path.abspath(os.path.join(current_directory, os.pardir))
# cases_by_day_data_path = parent_directory+"\\raw_data\\cases-by-day.csv"
# data = pd.read_csv(cases_by_day_data_path, parse_dates=["date_of_interest"])
# # data = pd.read_csv('cases-by-day.csv')

# #data['CASE_COUNT_7DAY_AVG_SUM'] = data['CASE_COUNT_7DAY_AVG'].rolling(window=11, min_periods=1).sum()

# # Define start date and end date
# real_data_start_date = "2020-03-10"
# SIM_LEGNTH = 70
# start_date = pd.to_datetime(real_data_start_date)
# end_date = start_date + pd.Timedelta(days=SIM_LEGNTH)
# # Filter rows within the date range
# filtered_df = data[(data['date_of_interest'] >= start_date) & (data['date_of_interest'] < end_date)]
# cases = filtered_df.set_index("date_of_interest")["CASE_COUNT_7DAY_AVG"][:SIM_LEGNTH]

# # cases = data['CASE_COUNT_7DAY_AVG'].values[:50]  # Only first 60 days

# # Time vector for first 60 days
# t_data = np.arange(len(cases))


# Define model
def seir_model0(t, y, params):
    beta_a, beta_s, sigma, gamma_a, gamma_s, testing_rate, asymptomatic_rate = params
    S, E, Ia, Is, R, Qe, Qia, Qis = y
    N = S + E + Ia + Is + R + Qe + Qia + Qis
    

    dS_dt = -(beta_a * Ia + beta_s * Is) * S / N
    dE_dt = (beta_a * Ia + beta_s * Is) * S / N - sigma * E - testing_rate * E
    dIa_dt = sigma * E * asymptomatic_rate - gamma_a * Ia - testing_rate * Ia
    dIs_dt = sigma * E * (1 - asymptomatic_rate) - gamma_s * Is - testing_rate * Is
    dR_dt = gamma_a * Ia + gamma_s * Is + gamma_a * Qia + gamma_s * Qis

    dQe_dt = testing_rate * E - sigma * Qe
    dQia_dt = testing_rate * Ia + sigma * Qe * asymptomatic_rate - gamma_a * Qia
    dQis_dt = testing_rate * Is + sigma * Qe * (1 - asymptomatic_rate) - gamma_s * Qis

    return [dS_dt, dE_dt, dIa_dt, dIs_dt, dR_dt, dQe_dt, dQia_dt, dQis_dt]

# Define model
def seir_model(t, y, params):
    # asym_multiplier, beta_s, sigma, gamma_a, gamma_s, daily_spontaneous_rate, asymptomatic_rate = params
    asym_multiplier, beta_s, sigma, gamma_a, gamma_s, asymptomatic_rate = params
    S, E, Ia, Is, R = y
    N = S + E + Ia + Is + R
    

    dS_dt = -(asym_multiplier * beta_s * Ia + beta_s * Is) * S / N
    dE_dt = (asym_multiplier * beta_s * Ia + beta_s * Is) * S / N - sigma * E
    dIa_dt = sigma * E * asymptomatic_rate - gamma_a * Ia
    dIs_dt = sigma * E * (1 - asymptomatic_rate) - gamma_s * Is
    dR_dt = gamma_a * Ia + gamma_s * Is

    return [dS_dt, dE_dt, dIa_dt, dIs_dt, dR_dt]

# Simulate function
def simulate0(params):
    N = 8.25e6
    E0 = 5000
    initial_conditions = [N-2*E0, E0, E0, E0, 0, 0, 0, 0]
    t_span = (0, len(cases))
    t_eval = np.arange(len(cases))

    sol = solve_ivp(lambda t, y: seir_model(t, y, params), t_span, initial_conditions, t_eval=t_eval)
    model_Is = sol.y[3] + sol.y[7]  # symptomatic + quarantined symptomatic
    daily_new_cases = np.diff(model_Is, prepend=model_Is[0])
    return daily_new_cases

# Simulate function
def simulate(params, ground_truth):
    N = 8.25e6
    E0 = 5000
    initial_conditions = [N-2*E0, E0, E0, E0, 0]
    t_span = (0, len(ground_truth))
    t_eval = np.arange(len(ground_truth))

    sol = solve_ivp(lambda t, y: seir_model(t, y, params), t_span, initial_conditions, t_eval=t_eval)
    model_Is = sol.y[3]  # symptomatic
    daily_new_cases = np.diff(model_Is, prepend=model_Is[0])
    # Replace elements < 0 with 1e-6
    daily_new_cases[daily_new_cases < 0] = 1e-6
    return daily_new_cases

# Define distance
def distance0(simulated, observed):
    return np.sum((simulated - observed)**2)

def distance(simulated, observed):
    # Check for invalid simulated data
    if not np.all(np.isfinite(simulated)):
        return 1e6  # Large but finite value to effectively reject this run

    # weighting scheme: infection cases in later days get more weight than that of early days.
    days = np.arange(len(simulated))
    SCALE_FACTOR1 = 0.04
    polynomial_weights = SCALE_FACTOR1 * (days)**2
    SCALE_FACTOR2 = 0.25
    linear_weights = SCALE_FACTOR2 * days + 5

    # Compute the squared differences
    squared_diff = (simulated - observed) ** 2

    # Multiply the squared differences by the weights
    weighted_loss = np.array([max(polynomial_weights[d], linear_weights[d]) for d in days]) * squared_diff
        
    # Sum over all days
    SCALE_FACTOR3 = 0.2 # 0.05
    sim_weighted_distance = np.sum(weighted_loss) * SCALE_FACTOR3
    return np.nan_to_num(sim_weighted_distance, nan=1e6, posinf=1e6, neginf=1e6)  # Avoid NaNs


# SMC-ABC setup
def smc_abc0(N_particles=100, N_iterations=20, epsilon_decay=0.5, particles=None, weights=None, epsilons=None):
    if (particles is None) and (weights is None) and (epsilon is None):
        particles = np.column_stack([
            np.random.uniform(0.3, 1.0, N_particles),  # beta_a
            np.random.uniform(0.3, 1.0, N_particles),  # beta_s
            np.random.uniform(0.1, 1.0, N_particles),  # sigma
            np.random.uniform(0.05, 0.2, N_particles), # gamma_a
            np.random.uniform(0.05, 0.2, N_particles), # gamma_s
            np.random.uniform(0.01, 0.5, N_particles), # testing_rate
            np.random.uniform(0.1, 0.9, N_particles)   # asymptomatic_rate
        ])
        weights = np.ones(N_particles) / N_particles
        epsilons = []

    for iteration in range(N_iterations):
        simulated_distances = []
        for i in range(N_particles):
            params = particles[i]
            sim_cases = simulate(params)
            dist = distance(sim_cases, cases)
            simulated_distances.append(dist)

        simulated_distances = np.array(simulated_distances)
        epsilon = np.quantile(simulated_distances, 0.5)  # Median distance
        epsilons.append(epsilon)

        new_particles = []
        new_weights = []

        while len(new_particles) < N_particles:
            idx = np.random.choice(np.arange(N_particles), p=weights)
            params_i = particles[idx]
            params_prop = params_i + np.random.normal(0, 0.02, size=7)

            # Clip to bounds
            params_prop[0] = np.clip(params_prop[0], 0.1, 1.5)  # beta_a
            params_prop[1] = np.clip(params_prop[1], 0.1, 1.5)  # beta_s
            params_prop[2] = np.clip(params_prop[2], 0.05, 1.0) # sigma
            params_prop[3] = np.clip(params_prop[3], 0.02, 0.5) # gamma_a
            params_prop[4] = np.clip(params_prop[4], 0.02, 0.5) # gamma_s
            params_prop[5] = np.clip(params_prop[5], 0.001, 0.5)# testing_rate
            params_prop[6] = np.clip(params_prop[6], 0.1, 0.9)  # asymptomatic_rate

            sim_cases = simulate(params_prop)
            dist = distance(sim_cases, cases)
            if dist < epsilon:
                new_particles.append(params_prop)
                new_weights.append(1.0)

        particles = np.array(new_particles)
        weights = np.array(new_weights) / np.sum(new_weights)

        print(f"Iteration {iteration+1}: epsilon={epsilon:.2f}")

    return particles, epsilons, weights

# SMC-ABC setup
def smc_abc(ground_truth, N_particles=100, N_iterations=20, epsilon_decay=0.5, particles=None, weights=None, epsilons=None, distance=distance, start_iteration=0):
    if (particles is None) and (weights is None) and (epsilons is None):
        particles = np.column_stack([
            np.random.uniform(0.001, 0.3, N_particles),  # asym_multiplier
            np.random.uniform(0.2, 1.0, N_particles),  # beta_s
            np.random.uniform(0.01, 1.0, N_particles),  # sigma
            np.random.uniform(0.01, 0.5, N_particles), # gamma_a
            np.random.uniform(0.01, 0.5, N_particles), # gamma_s
            np.random.uniform(0.001, 0.5, N_particles), # daily_spontaneous_rate
            np.random.uniform(0.01, 0.9, N_particles)   # asymptomatic_rate
        ])
        weights = np.ones(N_particles) / N_particles
        epsilons = []

    for iteration in range(N_iterations):
        simulated_distances = []
        for i in range(N_particles):
            params = particles[i]
            sim_cases = simulate(params, ground_truth)
            dist = distance(sim_cases, ground_truth)
            simulated_distances.append(dist)

        simulated_distances = np.array(simulated_distances)
        epsilon = np.quantile(simulated_distances, 0.5)  # Median distance
        epsilons.append(epsilon)

        new_particles = []
        new_weights = []

        while len(new_particles) < N_particles:
            idx = np.random.choice(np.arange(N_particles), p=weights)
            params_i = particles[idx]
            params_pertub = params_i + np.random.normal(0, 0.02, size=7)

            # Clip to bounds
            params_pertub[0] = np.clip(params_pertub[0], 0.0001, 0.3)  # asym_multiplier
            params_pertub[1] = np.clip(params_pertub[1], 0.01, 1.5)  # beta_s
            params_pertub[2] = np.clip(params_pertub[2], 0.01, 1.0) # sigma
            params_pertub[3] = np.clip(params_pertub[3], 0.01, 0.5) # gamma_a
            params_pertub[4] = np.clip(params_pertub[4], 0.01, 0.5) # gamma_s
            params_pertub[5] = np.clip(params_pertub[5], 0.001, 0.5)# daily_spontaneous_rate
            params_pertub[6] = np.clip(params_pertub[6], 0.01, 0.9)  # asymptomatic_rate

            sim_cases = simulate(params_pertub, ground_truth)
            dist = distance(sim_cases, ground_truth)
            if dist < epsilon:
                new_particles.append(params_pertub)
                new_weights.append(1.0)

        particles = np.array(new_particles)
        weights = np.array(new_weights) / np.sum(new_weights)

        print(f"Iteration {iteration+start_iteration+1}: epsilon={epsilon:.2f}")

    return particles, epsilons, weights, iteration+start_iteration

# # Run SMC-ABC
# particles, epsilons, weights = smc_abc(N_iterations=30)

# # Find best particle
# best_particle = None
# best_distance = np.inf

# for i in range(len(particles)):
#     sim_cases = simulate(particles[i])
#     dist = distance(sim_cases, cases)
#     if dist < best_distance:
#         best_distance = dist
#         best_particle = particles[i]

# print("Best particle parameters (fitted to first 70 days):")
# print(f"beta_a={best_particle[0]:.4f}, beta_s={best_particle[1]:.4f}, sigma={best_particle[2]:.4f},")
# print(f"gamma_a={best_particle[3]:.4f}, gamma_s={best_particle[4]:.4f}, testing_rate={best_particle[5]:.4f}, asymptomatic_rate={best_particle[6]:.4f}")

# # Simulate best model
# simulated_cases = simulate(best_particle)

# # Plot observed vs simulated for first 70 days
# plt.figure(figsize=(12, 6))
# plt.plot(t_data, cases.values, label='Observed Cases (First 60 Days)', linewidth=2)
# plt.plot(t_data, simulated_cases, label='Model Prediction (First 60 Days)', linewidth=2, linestyle='--')
# plt.xlabel('Time (days)')
# plt.ylabel('Daily Cases')
# plt.title('Observed vs Simulated Cases (First 60 Days)')
# plt.legend()
# plt.grid()
# plt.show()





######################### Use pyABC ##############################
import logging
# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_model(observed_data):
    def seir_model(params):
        # Simulate data using the provided parameters
        sim_data = simulate_pyabc(params, observed_data)
        return {"data": sim_data}
    return seir_model

def distance_modified(simulated, observed):
    # Check for invalid simulated data
    if not np.all(np.isfinite(simulated)):
        return 1e6  # Large but finite value to effectively reject this run

    # weighting scheme: infection cases in later days get more weight than that of early days.
    days = np.arange(len(simulated))
    SCALE_FACTOR1 = 0.04
    polynomial_weights = SCALE_FACTOR1 * (days)**2
    SCALE_FACTOR2 = 0.25
    linear_weights = SCALE_FACTOR2 * days + 10

    # Compute the squared differences
    squared_diff = (simulated - observed) ** 2

    # Multiply the squared differences by the weights
    weighted_loss = np.array([max(polynomial_weights[d], linear_weights[d]) for d in days]) * squared_diff
        
    # Sum over all days
    SCALE_FACTOR3 = 0.2 # 0.05
    sim_weighted_distance = np.sum(weighted_loss) * SCALE_FACTOR3

    # Ensure finite distance
    if not np.isfinite(sim_weighted_distance):
        logger.warning(f"Non-finite distance: {sim_weighted_distance}")
        return 1e6
    return np.nan_to_num(sim_weighted_distance, nan=1e6, posinf=1e6, neginf=1e6)  # Avoid NaNs

# Define model
def seir_model(t, y, params):
    asym_multiplier, beta_s, sigma, gamma_a, gamma_s, asymptomatic_rate, spontaneous_prob = params
    S, E, Ia, Is, R = y
    N = S + E + Ia + Is + R    

    dS_dt = -spontaneous_prob * S - (asym_multiplier * beta_s * Ia + beta_s * Is) * S / N
    dE_dt = spontaneous_prob * S + (asym_multiplier * beta_s * Ia + beta_s * Is) * S / N - sigma * E
    dIa_dt = sigma * E * asymptomatic_rate - gamma_a * Ia
    dIs_dt = sigma * E * (1 - asymptomatic_rate) - gamma_s * Is
    dR_dt = gamma_a * Ia + gamma_s * Is

    return [dS_dt, dE_dt, dIa_dt, dIs_dt, dR_dt]

# Simulate function
def simulate_pyabc(params, ground_truth):
    N = 186000
    E0 = 24
    initial_conditions = [N-2*E0, E0, E0, E0, 0]
    t_span = (0, len(ground_truth))
    t_eval = np.arange(len(ground_truth))

    # Extract parameters from dictionary to tuple
    param_tuple = (
        params['asym_multiplier'],
        params['beta_s'],
        params['sigma'],
        params['gamma_a'],
        params['gamma_s'],
        params['asymptomatic_rate'],
        params['spontaneous_prob']
    )

    sol = solve_ivp(lambda t, y: seir_model(t, y, param_tuple), t_span, initial_conditions, t_eval=t_eval)
    model_Is = sol.y[3]  # symptomatic
    daily_new_cases = np.diff(model_Is, prepend=model_Is[0])
    # Replace elements < 0 with 1e-6
    daily_new_cases[daily_new_cases < 0] = 1e-6

    # Scale data within range 0-1
    if daily_new_cases.max() > 1e-6:
        daily_new_cases = (daily_new_cases/daily_new_cases.max()).tolist()
    else:
        daily_new_cases = (np.zeros(len(daily_new_cases))).tolist()

    # Check for invalid output
    if not np.all(np.isfinite(daily_new_cases)):
        logger.warning(f"Invalid infected counts for params {params}, returning zeros")
        return np.full_like(daily_new_cases, 1e6) # Will yield high distance
    return daily_new_cases