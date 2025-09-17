from parameters import Parameters, VariedInfectionDurationResponse
from simulation import Simulation
import numpy as np


def create_model(dates, simulation_period_basic_info):
    """Returns a model function with a fixed simulation_period_basic_info."""
    def model(params):
        # Parse the parameters from the dictionary 'params'
        rate_from_S_to_E = params["rate_from_S_to_E"]
        rate_from_E_to_I = params["rate_from_E_to_I"]
        rate_from_symI_to_R = params["rate_from_symI_to_R"]  # as per your usage snippet
        rate_from_asymI_to_R = params["rate_from_asymI_to_R"]
        asym_hazard_multiplier = params["asym_hazard_multiplier"]
        daily_spontaneous_prob = params["daily_spontaneous_prob"]

        asym_fraction = 0.3

        # For clarity, just show how you might instantiate your classes:
        initial_exposed_count = 1  # from your snippet
        repetitions_per_theta_config = 1  # from your snippet

        parameters = Parameters(repetitions_per_theta_config, initial_exposed_count, asym_hazard_multiplier)
        parameters.infection_duration = VariedInfectionDurationResponse(rate_from_S_to_E=rate_from_S_to_E,
                                                                        rate_from_E_to_I=rate_from_E_to_I, 
                                                                        rate_from_asymI_to_R=rate_from_asymI_to_R, 
                                                                        rate_from_symI_to_R=rate_from_symI_to_R, 
                                                                        asym_fraction=asym_fraction, 
                                                                        asym_hazard_multiplier=asym_hazard_multiplier,
                                                                        daily_spontaneous_prob=daily_spontaneous_prob)

        simulation = Simulation(
            dates, 
            simulation_period_basic_info, 
            parameters, 
            simulation_period_basic_info.AllFacilityNames
        )
        simulation.run(if_plot_seperate=False)
        
        infected_counts = np.array(list(simulation.stat.I_NewDaily_agg.values()))[:,0].astype(np.int32)
        # Scale data within range 0-1
        if infected_counts.max() != 0:
            infected_counts = (infected_counts/infected_counts.max()).tolist()
        else:
            infected_counts = (np.zeros(len(infected_counts))).tolist()
        return {"infected": infected_counts}
    
    return model  # Return the function itself