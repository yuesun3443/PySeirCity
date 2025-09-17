from parameters import Parameters, VariedInfectionDurationResponse
from interventions import DefaultTesting
from simulation import Simulation
import torch
import numpy as np
import logging


# Setup basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_model(dates, 
                 simulation_period_basic_info, 
                 ma_manager,
                 f_manager,
                 device):
    """Returns a model function with a fixed simulation_period_basic_info."""
    def SEIR_model(params):
        """
        Given a dict of parameters, run your agent-based SEIR model (with your classes),
        and return the daily infection counts in the same shape as 'observed_infections'.
        """
        try:
            # Parse the parameters from the dictionary 'params'
            rate_from_S_to_E = params["rate_from_S_to_E"]
            rate_from_E_to_I = params["rate_from_E_to_I"]
            rate_from_symI_to_R = params["rate_from_symI_to_R"]  # as per your usage snippet
            rate_from_asymI_to_R = params["rate_from_asymI_to_R"]
            asym_hazard_multiplier = params["asym_hazard_multiplier"]
            daily_spontaneous_prob = params["daily_spontaneous_prob"]
            asym_fraction = params["asym_fraction"]

            # For clarity, just show how you might instantiate your classes:
            initial_exposed_count = 1  # from your snippet
            repetitions_per_theta_config = 1  # from your snippet

            # Setup simulation parameters object:
            parameters = Parameters(repetitions_per_theta_config,
                                    initial_exposed_count,
                                    asym_hazard_multiplier)

            # Setup infection duration response:
            parameters.infection_duration = VariedInfectionDurationResponse(rate_from_S_to_E=rate_from_S_to_E,
                                                                            rate_from_E_to_I=rate_from_E_to_I,
                                                                            rate_from_asymI_to_R=rate_from_asymI_to_R,
                                                                            rate_from_symI_to_R=rate_from_symI_to_R,
                                                                            asym_fraction=asym_fraction,
                                                                            daily_spontaneous_prob=daily_spontaneous_prob,
                                                                            asym_hazard_multiplier=asym_hazard_multiplier)

            all_travelers_tensor = torch.tensor(sorted(simulation_period_basic_info.AllTravelers),
                                                dtype=torch.long,
                                                device=device)

            mask_mandate_blocks = None

            simulation = Simulation(
                dates,
                ma_manager,
                f_manager,
                mask_mandate_blocks,
                all_travelers_tensor,
                simulation_period_basic_info,
                parameters,
                device
            )

            # Run the simulation
            simulation.run(if_plot=False, if_plot_seperate=False)

            infected_counts = np.array(list(simulation.stat.I_NewDaily_agg.values()))[:,0].astype(np.int32)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.reset_max_memory_allocated()
            torch.cuda.reset_max_memory_cached()

            # Scale data within range 0-1
            if infected_counts.max() != 0:
                infected_counts = (infected_counts/infected_counts.max()).tolist()
            else:
                infected_counts = (np.zeros(len(infected_counts))).tolist()
            
            # Check for invalid output
            if not np.all(np.isfinite(infected_counts)):
                logger.warning(f"Invalid infected counts for params {params}, returning zeros")
                return {"infected": np.zeros(len(dates)).tolist()} # Will yield high distance

            return {"infected": infected_counts}
        except Exception as e:
            logger.error(f"Simulation failed with params {params}: {str(e)}")
            # Return a dummy output that matches observed data length
            return {"infected": np.zeros(len(dates)).tolist()}  # Will yield high distance

    return SEIR_model # Return the function itself