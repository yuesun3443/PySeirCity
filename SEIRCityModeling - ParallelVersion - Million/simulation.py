from datetime import datetime, timedelta
from typing import List, Union
from tqdm import tqdm
import numpy as np
import torch

from parameters import Parameters
from preprocessing import SimulationPeriodBasicInfo
from seirstat import Statistics
from facility import FacilityManager
from megaagent import MegaAgentManager


class Simulation:
    def __init__(self,
                 dates: List[datetime],
                 ma_manager: MegaAgentManager,
                 f_manager: FacilityManager,                 
                 all_travelers_tensor: torch.Tensor,
                 whole_simulation_period_bi: SimulationPeriodBasicInfo, 
                 parameters: Parameters, 
                 device,
                 mask_mandate_facilities_or_testing_population_count:Union[set,int]=None,
                 masking_dampening_tensor:torch.Tensor=None,  # used for sample mega agents for masking
                 testing_threshold:int=10000): # only when infected population is larger than this value, testing is initiated. 
        self.device = device
        self.dates = dates
        self.mask_mandate_facilities_or_testing_population_count = mask_mandate_facilities_or_testing_population_count
        self.TimeSteps = [i for i in range(1, 7)]
        self.testing_threshold = testing_threshold
        
        self.testing_active = False
        self.masking_active = False

        self.parameters = parameters
        self.TotalOperationCount = self.parameters.Iteration * len(self.dates)
        self.whole_simulation_period_bi = whole_simulation_period_bi
        # Create all Facility objects
        self.f_manager = f_manager
        # Create all MegaAgents
        self.ma_manager = ma_manager
        # initialize Statistics
        self.stat = Statistics(self.dates, ma_manager)

        # Create visit probs of all dates
        self.mega_agents_visit_probs = self.f_manager.prepare_all_mega_agent_visit_prob_matrices(self.ma_manager) # Shape: [num_mega_agents, num_facilities, num_time_steps]
        if masking_dampening_tensor is not None:
            self.mega_agents_visit_probs = self.mega_agents_visit_probs * masking_dampening_tensor
        # Create tensor of all travelers
        self.all_travelers_tensor = all_travelers_tensor


    def run(self, if_evenly_spaced:bool=True) -> None:
        """
        Specify the initial exposed count across the city.
        """
        print('Running', self.parameters.Iteration, 'repetitions.')
        print('Initial exposed:', self.parameters.initial_exposed_count)
        comp_time = (self.dates[-1] - self.dates[0]) + timedelta(days=1)
        print('Simulation days:', comp_time)

        # Setup the tqdm progress bar
        with tqdm(total=self.TotalOperationCount, desc="Overall Progress") as pbar:
            num_integers = self.all_travelers_tensor.numel()
            initial_traveler_statuses = torch.zeros(num_integers, device=self.device)
            # Randomly select given number of unique indices as infected
            initial_infected_indices = None
            if if_evenly_spaced:
                step_size = num_integers//self.parameters.initial_exposed_count
                initial_infected_indices = self.all_travelers_tensor[::step_size]
            else:
                initial_infected_indices = torch.randperm(num_integers)[:self.parameters.initial_exposed_count]
            # Assign the value 3 to the selected indices
            initial_traveler_statuses[initial_infected_indices] = 2
            traveler_statuses, E_tensor, Is_tensor, Ia_tensor, R_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor = MegaAgentManager.initialize_mega_agents_status(initial_traveler_statuses, self.all_travelers_tensor, self.device)
            
            for _ in range(self.parameters.Iteration):                
                self.run_one_iteration(pbar, traveler_statuses,
                                       E_tensor, Is_tensor, Ia_tensor, R_tensor, 
                                       Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor)
                traveler_statuses, E_tensor, Is_tensor, Ia_tensor, R_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor = MegaAgentManager.reset_all_mega_agents(initial_traveler_statuses, self.all_travelers_tensor, self.device)
                self.testing_active = False
                self.masking_active = False


    def plot_result(self, if_plot_seperate:bool=False, visualize_dates=None):
        if visualize_dates is not None:
            assert len(visualize_dates) == len(self.dates)
        else:
            visualize_dates = self.dates

        self.stat.plot_aggregated_progression(self.parameters, if_plot_seperate=if_plot_seperate, visualize_dates=visualize_dates)
        self.stat.plot_blocks_progressions(visualize_dates=visualize_dates)
        self.stat.plot_facility_hazard_progressions(visualize_dates=visualize_dates)


    def run_one_iteration(self, progess_bar, traveler_statuses,
                          E_tensor, Is_tensor, Ia_tensor, R_tensor, 
                          Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor):
        for date in self.dates:
            (traveler_statuses, 
            E_tensor, Is_tensor, Ia_tensor, R_tensor, 
            Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor,
            tested_tensor) = self.run_one_date(date, 
                                                traveler_statuses,
                                                E_tensor,
                                                Is_tensor,
                                                Ia_tensor,
                                                R_tensor, 
                                                Q_tensor, 
                                                Qe_tensor, 
                                                Qa_tensor, 
                                                Qs_tensor,
                                                tested_tensor)
             # Update the progress bar after each date is processed
            progess_bar.update(1)
            # Clear temporary tensors if possible
            torch.cuda.empty_cache()  # If using GPU############################################
        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, R_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor


    def run_one_date(self, 
                     date:datetime, 
                     traveler_statuses: torch.Tensor,
                     E_tensor: torch.Tensor,
                     Is_tensor: torch.Tensor,
                     Ia_tensor: torch.Tensor,
                     R_tensor: torch.Tensor, 
                     Q_tensor: torch.Tensor, 
                     Qe_tensor: torch.Tensor, 
                     Qa_tensor: torch.Tensor, 
                     Qs_tensor: torch.Tensor,
                     tested_tensor: torch.Tensor,
                     if_first_day: bool=False):
        date_idx = self.f_manager.date_idx_dic[date]

        # Compute hazards for all time steps at once
        facility_hazards, facility_infection_count = self.f_manager.compute_all_facility_hazards(date_idx,
                                                                                                 traveler_statuses,
                                                                                                 self.ma_manager,
                                                                                                 self.mega_agents_visit_probs,
                                                                                                 self.parameters)
        # compute hazard sum per day for each facility
        if if_first_day:
            self.stat.facility_daily_hazard_sum = self.f_manager.get_hazard_sum_per_day_for_facility(facility_infection_count, hazard_sum_past_days=None)
        else:
            self.stat.facility_daily_hazard_sum = self.f_manager.get_hazard_sum_per_day_for_facility(facility_infection_count, hazard_sum_past_days=self.stat.facility_daily_hazard_sum)

        if isinstance(self.mask_mandate_facilities_or_testing_population_count, int) and (self.mask_mandate_facilities_or_testing_population_count!=0):
            testing_population_count = self.mask_mandate_facilities_or_testing_population_count
            self.mask_mandate_facilities_or_testing_population_count = FacilityManager.get_random_facilities_with_specified_population(self.whole_simulation_period_bi, testing_population_count)
        
        # once masking is turned on, it will never be turned off, even I count is below the threshold
        mask_mandate_facilities = None
        if (Is_tensor.numel() + Ia_tensor.numel() <= self.testing_threshold) and (self.masking_active==False):
            mask_mandate_facilities = None
        elif (Is_tensor.numel() + Ia_tensor.numel() >= self.testing_threshold):
            self.masking_active = True
            mask_mandate_facilities = self.mask_mandate_facilities_or_testing_population_count
        elif (self.masking_active==True):
            self.masking_active = True
            mask_mandate_facilities = self.mask_mandate_facilities_or_testing_population_count


        traveler_statuses, E_tensor = MegaAgentManager.transferTravelersFromStoE(date,
                                                                                facility_hazards,
                                                                                self.mega_agents_visit_probs,
                                                                                self.f_manager,                                                                        
                                                                                self.ma_manager,
                                                                                self.whole_simulation_period_bi,
                                                                                self.parameters,
                                                                                traveler_statuses,
                                                                                E_tensor,
                                                                                self.device,
                                                                                mask_mandate_facilities=mask_mandate_facilities)

        (traveler_statuses, E_tensor, Is_tensor, 
        Ia_tensor, new_Is_count, new_Ia_count, 
        travelers_to_sym_I, travelers_to_asym_I) = MegaAgentManager.transferTravelersFromEtoI(date_idx,
                                                                                              self.parameters,
                                                                                              traveler_statuses,
                                                                                              E_tensor,
                                                                                              Is_tensor,
                                                                                              Ia_tensor,
                                                                                              self.device)
                                                                                    
        MegaAgentManager.record_new_daily_I_count(date, traveler_statuses, self.all_travelers_tensor, travelers_to_sym_I, 
                                                  travelers_to_asym_I, self.ma_manager, self.stat)

        traveler_statuses, Is_tensor, Ia_tensor, R_tensor = MegaAgentManager.transferTravelersFromItoR(date_idx,
                                                                                                        self.parameters,
                                                                                                        traveler_statuses,
                                                                                                        Is_tensor,
                                                                                                        Ia_tensor,
                                                                                                        R_tensor,
                                                                                                        self.device)

        traveler_statuses, Qe_tensor, R_tensor = MegaAgentManager.pool_recover(traveler_statuses, Qe_tensor, R_tensor, date_idx, self.device)
        traveler_statuses, Qa_tensor, R_tensor = MegaAgentManager.pool_recover(traveler_statuses, Qa_tensor, R_tensor, date_idx, self.device)
        traveler_statuses, Qs_tensor, R_tensor = MegaAgentManager.pool_recover(traveler_statuses, Qs_tensor, R_tensor, date_idx, self.device)
        traveler_statuses, Q_tensor = MegaAgentManager.bring_quarantined_S_to_S(traveler_statuses, Q_tensor, date_idx)

        MegaAgentManager.record_daily_stat(self.stat, date, traveler_statuses, self.all_travelers_tensor,
                                            E_tensor, Is_tensor, Ia_tensor, R_tensor,
                                            Q_tensor, Qe_tensor, Qs_tensor, Qa_tensor,
                                            new_Is_count, new_Ia_count)
        
        s_mask = (traveler_statuses==0) 
        s_travelers = self.all_travelers_tensor[s_mask]
        print("S_agg: ", str(s_travelers.numel()))
        print("E: ", str(E_tensor.size(0)))
        print("Ia: ", str(Ia_tensor.size(0)))
        print("Is: ", str(Is_tensor.size(0)))
        print("R: ", str(R_tensor.size(0)))
        print("Q_sus: ", str(Q_tensor.size(0)))
        print("Qe: ", str(Qe_tensor.size(0)))
        print("Qs: ", str(Qs_tensor.size(0)))
        print("Qa: ", str(Qa_tensor.size(0)))
        print("untestable: ", str(tested_tensor.size(0)))
        total_p = s_travelers.numel() + E_tensor.size(0) + Ia_tensor.size(0) + Is_tensor.size(0) +\
                  R_tensor.size(0) + Q_tensor.size(0) + Qe_tensor.size(0) + Qs_tensor.size(0) + Qa_tensor.size(0)
        print("Total Population: ", str(total_p))
        print("Length of all_travelers_tensor: ", str(self.all_travelers_tensor.numel()))

        if (self.parameters.testing_dates is None) or (len(self.parameters.testing_dates)==0) or (date not in self.parameters.testing_dates):
            return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, R_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor

        # once testing is turned on, it will never be turned off, even I count is below the threshold
        if (Is_tensor.numel() + Ia_tensor.numel() <= self.testing_threshold) and (self.testing_active==False):
            return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, R_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor

        self.testing_active=True
        (traveler_statuses, 
        E_tensor, Is_tensor, Ia_tensor, 
        Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor,
        tested_tensor) = self.parameters.conduct_testing.test_and_quarantine(self.f_manager, 
                                                                            facility_hazards,
                                                                            date, 
                                                                            traveler_statuses, 
                                                                            self.all_travelers_tensor,
                                                                            E_tensor, 
                                                                            Is_tensor, 
                                                                            Ia_tensor,
                                                                            Q_tensor, 
                                                                            Qe_tensor, 
                                                                            Qs_tensor, 
                                                                            Qa_tensor,
                                                                            tested_tensor,
                                                                            self.device,
                                                                            self.ma_manager)
        tested_tensor = MegaAgentManager.testable_recover(tested_tensor, date_idx)
        #print("untestable: ", str(tested_tensor.size(0)))
        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, R_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor