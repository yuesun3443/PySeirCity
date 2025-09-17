import numpy as np
import torch
import random
from scipy.special import gamma
from scipy.optimize import fsolve
from torch.distributions import LogNormal as TorchLogNormal
from datetime import datetime
from facility import FacilityManager
from StationaryDistributionWorkflow import compute_stationary_distribution


class Weibull:
    def __init__(self, mean_rate, std_day, device='cuda'):
        self.mean_day = 1.0/mean_rate  # Mean time (days)
        self.std_day = std_day    # Standard deviation (days)
        self.cv = self.std_day / self.mean_day
        self.device = device

        # Solve for k numerically using scipy's fsolve
        k_initial_guess = 1.0
        self.weibull_k, = fsolve(self.cv_difference, k_initial_guess)
        self.weibull_lambda = self.mean_day / gamma(1 + 1 / self.weibull_k).item()

    def cv_difference(self, k):
        if k <= 0:
            return np.inf
        k_tensor = torch.tensor(k, dtype=torch.float64)
        cv_theoretical = torch.sqrt(
            gamma(1 + 2 / k_tensor) / (gamma(1 + 1 / k_tensor) ** 2) - 1
        ).item()
        return cv_theoretical - self.cv

    def weibull_cdf(self, day_len):
        cdf = 1 - torch.exp(- (day_len / self.weibull_lambda) ** self.weibull_k)
        cdf = torch.clamp(cdf, min=1e-6)
        return cdf

    def get_normalized_weibull_probs(self, day_lens):
        probabilities = self.weibull_cdf(day_lens)
        weights = probabilities / probabilities.sum()
        return weights

class LogNormal:
    def __init__(self, mean_rate, std_day, device='cuda'):
        self.mean_day = torch.log(torch.tensor(1.0/mean_rate, device=device, dtype=torch.float64))  # Mean time (log space)
        self.std_day = torch.tensor(std_day, device=device, dtype=torch.float64)  # Standard deviation
        self.device = device
        # Create a LogNormal distribution object in PyTorch
        self.distribution = TorchLogNormal(self.mean_day, self.std_day)

    def lognormal_cdf(self, day_len: torch.Tensor):
        """Compute CDF using PyTorch."""
        # Ensure day_len > 0 (or clamp to a small value)
        day_len = torch.clamp(day_len, min=1e-6)
        # Compute CDF using PyTorch's LogNormal distribution
        return self.distribution.cdf(day_len)

    def get_normalized_lognormal_probs(self, day_lens: torch.Tensor):
        """Calculate and normalize probabilities."""
        # Get CDF probabilities
        probabilities = self.lognormal_cdf(day_lens)
        # Replace small values with a threshold
        probabilities = torch.clamp(probabilities, min=1e-6)
        # Normalize probabilities to sum to 1
        weights = probabilities / probabilities.sum()
        return weights

STATUS = {"S":0, "E":1, "Is":2, "Ia":3, "R":4, "Q":5, "Qe":6, "Qa":7, "Qs":8}

class MegaAgentManager:
    """
    A group of travelers of the same type at a certain block as one "MegaAgent."
    One MegaAgent is a unique pair of home_block and traveler_type, i.e., (home_block, traveler_type).
    """
    def __init__(self,
                 whole_simulation_period_bi,
                 all_traveler_id_to_index: dict,
                 device):
        self.device = device
        self.AllMegaAgentNames = list(whole_simulation_period_bi.mega_agent_Urbano_mapping.keys())
        self.Residents_mapping = whole_simulation_period_bi.MegaAgent_Travelers
        self.MegaAgentPopulation_mapping = {MegaAgentName:len(self.Residents_mapping[MegaAgentName]) for MegaAgentName in self.AllMegaAgentNames}
        self.FacilityStationaryDistribution_mapping = whole_simulation_period_bi.StationaryDistributions

        # if whole_simulation_period_bi.TransitionMatrices is not None:
        #     self.NonModifiedTransitionMatrices = whole_simulation_period_bi.TransitionMatrices[self.MegaAgentName]
        #     self.TransitionMatrices = {ts: whole_simulation_period_bi.TransitionMatrices[self.MegaAgentName][ts].clone() for ts in range(1,7)}
        #     self.non_zero_mask = {ts: whole_simulation_period_bi.TransitionMatrices[self.MegaAgentName][ts] > 1e-9 for ts in range(1,7)} # used to update sd when bring s from q to s
        # else:
        #     self.NonModifiedTransitionMatrices = None
        #     self.TransitionMatrices = None
        #     self.non_zero_mask = None            
        
        # Map MegaAgent residents to indices
        self.ma_traveler_indices_mapping = dict()
        for MegaAgentName, residents in self.Residents_mapping.items():
            resident_tensor = torch.tensor([all_traveler_id_to_index[traveler] for traveler in residents]).to(device)
            self.ma_traveler_indices_mapping[MegaAgentName] = resident_tensor

        self.dynamic_time_spent_dic = MegaAgentManager.get_all_dates_dynamic_time_spent(whole_simulation_period_bi, self.AllMegaAgentNames)


    @staticmethod
    def get_daily_dynamic_time_spent(date: datetime, 
                                     MegaAgentName,
                                     whole_simulation_period_bi)->dict:  
        UrbanoAgents = whole_simulation_period_bi.mega_agent_Urbano_mapping[(MegaAgentName[0], MegaAgentName[1])]
        urbano_agent_time_spent_at_the_facilityType_dict = {}
        for urbano_agent in UrbanoAgents:  
            visit_facilities = whole_simulation_period_bi.urbano_agent_time_step_facility_dic[urbano_agent]
            time_spent_dict = dict()
            for facility_name, visit_time_step in visit_facilities:
                facility_type = facility_name[0]
                daily_time_spent_in_facilityType = whole_simulation_period_bi.AllDatesFacilityTimeUse[date][facility_name]
                time_spent_dict[facility_type] = dict() 
                for time_step, ft_visit_count in whole_simulation_period_bi.urbano_agent_timeStep_FacilityTypeVisitCount_dic[urbano_agent][facility_type].items():
                    time_spent_dict[facility_type][time_step] = whole_simulation_period_bi.time_span_of_each_time_step_dic[time_step] * ft_visit_count / whole_simulation_period_bi.urbano_agent_timeStep_AllFacilityVisitCount_dic[urbano_agent][time_step]

                # unitize time_spent_dict[facility_type]
                time_spent_ratio_sum = sum(time_spent_dict[facility_type].values())
                time_spent_dict[facility_type] = {time_step: daily_time_spent_in_facilityType * time_spent_ratio/time_spent_ratio_sum for time_step, time_spent_ratio in time_spent_dict[facility_type].items()}

            urbano_agent_time_spent_at_the_facilityType_dict[urbano_agent] = time_spent_dict
        return urbano_agent_time_spent_at_the_facilityType_dict


    @staticmethod
    def get_all_dates_dynamic_time_spent(whole_simulation_period_bi, AllMegaAgentNames)->dict:
        dic = {MegaAgentName:{date: dict() for date in whole_simulation_period_bi.Dates} for MegaAgentName in AllMegaAgentNames}
        for MegaAgentName in whole_simulation_period_bi.mega_agent_Urbano_mapping.keys():
            for date in whole_simulation_period_bi.Dates:
                dic[MegaAgentName][date] = MegaAgentManager.get_daily_dynamic_time_spent(date, MegaAgentName, whole_simulation_period_bi)
        return dic


    @staticmethod
    def transferTravelersFromStoE(date: datetime,
                                  facility_hazards: torch.Tensor,  # Shape: [num_facilities, num_time_steps]
                                  mega_agents_visit_probs: torch.Tensor, # Shape: [num_mega_agents, num_facilities, num_time_steps]
                                  f_manager,
                                  ma_manager,
                                  whole_simulation_period_bi,
                                  parameters,
                                  traveler_statuses: torch.Tensor,
                                  E_tensor: torch.Tensor, # Shape: [num_of_total_exposed_travelers, 2]
                                  device,
                                  mask_mandate_facilities:set=None):
        """
        Decide how many travelers should be labeled as exposed within all MegaAgents, vectorized over all time steps.
        And update E_tensor accordingly.
        """
        # Assign facility type multiplier and mandate to facility hazard
        hazard_multiplier_for_all_facilities = []
        for f_name in f_manager.facility_names:
            f_type = f_name[0]
            combined_multiplier = 0.0
            ################################ for masking mandate ################################
            if (mask_mandate_facilities is not None) and isinstance(mask_mandate_facilities, set) and (f_name in mask_mandate_facilities):
                combined_multiplier = f_manager.hazard_multiplier[f_type] * parameters.mask_hazard_multiplier # 50%
            else:
                combined_multiplier = f_manager.hazard_multiplier[f_type]
            #####################################################################################
            # combined_multiplier = f_manager.hazard_multiplier[f_type]
            hazard_multiplier_for_all_facilities.append(combined_multiplier)
        hazard_multiplier_for_all_facilities = torch.tensor(hazard_multiplier_for_all_facilities, dtype=torch.float).unsqueeze(1) * torch.ones(1,6) # shape: [len(f_manager.facility_names), num_time_step]
        facility_hazards = facility_hazards * (hazard_multiplier_for_all_facilities.to(device))

        date_idx = f_manager.date_idx_dic[date]
        mega_agents_risks = MegaAgentManager.calculate_mega_agent_risk(date_idx,
                                                                       f_manager, 
                                                                       facility_hazards, 
                                                                       mega_agents_visit_probs) # Shape: [num_mega_agents, num_time_steps]

        # Compute individual risks for all susceptible travelers across all MegaAgents on each time step
        traveler_statuses = traveler_statuses.to(device)
        risks_of_s_ua_by_time_step = MegaAgentManager.calculate_s_urbano_agent_risks(date,
                                                                                     facility_hazards,
                                                                                     f_manager,
                                                                                     ma_manager,
                                                                                     whole_simulation_period_bi,
                                                                                     traveler_statuses,
                                                                                     device) # Shape: [num_time_steps, 2, num_of_s_urbano_agents]

        traveler_to_urbano_agent = whole_simulation_period_bi.traveler_urbano_agent_mapping
        index_to_traveler_id = f_manager.index_to_traveler_id
        UrbanoAgentsIndicesMapping = whole_simulation_period_bi.UrbanoAgentsIndicesMapping
        num_time_step = facility_hazards.size(1)

        # Loop through all MegaAgents to label travelers as exposed
        for mega_agent_idx, MegaAgentName in enumerate(ma_manager.AllMegaAgentNames):
            # Get mega agent Risk
            risks_for_mega_agent = mega_agents_risks[mega_agent_idx] # Shape: [num_time_steps]
            # Total risk for MegaAgent (using the risks for the current MegaAgent)
            risks_for_mega_agent = 1.0 - torch.exp(-risks_for_mega_agent) 
            
            # Get traveler indices for this MegaAgent
            mega_traveler_indices = ma_manager.ma_traveler_indices_mapping[MegaAgentName]
            
            for time_step_idx in range(num_time_step):
                # Get the statuses of these travelers
                mega_traveler_statuses = traveler_statuses[mega_traveler_indices]

                # Identify susceptible travelers
                susceptible_mask = (mega_traveler_statuses == 0)  # Boolean mask
                susceptible_indices_in_mega_tensor = mega_traveler_indices[susceptible_mask]
                susceptible_indices_in_mega = susceptible_indices_in_mega_tensor.tolist()
                num_s_travelers = len(susceptible_indices_in_mega)
                if num_s_travelers == 0:
                    continue   
                # Number of susceptible travelers to expose
                time_step_delta_S = int(torch.round(num_s_travelers * risks_for_mega_agent[time_step_idx]).item())
                
                if time_step_delta_S == 0:
                    continue  

                # Sample travelers to expose based on individual risks
                if time_step_delta_S >= num_s_travelers:
                    to_infect_indices = susceptible_indices_in_mega_tensor
                else:
                    #s_ua_indices = [UrbanoAgentsIndicesMapping[traveler_to_urbano_agent[index_to_traveler_id[s_traveler_idx]]] for s_traveler_idx in susceptible_indices_in_mega]
                    s_ua_indices = torch.tensor([UrbanoAgentsIndicesMapping[traveler_to_urbano_agent[index_to_traveler_id[s_traveler_idx]]] for s_traveler_idx in susceptible_indices_in_mega])

                    # # Get risk for susceptible urbano_agents in this MegaAgent
                    # risks_for_mega_agent_unique_s_uas = risks_of_s_ua_by_time_step[time_step_idx] # Shape: [2, num_unique_s_urbano_agents]
                    # unique_s_ua_indices = risks_for_mega_agent_unique_s_uas[1].long().tolist()
                    # rs = risks_for_mega_agent_unique_s_uas[0].tolist()
                    # id_to_risk_mapping = dict(zip(unique_s_ua_indices, rs))
                    # expanded_risk_tensor = torch.tensor([id_to_risk_mapping[ua_idx] for ua_idx in s_ua_indices]) # Shape: [num_susceptible_indices_in_mega]
                    # expanded_risk_tensor = torch.clamp(expanded_risk_tensor, min=1e-9)

                    # # Normalize individual risks to use as probabilities
                    # probabilities = expanded_risk_tensor / torch.sum(expanded_risk_tensor) # Shape: [num_susceptible_indices_in_mega]
                    # # Sample without replacement
                    # to_infect_indices = susceptible_indices_in_mega_tensor[torch.multinomial(probabilities, num_samples=time_step_delta_S, replacement=False)]

                    # Get risk for susceptible urbano_agents in this MegaAgent
                    risks_for_mega_agent_unique_s_uas = risks_of_s_ua_by_time_step[time_step_idx]  # Shape: [2, num_unique_s_urbano_agents]
                    unique_s_ua_indices = risks_for_mega_agent_unique_s_uas[1].long()
                    rs = risks_for_mega_agent_unique_s_uas[0]

                    # Create a tensor to hold all possible urbano agent indices
                    max_ua_idx = torch.max(torch.max(unique_s_ua_indices), torch.max(s_ua_indices)) # torch.max(s_ua_indices) should >= torch.max(unique_s_ua_indices)
                    expanded_risk_tensor = torch.zeros(max_ua_idx + 1, device=device, dtype=rs.dtype)
                    # Use scatter to create the mapping
                    expanded_risk_tensor.scatter_(0, unique_s_ua_indices, rs)
                    # Index into the expanded tensor to get the risks for s_ua_indices
                    expanded_risk_tensor = expanded_risk_tensor[s_ua_indices]
                    # Clamp the values
                    expanded_risk_tensor = torch.clamp(expanded_risk_tensor, min=1e-9)
                    # Normalize individual risks to use as probabilities
                    probabilities = expanded_risk_tensor / torch.sum(expanded_risk_tensor)
                    # Sample without replacement
                    to_infect_indices = susceptible_indices_in_mega_tensor[torch.multinomial(probabilities, num_samples=min(time_step_delta_S, len(probabilities)), replacement=False)]

                # Update traveler statuses to Exposed (code 1)
                traveler_statuses[to_infect_indices] = STATUS["E"]  # Exposed
                exposure_dates = torch.full_like(to_infect_indices, fill_value=date_idx, device=device)
                E_tensor = torch.cat([E_tensor, torch.stack([to_infect_indices, exposure_dates], dim=1)])
            
        # Handling spontaneous exposed
        traveler_statuses, E_tensor = MegaAgentManager.spontaneous_S_to_E(date_idx, ma_manager, traveler_statuses, E_tensor, parameters, device)
        return traveler_statuses, E_tensor


    @staticmethod
    def transferTravelersFromEtoI(date_idx: int,
                                  parameters,
                                  traveler_statuses: torch.Tensor,
                                  E_tensor: torch.Tensor,  # Shape: [num_of_total_exposed_travelers, 2] -> [traveler_idx, exposure_date_idx]
                                  Is_tensor: torch.Tensor,  # to store symptomatic indices
                                  Ia_tensor: torch.Tensor,  # to store asymptomatic indices
                                  device):
        """
        Transfer travelers from Exposed (E) to Infectious (I) state using tensors.
        """
        # Calculate how many days each traveler has been exposed
        days_exposed = date_idx - E_tensor[:, 1] # Shape: [num_of_total_exposed_travelers]

        # Number of travelers currently exposed
        total_E_len = E_tensor.size(0)
        if total_E_len <= 0:
            return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, 0, 0, torch.tensor([], dtype=torch.long, device=device), torch.tensor([], dtype=torch.long, device=device)

         # Number of travelers to transfer from E to I
        num_of_travelers_from_E_to_I = round(total_E_len * parameters.infection_duration.rate_from_E_to_I)
        if num_of_travelers_from_E_to_I <= 0:
            return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, 0, 0, torch.tensor([], dtype=torch.long, device=device), torch.tensor([], dtype=torch.long, device=device)

        # Weibull distribution to determine who transfers
        wbd = Weibull(parameters.infection_duration.rate_from_E_to_I, parameters.infection_duration.std_from_E_to_I, device=device)
        sampling_weights = wbd.get_normalized_weibull_probs(days_exposed) # Shape: [num_of_total_exposed_travelers]

        # Select travelers from E to transfer to I
        if total_E_len >= num_of_travelers_from_E_to_I:
            travelers_from_E_to_I_indices = torch.multinomial(sampling_weights, num_samples=num_of_travelers_from_E_to_I, replacement=False) # Shape: [num_of_travelers_from_E_to_I]
            travelers_from_E_to_I  = E_tensor[travelers_from_E_to_I_indices, 0]  # Get the traveler indices from E_tensor
        else:
            travelers_from_E_to_I = E_tensor[:, 0] # If less than the required, all are transferred
            
        # Remove travelers from E_tensor and update traveler statuses
        E_tensor = E_tensor[~torch.isin(E_tensor[:, 0], travelers_from_E_to_I)]
        traveler_statuses[travelers_from_E_to_I] = STATUS["Is"] # Update statuses to Infectious

        # Assign travelers to symptomatic or asymptomatic
        num_of_travelers_to_sym_I = round(travelers_from_E_to_I.size(0) * (1 - parameters.infection_duration.asym_fraction))

        if num_of_travelers_to_sym_I > 0:
            symptomatic_indices = torch.randperm(travelers_from_E_to_I.size(0))[:num_of_travelers_to_sym_I]
            travelers_to_sym_I = travelers_from_E_to_I[symptomatic_indices]
        else:
            travelers_to_sym_I = torch.tensor([], dtype=torch.long, device=device)

        travelers_to_asym_I = travelers_from_E_to_I[~torch.isin(travelers_from_E_to_I, travelers_to_sym_I)]

        # Update the Is_tensor and Ia_tensor with new infectious travelers
        Is_dates = torch.full_like(travelers_to_sym_I, fill_value=date_idx, device=device)
        Ia_dates = torch.full_like(travelers_to_asym_I, fill_value=date_idx, device=device)
        Is_tensor = torch.cat([Is_tensor, torch.stack([travelers_to_sym_I, Is_dates], dim=1)])
        Ia_tensor = torch.cat([Ia_tensor, torch.stack([travelers_to_asym_I, Ia_dates], dim=1)])

        # Update traveler statuses for asymptomatic (code 3)
        traveler_statuses[travelers_to_asym_I] = STATUS["Ia"]

        new_Is_count = travelers_to_sym_I.size(0)
        new_Ia_count = travelers_to_asym_I.size(0)
        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, new_Is_count, new_Ia_count, travelers_to_sym_I, travelers_to_asym_I


    @staticmethod
    def transferTravelersFromItoR(date_idx:int,
                                  parameters,
                                  traveler_statuses: torch.Tensor,
                                  Is_tensor: torch.Tensor,  # Shape: [num_of_total_symptomatic_infectious_travelers, 2] -> [traveler_idx, infectious_date_idx]
                                  Ia_tensor: torch.Tensor,  # Shape: [num_of_total_asymptomatic_infectious_travelers, 2] -> [traveler_idx, infectious_date_idx]
                                  R_tensor: torch.Tensor,  # Shape: [num_of_total_recovered_travelers, 2] -> [traveler_idx, recovery_date_idx]
                                  device:str):
        """
        Transfer travelers from Infectious (I) to Recovered (R) state using tensors for GPU compatibility.
        """
        Is_len = Is_tensor.size(0)
        Ia_len = Ia_tensor.size(0)

        # Calculate how many days each traveler has been infectious
        if Is_len > 0:
            Is_days_infectious = date_idx - Is_tensor[:, 1]  # Shape: [num_of_total_symptomatic_infectious_travelers]
        else:
            Is_days_infectious = torch.tensor([], device=device)

        if Ia_len > 0:
            Ia_days_infectious = date_idx - Ia_tensor[:, 1]  # Shape: [num_of_total_asymptomatic_infectious_travelers]
        else:
            Ia_days_infectious = torch.tensor([], device=device)

        # Symptomatic Infectious to Recovered
        if Is_len > 0:
            num_of_travelers_from_Is_to_R = round(Is_len * parameters.infection_duration.rate_from_symI_to_R)

            if num_of_travelers_from_Is_to_R > 0:
                # LogNormal distribution to determine who recovers
                lgn = LogNormal(parameters.infection_duration.rate_from_symI_to_R, parameters.infection_duration.std_from_Is_to_R, device=device)
                sampling_weights_Is = lgn.get_normalized_lognormal_probs(Is_days_infectious) # Shape: [num_of_total_symptomatic_infectious_travelers]

                if Is_len >= num_of_travelers_from_Is_to_R:
                    travelers_from_Is_to_R_indices = torch.multinomial(sampling_weights_Is, num_of_travelers_from_Is_to_R, replacement=False)
                    travelers_from_Is_to_R = Is_tensor[travelers_from_Is_to_R_indices][:, 0]
                else:
                    travelers_from_Is_to_R = Is_tensor[:, 0]

                # Remove travelers from Is_tensor and update traveler statuses
                Is_tensor = Is_tensor[~torch.isin(Is_tensor[:, 0], travelers_from_Is_to_R)]
                traveler_statuses[travelers_from_Is_to_R] = STATUS["R"] # Update statuses to Recovered

                # Update R_tensor with new recovered travelers
                recovery_dates = torch.full_like(travelers_from_Is_to_R, fill_value=date_idx)
                R_tensor = torch.cat([R_tensor, torch.stack([travelers_from_Is_to_R, recovery_dates], dim=1)])
        
        # Asymptomatic Infectious to Recovered
        if Ia_len > 0:
            num_of_travelers_from_Ia_to_R = round(Ia_len * parameters.infection_duration.rate_from_asymI_to_R)

            if num_of_travelers_from_Ia_to_R > 0:
                # LogNormal distribution to determine who recovers
                lgn = LogNormal(parameters.infection_duration.rate_from_asymI_to_R, parameters.infection_duration.std_from_Ia_to_R, device=device)
                sampling_weights_Ia = lgn.get_normalized_lognormal_probs(Ia_days_infectious) # Shape: [num_of_total_symptomatic_infectious_travelers]

                if Ia_len >= num_of_travelers_from_Ia_to_R:
                    travelers_from_Ia_to_R_indices = torch.multinomial(sampling_weights_Ia, num_of_travelers_from_Ia_to_R, replacement=False)
                    travelers_from_Ia_to_R = Ia_tensor[travelers_from_Ia_to_R_indices][:, 0]
                else:
                    travelers_from_Ia_to_R = Ia_tensor[:, 0]

                # Remove travelers from Ia_tensor and update traveler statuses
                Ia_tensor = Ia_tensor[~torch.isin(Ia_tensor[:, 0], travelers_from_Ia_to_R)]
                traveler_statuses[travelers_from_Ia_to_R] = STATUS["R"] # Update statuses to Recovered

                # Update R_tensor with new recovered travelers
                recovery_dates = torch.full_like(travelers_from_Ia_to_R, fill_value=date_idx, device=device)
                R_tensor = torch.cat([R_tensor, torch.stack([travelers_from_Ia_to_R, recovery_dates], dim=1)])

        return traveler_statuses, Is_tensor, Ia_tensor, R_tensor


    @staticmethod
    def spontaneous_S_to_E(date_idx: int,
                           ma_manager,
                           traveler_statuses: torch.Tensor, 
                           E_tensor: torch.Tensor, 
                           parameters,
                           device:str):
        for MegaAgentName in ma_manager.AllMegaAgentNames:
            # Get traveler indices for this MegaAgent
            mega_traveler_indices = ma_manager.ma_traveler_indices_mapping[MegaAgentName] # Shape: [num_mega_traveler_indices]
            # Get the statuses of these travelers
            mega_traveler_statuses = traveler_statuses[mega_traveler_indices] # Shape: [num_mega_traveler_indices]
            # Identify susceptible travelers
            susceptible_mask = (mega_traveler_statuses == STATUS["S"])  # Boolean mask # Shape: [num_mega_traveler_indices]
            susceptible_indices_in_mega_tensor = mega_traveler_indices[susceptible_mask] # Shape: [num_mega_s_traveler_indices]
            if susceptible_indices_in_mega_tensor.numel() == 0:
                continue   

            # Create a tensor of the same shape filled with the probability
            prob_tensor = torch.full_like(susceptible_indices_in_mega_tensor, fill_value=parameters.infection_duration.daily_spontaneous_prob, dtype=torch.float) # Shape: [num_mega_s_traveler_indices]
            # Use torch.bernoulli to create a mask
            sampling_mask = torch.bernoulli(prob_tensor).bool() # Shape: [num_mega_s_traveler_indices]
            spontaneous_e_travelers = susceptible_indices_in_mega_tensor[sampling_mask]
             # update traveler statuses
            traveler_statuses[spontaneous_e_travelers] = STATUS["E"]
            exposure_dates = torch.full_like(spontaneous_e_travelers, fill_value=date_idx, device=device)
            E_tensor = torch.cat([E_tensor, torch.stack([spontaneous_e_travelers, exposure_dates], dim=1)])
        return traveler_statuses, E_tensor


    @staticmethod
    def calculate_mega_agent_risk(date_idx: int,
                                  f_manager,
                                  facility_hazards: torch.Tensor,  # shape: [num_facilities, num_time_steps]
                                  mega_agents_visit_probs: torch.Tensor # Shape: [num_mega_agents, num_facilities, num_time_steps]
                                  ):
        """
        Calculate risks for all MegaAgents over all time steps.
        """
        mega_agents_visit_probs = mega_agents_visit_probs.to(device=facility_hazards.device) # Shape: [num_mega_agents, num_facilities, num_time_steps]
        # Get time spent matrix: Shape [num_facilities, num_time_steps]
        time_spent = f_manager.facility_time_spent_matrix[:, date_idx].unsqueeze(1).repeat(1, 6)  # Repeat for time steps
        # Shape: [num_facilities, num_time_steps]

        # Compute risks
        # facility_hazards: [num_facilities, num_time_steps]
        # Reshape to match dimensions
        facility_hazards = facility_hazards.unsqueeze(0)  # Shape: [1, num_facilities, num_time_steps]
        time_spent = time_spent.unsqueeze(0)  # Shape: [1, num_facilities, num_time_steps]

        risks = facility_hazards * time_spent * mega_agents_visit_probs  # Shape: [num_mega_agents, num_facilities, num_time_steps]
        risks = risks.sum(dim=1)  # Sum over facilities: Shape: [num_mega_agents, num_time_steps]
        return risks


    @staticmethod
    def calculate_s_urbano_agent_risks(date: datetime,
                                       facility_hazards: torch.Tensor,  # Shape: [num_facilities, num_time_steps]
                                       f_manager,
                                       ma_Manager,
                                       whole_simulation_period_bi,
                                       traveler_statuses,
                                       device:str):
        """
        Calculate individual risks for susceptible travelers, vectorized over all time steps.
        """
        traveler_to_urbano_agent = whole_simulation_period_bi.traveler_urbano_agent_mapping
        index_to_traveler_id = f_manager.index_to_traveler_id
        facility_name_to_index = f_manager.facility_idx_dic
        num_time_step = facility_hazards.size(1)

        s_urbano_agents_data = []
        # Loop through all MegaAgents and collect data
        for MegaAgentName in ma_Manager.AllMegaAgentNames:
            # Get traveler indices for this MegaAgent
            mega_traveler_indices = ma_Manager.ma_traveler_indices_mapping[MegaAgentName]

            # Get the statuses of these travelers
            mega_traveler_statuses = traveler_statuses[mega_traveler_indices]

            # Identify susceptible travelers
            susceptible_mask = (mega_traveler_statuses == STATUS["S"])  # Boolean mask
            susceptible_indices_in_mega = mega_traveler_indices[susceptible_mask].tolist()
            if not susceptible_indices_in_mega:
                continue

            # Map traveler indices back to traveler IDs
            s_traveler_ids = [index_to_traveler_id[s_traveler_idx] for s_traveler_idx in susceptible_indices_in_mega]
            s_urbano_agents_list = list(traveler_to_urbano_agent[s_traveler_id] for s_traveler_id in s_traveler_ids)
            
            # Collect visit data for each susceptible traveler in this MegaAgent
            for urbano_agent in s_urbano_agents_list:
                urbano_agent_idx = whole_simulation_period_bi.UrbanoAgentsIndicesMapping[urbano_agent]
                visit_facilities = whole_simulation_period_bi.urbano_agent_time_step_facility_dic[urbano_agent]

                for facility_name, visit_time_step in visit_facilities:
                    facility_type = facility_name[0]
                    facility_idx = facility_name_to_index[facility_name]
                    time_step_idx = visit_time_step - 1  # Adjust time step index to be zero-based

                    # Assume time_spent is provided or computed; replace with actual value if available
                    # get time spent at the facility type at the target time step
                    time_spent = ma_Manager.dynamic_time_spent_dic[MegaAgentName][date][urbano_agent][facility_type][visit_time_step]
                    # Get visit probability from stationary distribution
                    visit_prob = ma_Manager.FacilityStationaryDistribution_mapping[MegaAgentName][visit_time_step][0][facility_idx]
                    s_urbano_agents_data.append([urbano_agent_idx, time_step_idx, facility_idx, visit_prob * time_spent])

        risks_of_s_ua_by_time_step = []
        if not s_urbano_agents_data:
            for time_step_idx in range(num_time_step):
                result = torch.empty(2,0, device=device)
                risks_of_s_ua_by_time_step.append(result)
            return risks_of_s_ua_by_time_step # Shape: [num_time_step, 2, 0]
        else:
            s_urbano_agents_tensor = torch.tensor(s_urbano_agents_data) # Shape: [num_visits, 4]
            # Get hazards for facilities and time steps visited
            visit_facility_hazards = facility_hazards[s_urbano_agents_tensor[:, 2].long(), s_urbano_agents_tensor[:, 1].long()] # Shape: [num_visits]
            # Compute risks per visit for all time steps in a single tensor operation
            risks_per_visit_of_urbano_agents = visit_facility_hazards * s_urbano_agents_tensor[:, 3].to(device) # Shape: [num_visits]

            for time_step_idx in range(num_time_step):
                time_step_mask = (s_urbano_agents_tensor[:, 1].long()==time_step_idx)
                r_time_step_per_visit_of_urbano_agents = risks_per_visit_of_urbano_agents[time_step_mask] # Shape: [num_visits_at_time_step]
                time_step_s_urbano_agents_indices = s_urbano_agents_tensor[time_step_mask, 0].long().to(device) # Shape: [num_visits_at_time_step]

                # Step 1: Identify unique values in time_step_urbano_agents_indices
                unique_ua_indices, inverse_indices = torch.unique(time_step_s_urbano_agents_indices, return_inverse=True)
                # Step 2: Sum up the values of r_time_step_per_visit_of_urbano_agents according to the unique values in time_step_urbano_agents_indices
                sum_risk_of_unique_uas = torch.zeros_like(unique_ua_indices, dtype=r_time_step_per_visit_of_urbano_agents.dtype)
                sum_risk_of_unique_uas.index_add_(0, inverse_indices, r_time_step_per_visit_of_urbano_agents)
                # Step 3: Create the result tensor
                result = torch.stack((sum_risk_of_unique_uas, unique_ua_indices), dim=0) # Shape: [2, num_unique_ua_indices_at_time_step]
                risks_of_s_ua_by_time_step.append(result)
        return risks_of_s_ua_by_time_step # Shape: [num_time_step, 2, num_unique_ua_indices_at_time_step]


    @staticmethod
    def calculate_all_travelers_risks(date: datetime,
                                         facility_hazards: torch.Tensor,  # Shape: [num_facilities, num_time_steps]
                                         f_manager,
                                         ma_Manager,
                                         whole_simulation_period_bi,
                                         traveler_statuses,
                                         device:str):
        """
        Calculate individual risks for infectable (S,E,I) travelers, vectorized over all time steps.
        """
        traveler_to_urbano_agent = whole_simulation_period_bi.traveler_urbano_agent_mapping
        index_to_traveler_id = f_manager.index_to_traveler_id
        facility_name_to_index = f_manager.facility_idx_dic
        num_time_step = facility_hazards.size(1)

        travelers_data = []
        #urbano_agents_data = []
        # Loop through all MegaAgents and collect data
        for MegaAgentName in ma_Manager.AllMegaAgentNames:
            # Get traveler indices for this MegaAgent
            mega_traveler_indices = ma_Manager.ma_traveler_indices_mapping[MegaAgentName]
            # Get the statuses of travelers in this mega
            mega_traveler_statuses = traveler_statuses[mega_traveler_indices]
            # Identify infectable (S,E,I) travelers
            mask = ((mega_traveler_statuses == STATUS["S"]) | (mega_traveler_statuses == STATUS["E"]) |\
                    (mega_traveler_statuses == STATUS["Is"]) | (mega_traveler_statuses == STATUS["Ia"]))
            infectable_indices_in_mega = mega_traveler_indices[mask].tolist()
            if not infectable_indices_in_mega:
                continue

            # Map traveler indices back to traveler IDs
            infectable_indices_in_mega.sort()
            traveler_ids = [index_to_traveler_id[traveler_idx] for traveler_idx in infectable_indices_in_mega]
            ####################################################
            # urbano_agents_set = set(traveler_to_urbano_agent[traveler_id] for traveler_id in traveler_ids) ###############
            
            # # Collect visit data for each susceptible traveler in this MegaAgent
            # for urbano_agent in urbano_agents_set:
            #     urbano_agent_idx = whole_simulation_period_bi.UrbanoAgentsIndicesMapping[urbano_agent]
            #     visit_facilities = whole_simulation_period_bi.urbano_agent_time_step_facility_dic[urbano_agent]

            #     for facility_name, visit_time_step in visit_facilities:
            #         facility_type = facility_name[0]
            #         facility_idx = facility_name_to_index[facility_name]
            #         time_step_idx = visit_time_step - 1  # Adjust time step index to be zero-based

            #         # Assume time_spent is provided or computed; replace with actual value if available
            #         # get time spent at the facility type at the target time step
            #         time_spent = ma_Manager.dynamic_time_spent_dic[MegaAgentName][date][urbano_agent][facility_type][visit_time_step]
            #         # Get visit probability from stationary distribution
            #         visit_prob = ma_Manager.FacilityStationaryDistribution_mapping[MegaAgentName][visit_time_step][0][facility_idx]
            #         urbano_agents_data.append([urbano_agent_idx, time_step_idx, facility_idx, visit_prob * time_spent])
            ###################################################
            for traveler_id in traveler_ids:
                urbano_agent = traveler_to_urbano_agent[traveler_id]
                visit_facilities = whole_simulation_period_bi.urbano_agent_time_step_facility_dic[urbano_agent]
                for facility_name, visit_time_step in visit_facilities:
                    facility_type = facility_name[0]
                    facility_idx = facility_name_to_index[facility_name]
                    time_step_idx = visit_time_step - 1  # Adjust time step index to be zero-based

                    # Assume time_spent is provided or computed; replace with actual value if available
                    # get time spent at the facility type at the target time step
                    time_spent = ma_Manager.dynamic_time_spent_dic[MegaAgentName][date][urbano_agent][facility_type][visit_time_step]
                    # Get visit probability from stationary distribution
                    visit_prob = ma_Manager.FacilityStationaryDistribution_mapping[MegaAgentName][visit_time_step][0][facility_idx]
                    travelers_data.append([traveler_id, time_step_idx, facility_idx, visit_prob * time_spent])
            ##################################################

        # risks_of_ua_by_time_step = []
        # if not urbano_agents_data:
        #     for time_step_idx in range(num_time_step):
        #         result = torch.empty(2,0, device=device)
        #         risks_of_ua_by_time_step.append(result)
        #     return risks_of_ua_by_time_step # Shape: [num_time_step, 2, 0]
        # else:
        #     urbano_agents_tensor = torch.tensor(urbano_agents_data) # Shape: [num_visits, 4]
        #     # Get hazards for facilities and time steps visited
        #     visit_facility_hazards = facility_hazards[urbano_agents_tensor[:, 2].long(), urbano_agents_tensor[:, 1].long()] # Shape: [num_visits]
        #     # Compute risks per visit for all time steps in a single tensor operation
        #     risks_per_visit_of_urbano_agents = visit_facility_hazards * urbano_agents_tensor[:, 3].to(device) # Shape: [num_visits]

        #     for time_step_idx in range(num_time_step):
        #         time_step_mask = (urbano_agents_tensor[:, 1].long()==time_step_idx)
        #         r_time_step_per_visit_of_urbano_agents = risks_per_visit_of_urbano_agents[time_step_mask] # Shape: [num_visits_at_time_step]
        #         time_step_s_urbano_agents_indices = urbano_agents_tensor[time_step_mask, 0].long().to(device) # Shape: [num_visits_at_time_step]

        #         # Step 1: Identify unique values in time_step_urbano_agents_indices
        #         unique_ua_indices, inverse_indices = torch.unique(time_step_s_urbano_agents_indices, return_inverse=True)
        #         # Step 2: Sum up the values of r_time_step_per_visit_of_urbano_agents according to the unique values in time_step_urbano_agents_indices
        #         sum_risk_of_unique_uas = torch.zeros_like(unique_ua_indices, dtype=r_time_step_per_visit_of_urbano_agents.dtype)
        #         sum_risk_of_unique_uas.index_add_(0, inverse_indices, r_time_step_per_visit_of_urbano_agents)
        #         # Step 3: Create the result tensor
        #         result = torch.stack((sum_risk_of_unique_uas, unique_ua_indices), dim=0) # Shape: [2, num_unique_ua_indices_at_time_step]
        #         risks_of_ua_by_time_step.append(result)
        
        # risks_of_ua = torch.zeros(len(whole_simulation_period_bi.UrbanoAgentsIndicesMapping)).to(device)
        # for i in range(len(risks_of_ua_by_time_step)):
        #     risks_of_ua.scatter_add_(0, risks_of_ua_by_time_step[i][1].to(torch.long), risks_of_ua_by_time_step[i][0].to(risks_of_ua.dtype))
        # return risks_of_ua # Shape: [num_all_ua]
        
        risks_of_travelers_by_time_step = []
        if not travelers_data:
            return torch.tensor(risks_of_travelers_by_time_step)
        else:
            traveler_data_tensor = torch.tensor(travelers_data) # Shape: [num_visits, 4]
            # Get hazards for facilities and time steps visited
            visit_facility_hazards = facility_hazards[traveler_data_tensor[:, 2].long(), traveler_data_tensor[:, 1].long()] # Shape: [num_visits]
            # Compute risks per visit for all time steps in a single tensor operation
            risks_per_visit_of_travelers = visit_facility_hazards * traveler_data_tensor[:, 3].to(device) # Shape: [num_visits]

            for time_step_idx in range(num_time_step):
                time_step_mask = (traveler_data_tensor[:, 1].long()==time_step_idx)
                r_time_step_per_visit_of_travelers = risks_per_visit_of_travelers[time_step_mask] # Shape: [num_visits_at_time_step]
                time_step_traveler_indices = traveler_data_tensor[time_step_mask, 0].long().to(device) # Shape: [num_visits_at_time_step]

                # Step 1: Identify unique values in time_step_travelers_indices
                unique_traveler_idx, inverse_indices = torch.unique(time_step_traveler_indices, return_inverse=True)
                # Step 2: Sum up the values of r_time_step_per_visit_of_urbano_agents according to the unique values in time_step_urbano_agents_indices
                sum_risk_of_unique_travelers = torch.zeros_like(unique_traveler_idx, dtype=r_time_step_per_visit_of_travelers.dtype)
                sum_risk_of_unique_travelers.index_add_(0, inverse_indices, r_time_step_per_visit_of_travelers)
                # Step 3: Create the result tensor
                result = torch.stack((sum_risk_of_unique_travelers, unique_traveler_idx), dim=0) # Shape: [2, num_unique_ua_indices_at_time_step]
                risks_of_travelers_by_time_step.append(result)
        
        risks_of_all_travelers = torch.zeros(len(index_to_traveler_id)).to(device)
        for i in range(len(risks_of_travelers_by_time_step)):
            time_step_risks = risks_of_travelers_by_time_step[i]
            risks_at_the_time_step = time_step_risks[0]
            traveler_idx_at_the_time_step = time_step_risks[1]
            risks_of_all_travelers.scatter_add_(0, traveler_idx_at_the_time_step.to(torch.long), risks_at_the_time_step.to(risks_of_all_travelers.dtype))
        return risks_of_all_travelers # Shape: [num_all_travelers]


    @staticmethod
    def pool_recover(traveler_statuses: torch.Tensor,
                     Q_tensor: torch.Tensor, # Shape: [num_of_total_Q_travelers, 2]
                     R_tensor: torch.Tensor, # Shape: [num_of_total_R_travelers, 2]
                     date_idx: int,
                     device:str):
        """
        Transfer people from quarantine compartments to recover.
        """
        if Q_tensor.size(0) == 0:
            return traveler_statuses, Q_tensor, R_tensor

        transit_to_recovery_mask = (Q_tensor[:, 1] == date_idx)
        # travelers_from_Q_to_R = Q_tensor[0, transit_to_recovery_mask] # Shape: [num_of_travelers_from_Q_to_R]
        travelers_from_Q_to_R = Q_tensor[transit_to_recovery_mask, 0] # Shape: [num_of_travelers_from_Q_to_R]
        # Remove travelers from Q_tensor and update traveler statuses
        Q_tensor = Q_tensor[~transit_to_recovery_mask, :]
        traveler_statuses[travelers_from_Q_to_R] = STATUS["R"]
        # Update R_tensor with new recovered travelers
        recovery_dates = torch.full_like(travelers_from_Q_to_R, fill_value=date_idx, device=device)
        R_tensor = torch.cat([R_tensor, torch.stack([travelers_from_Q_to_R, recovery_dates], dim=1)])
        return traveler_statuses, Q_tensor, R_tensor
    

    @staticmethod
    def testable_recover(tested_tensor: torch.Tensor, # Shape: [num_intestables, 2]
                        date_idx: int):
        """
        Transfer people from intestable to testable.
        """
        if tested_tensor.size(0) == 0:
            return tested_tensor

        transit_to_testable_mask = (tested_tensor[:, 1] == date_idx)
        tested_tensor = tested_tensor[~transit_to_testable_mask, :]
        return tested_tensor

    
    @staticmethod
    def bring_quarantined_S_to_S(traveler_statuses: torch.Tensor,
                                 Q_tensor: torch.Tensor, # Shape: [num_of_total_Q_travelers, 2]
                                 date_idx: int):
        """
        This covers the special case of people who were in S and not infected but ended up in Q.
        """
        if Q_tensor.size(0) == 0:
            return traveler_statuses, Q_tensor

        transit_to_s_mask = (Q_tensor[:, 1] == date_idx)
        travelers_from_Q_to_S = Q_tensor[transit_to_s_mask, 0] # Shape: [num_of_travelers_from_Q_to_R]
        # Remove travelers from Q_tensor and update traveler statuses
        Q_tensor = Q_tensor[~transit_to_s_mask, :]
        traveler_statuses[travelers_from_Q_to_S] = STATUS["S"]

        ######################################### update stationary distribution#############################
        # for mega_agent_name, mega_agent in all_mega_agents.items():
        #     if mega_agent.MegaAgentPopulation == 0:
        #         continue
        #     travelers_from_Q_to_S_len = len(travelers_from_Q_to_S)
        #     if travelers_from_Q_to_S_len == 0:
        #         continue
            
        #     for ts in range(1, 7):
        #         # Compute the new values: current value + travelers_from_Q_to_S_len, capped at original tensor values
        #         new_values = torch.clamp(mega_agent.TransitionMatrices[ts][mega_agent.non_zero_mask[ts]] + travelers_from_Q_to_S_len, 
        #                                  max = mega_agent.NonModifiedTransitionMatrices[ts][mega_agent.non_zero_mask[ts]])
        #         mega_agent.TransitionMatrices[ts][mega_agent.non_zero_mask[ts]] = new_values
        #         transition_tensor = mega_agent.TransitionMatrices[ts]
        #          # Convert the transition_tensor to cuda version
        #         transition_tensor = transition_tensor.cuda()
        #         # Normalize the transition matrix to make the rows sum to 1
        #         transition_tensor = transition_tensor / transition_tensor.sum(dim=1, keepdim=True)
        #         # Compute stationary distribution
        #         stationary_distribution = compute_stationary_distribution(transition_tensor, iteration=sd_iteration)
        #         stationary_distribution = stationary_distribution.cpu()
        #         transition_tensor = transition_tensor.cpu()
        #         # Convert to NumPy
        #         stationary_distribution = stationary_distribution.numpy()
        #         mega_agent.FacilityStationaryDistribution[ts] = stationary_distribution # Shape: [1, number_of_facility]
        return traveler_statuses, Q_tensor


    @staticmethod
    def testing_fixed_amount_random_residents(q_end_date_idx: int, 
                                              testing_population: int,
                                              test_accuracy_rate: float, 
                                              prob_of_self_quarantined: float,
                                              traveler_statuses: torch.Tensor,
                                              all_travelers_tensor: torch.Tensor,
                                              E_tensor: torch.Tensor,
                                              Ia_tensor: torch.Tensor,
                                              Is_tensor: torch.Tensor,
                                              Q_tensor: torch.Tensor,
                                              Qe_tensor: torch.Tensor,
                                              Qa_tensor: torch.Tensor,
                                              Qs_tensor: torch.Tensor,
                                              tested_tensor: torch.Tensor, # shape: [num_of_tested_visitors, 2]
                                              testing_effective_end_day_idx:int,
                                              device: str):
        testable_mask = ~torch.isin(all_travelers_tensor, tested_tensor[:, 0])
        testable_travelers = all_travelers_tensor[testable_mask]

        # Check if the number of visit_travelers exceeds the desired testing population size
        if testable_travelers.size(0) > testing_population:
            # Generate a random permutation of indices (0 to size-1) and select the first 'testing_population' indices
            selected_indices = torch.randperm(testable_travelers.size(0))[:testing_population]
            # Select a random subset of travelers from visit_travelers using the random indices
            testing_travelers = testable_travelers[selected_indices]
            # Sort the selected travelers in ascending order, keeping only the sorted values
            testing_travelers = torch.sort(testing_travelers)[0]
        else:
            # If the number of visit_travelers is less than or equal to testing_population,
            # sort all visit_travelers in ascending order, keeping only the sorted values
            testing_travelers = torch.sort(testable_travelers)[0]
        
        if testing_travelers.size(0) == 0:
            #return traveler_statuses, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor
            return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor, None

        testing_travelers_status = traveler_statuses[testing_travelers] # shape: [num_of_quarantined_travelers]
        s_mask = (testing_travelers_status==STATUS["S"])
        s_travelers = testing_travelers[s_mask]
        e_mask = (testing_travelers_status==STATUS["E"])
        e_travelers = testing_travelers[e_mask]
        ia_mask = (testing_travelers_status==STATUS["Ia"])
        ia_travelers = testing_travelers[ia_mask]
        is_mask = (testing_travelers_status==STATUS["Is"])
        is_travelers = testing_travelers[is_mask]

        # Create a tensor of the same shape filled with the inaccu rate for s
        inaccu_tensor = torch.full_like(s_travelers, fill_value=1.0-test_accuracy_rate, dtype=torch.float)
        inaccu_mask = torch.bernoulli(inaccu_tensor).bool()
        testing_positive_s_travelers = s_travelers[inaccu_mask]
        quarantine_prob_tensor_for_s = torch.full_like(testing_positive_s_travelers, fill_value=prob_of_self_quarantined, dtype=torch.float)
        quarantine_mask_for_s = torch.bernoulli(quarantine_prob_tensor_for_s).bool()
        quarantined_s_travelers = testing_positive_s_travelers[quarantine_mask_for_s]
        
        def get_quarantined_travelers(comp_travelers, test_accuracy_rate):
            # Create a tensor of the same shape filled with the accu rate
            accu_tensor = torch.full_like(comp_travelers, fill_value=test_accuracy_rate, dtype=torch.float)
            # Use torch.bernoulli to create a mask
            accu_mask = torch.bernoulli(accu_tensor).bool()
            testing_positive_travelers = comp_travelers[accu_mask]
            # Create a tensor of the same shape filled with the prob_of_self_quarantined
            quarantine_prob_tensor = torch.full_like(testing_positive_travelers, fill_value=prob_of_self_quarantined, dtype=torch.float)
            # Use torch.bernoulli to create a mask
            quarantine_mask = torch.bernoulli(quarantine_prob_tensor).bool()
            quarantined_travelers = testing_positive_travelers[quarantine_mask]
            return quarantined_travelers
        # If a traveler is E then Qe, if Ia then Qa, if Is then Qs
        qe_travelers = get_quarantined_travelers(e_travelers, test_accuracy_rate)
        qa_travelers = get_quarantined_travelers(ia_travelers, test_accuracy_rate)
        qs_travelers = get_quarantined_travelers(is_travelers, test_accuracy_rate)
        quarantined_travelers = torch.cat((quarantined_s_travelers, qe_travelers, qa_travelers, qs_travelers), dim=0)
        # Update tested_tensor with new travelers
        testing_effective_end_day_idxs = torch.full_like(quarantined_travelers, fill_value=testing_effective_end_day_idx, device=device)
        tested_tensor = torch.cat([tested_tensor, torch.stack([quarantined_travelers, testing_effective_end_day_idxs], dim=1)])     

        def remove_travelers_from_comp(tgt_traveler_tensors, comp_travelers_status):
            remove_mask = ~torch.isin(comp_travelers_status[:, 0], tgt_traveler_tensors)
            filtered_comp_traveler_status = comp_travelers_status[remove_mask, :]
            return filtered_comp_traveler_status

        # Update quarantine tensor with new recovered travelers
        if quarantined_s_travelers.size(0) != 0:
            # move falsely positive s travelers to corresponding quarantine compartment
            traveler_statuses[quarantined_s_travelers] = STATUS["Q"]
            q_quarantine_dates = torch.full_like(quarantined_s_travelers, fill_value=q_end_date_idx, device=device)
            Q_tensor = torch.cat([Q_tensor, torch.stack([quarantined_s_travelers, q_quarantine_dates], dim=1)])
        if qe_travelers.size(0) != 0:
            E_tensor = remove_travelers_from_comp(qe_travelers, E_tensor)
            traveler_statuses[qe_travelers] = STATUS["Qe"]
            qe_quarantine_dates = torch.full_like(qe_travelers, fill_value=q_end_date_idx, device=device)
            Qe_tensor = torch.cat([Qe_tensor, torch.stack([qe_travelers, qe_quarantine_dates], dim=1)])
        if qa_travelers.size(0) != 0:
            Ia_tensor = remove_travelers_from_comp(qa_travelers, Ia_tensor)
            traveler_statuses[qa_travelers] = STATUS["Qa"]
            qa_quarantine_dates = torch.full_like(qa_travelers, fill_value=q_end_date_idx, device=device)
            Qa_tensor = torch.cat([Qa_tensor, torch.stack([qa_travelers, qa_quarantine_dates], dim=1)])
        if qs_travelers.size(0) != 0:
            Is_tensor = remove_travelers_from_comp(qs_travelers, Is_tensor)
            traveler_statuses[qs_travelers] = STATUS["Qs"]
            qs_quarantine_dates = torch.full_like(qs_travelers, fill_value=q_end_date_idx, device=device)
            Qs_tensor = torch.cat([Qs_tensor, torch.stack([qs_travelers, qs_quarantine_dates], dim=1)])

        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor, quarantined_travelers


    @staticmethod
    def testing_fixed_amount_residents_weighed_by_individual_risk(date:datetime,
                                                                facility_hazards: torch.Tensor,
                                                                f_manager:FacilityManager,
                                                                ma_Manager,
                                                                whole_simulation_period_bi,
                                                                q_end_date_idx: int, 
                                                                testing_population: int,
                                                                test_accuracy_rate: float, 
                                                                prob_of_self_quarantined: float,
                                                                traveler_statuses: torch.Tensor,
                                                                E_tensor: torch.Tensor,
                                                                Ia_tensor: torch.Tensor,
                                                                Is_tensor: torch.Tensor,
                                                                Q_tensor: torch.Tensor,
                                                                Qe_tensor: torch.Tensor,
                                                                Qa_tensor: torch.Tensor,
                                                                Qs_tensor: torch.Tensor,
                                                                tested_tensor: torch.Tensor, # shape: [num_of_tested_visitors, 2]
                                                                testing_effective_end_day_idx:int,
                                                                device: str):       
        ###################################################
        # risks_of_ua = MegaAgentManager.calculate_all_urbano_agent_risks(date, facility_hazards, f_manager, ma_Manager, whole_simulation_period_bi, traveler_statuses, device)
        # # Sort ua by risk in descending order
        # sorted_risks_of_ua, sorted_ua_indices = torch.sort(risks_of_ua, descending=True)
        # sorted_ua_indices = sorted_ua_indices.tolist()
        # print(sorted_ua_indices[:15])

        # testing_traveler_pool = set()
        # for ua_idx in sorted_ua_indices:
        #     ua_name = whole_simulation_period_bi.IndicesUrbanoAgentsMapping[ua_idx]
        #     travelers = set(whole_simulation_period_bi.urbano_agents_travelers_mapping[ua_name])
        #     if len(travelers) + len(testing_traveler_pool) >= testing_population:
        #         testing_traveler_pool.update(travelers)
        #         break
        #     else:
        #         testing_traveler_pool.update(travelers)
        # testing_traveler_pool = torch.tensor(list(testing_traveler_pool)).to(device)      
        # testable_mask = ~torch.isin(testing_traveler_pool, tested_tensor[:, 0])
        # testable_travelers = testing_traveler_pool[testable_mask]
        ###################################################
        all_travelers_tensor = torch.tensor(sorted(whole_simulation_period_bi.AllTravelers), dtype=torch.long, device=device)
        mask = ((traveler_statuses == STATUS["S"]) | (traveler_statuses == STATUS["E"]) |\
                (traveler_statuses == STATUS["Is"]) | (traveler_statuses == STATUS["Ia"]))
        all_testable_traveler_idx = all_travelers_tensor[mask]

        risks_of_all_travelers = MegaAgentManager.calculate_all_travelers_risks(date, facility_hazards, f_manager, ma_Manager, whole_simulation_period_bi, traveler_statuses, device)
        # Sort all travelers by risk in descending order
        sorted_risks_of_all_travelers, sorted_all_traveler_idx = torch.sort(risks_of_all_travelers, descending=True)
        mask = torch.isin(sorted_all_traveler_idx, all_testable_traveler_idx)
        sorted_infectable_traveler_idx = sorted_all_traveler_idx[mask] # S,E,I

        print("sorted infectables by risk, first 15th: ", sorted_infectable_traveler_idx[:15])
        print("all_infectable_traveler_idx len: ", sorted_infectable_traveler_idx.shape)

        testing_traveler_pool = sorted_infectable_traveler_idx
        testable_mask = ~torch.isin(testing_traveler_pool, tested_tensor[:, 0])
        testable_travelers = testing_traveler_pool[testable_mask]
        testing_travelers = testable_travelers[:testing_population] # S,E,I
        testing_travelers = torch.sort(testing_travelers)[0] # S,E,I

        # testing_traveler_pool = sorted_infectable_traveler_idx
        # testing_travelers = testing_traveler_pool[:testing_population] # S,E,I
        # testing_travelers = torch.sort(testing_travelers)[0] # S,E,I
        
        # print("testing travelers: ", testing_travelers[:15])

        if testing_travelers.size(0) == 0:
            return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor, None

        testing_travelers_status = traveler_statuses[testing_travelers] # shape: [num_of_quarantined_travelers]
        s_mask = (testing_travelers_status==STATUS["S"])
        s_travelers = testing_travelers[s_mask]
        e_mask = (testing_travelers_status==STATUS["E"])
        e_travelers = testing_travelers[e_mask]
        ia_mask = (testing_travelers_status==STATUS["Ia"])
        ia_travelers = testing_travelers[ia_mask]
        is_mask = (testing_travelers_status==STATUS["Is"])
        is_travelers = testing_travelers[is_mask]

        # Create a tensor of the same shape filled with the inaccu rate for s
        inaccu_tensor = torch.full_like(s_travelers, fill_value=1.0-test_accuracy_rate, dtype=torch.float)
        inaccu_mask = torch.bernoulli(inaccu_tensor).bool()
        testing_positive_s_travelers = s_travelers[inaccu_mask]
        quarantine_prob_tensor_for_s = torch.full_like(testing_positive_s_travelers, fill_value=prob_of_self_quarantined, dtype=torch.float)
        quarantine_mask_for_s = torch.bernoulli(quarantine_prob_tensor_for_s).bool()
        quarantined_s_travelers = testing_positive_s_travelers[quarantine_mask_for_s]
        
        def get_quarantined_travelers(comp_travelers, test_accuracy_rate):
            # Create a tensor of the same shape filled with the accu rate
            accu_tensor = torch.full_like(comp_travelers, fill_value=test_accuracy_rate, dtype=torch.float)
            # Use torch.bernoulli to create a mask
            accu_mask = torch.bernoulli(accu_tensor).bool()
            testing_positive_travelers = comp_travelers[accu_mask]
            # Create a tensor of the same shape filled with the prob_of_self_quarantined
            quarantine_prob_tensor = torch.full_like(testing_positive_travelers, fill_value=prob_of_self_quarantined, dtype=torch.float)
            # Use torch.bernoulli to create a mask
            quarantine_mask = torch.bernoulli(quarantine_prob_tensor).bool()
            quarantined_travelers = testing_positive_travelers[quarantine_mask]
            return quarantined_travelers
        # If a traveler is E then Qe, if Ia then Qa, if Is then Qs
        qe_travelers = get_quarantined_travelers(e_travelers, test_accuracy_rate)
        qa_travelers = get_quarantined_travelers(ia_travelers, test_accuracy_rate)
        qs_travelers = get_quarantined_travelers(is_travelers, test_accuracy_rate)
        # quarantined_s_travelers = s_travelers
        # qe_travelers = e_travelers
        # qa_travelers = ia_travelers
        # qs_travelers = is_travelers
        quarantined_travelers = torch.cat((quarantined_s_travelers, qe_travelers, qa_travelers, qs_travelers), dim=0)
        # Update tested_tensor with new travelers
        testing_effective_end_day_idxs = torch.full_like(quarantined_travelers, fill_value=testing_effective_end_day_idx, device=device)
        tested_tensor = torch.cat([tested_tensor, torch.stack([quarantined_travelers, testing_effective_end_day_idxs], dim=1)])     
        print("quarantined travelers, first 15th: ", quarantined_travelers[:15]) 

        def remove_travelers_from_comp(tgt_traveler_tensors, comp_travelers_status):
            remove_mask = ~torch.isin(comp_travelers_status[:, 0], tgt_traveler_tensors)
            filtered_comp_traveler_status = comp_travelers_status[remove_mask, :]
            return filtered_comp_traveler_status

        # Update quarantine tensor with new recovered travelers
        if quarantined_s_travelers.size(0) != 0:
            # move falsely positive s travelers to corresponding quarantine compartment
            traveler_statuses[quarantined_s_travelers] = STATUS["Q"]
            q_quarantine_dates = torch.full_like(quarantined_s_travelers, fill_value=q_end_date_idx, device=device)
            Q_tensor = torch.cat([Q_tensor, torch.stack([quarantined_s_travelers, q_quarantine_dates], dim=1)])
        if qe_travelers.size(0) != 0:
            E_tensor = remove_travelers_from_comp(qe_travelers, E_tensor)
            traveler_statuses[qe_travelers] = STATUS["Qe"]
            qe_quarantine_dates = torch.full_like(qe_travelers, fill_value=q_end_date_idx, device=device)
            Qe_tensor = torch.cat([Qe_tensor, torch.stack([qe_travelers, qe_quarantine_dates], dim=1)])
        if qa_travelers.size(0) != 0:
            Ia_tensor = remove_travelers_from_comp(qa_travelers, Ia_tensor)
            traveler_statuses[qa_travelers] = STATUS["Qa"]
            qa_quarantine_dates = torch.full_like(qa_travelers, fill_value=q_end_date_idx, device=device)
            Qa_tensor = torch.cat([Qa_tensor, torch.stack([qa_travelers, qa_quarantine_dates], dim=1)])
        if qs_travelers.size(0) != 0:
            Is_tensor = remove_travelers_from_comp(qs_travelers, Is_tensor)
            traveler_statuses[qs_travelers] = STATUS["Qs"]
            qs_quarantine_dates = torch.full_like(qs_travelers, fill_value=q_end_date_idx, device=device)
            Qs_tensor = torch.cat([Qs_tensor, torch.stack([qs_travelers, qs_quarantine_dates], dim=1)])

        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor, quarantined_travelers


    @staticmethod
    def testing_fixed_amount_in_specific_facilities(targeted_facilities: list,
                                                    num_time_steps: int,
                                                    whole_simulation_period_bi,
                                                    testing_date,
                                                    q_end_date_idx: int, 
                                                    testing_population: int,
                                                    test_accuracy_rate: float, 
                                                    prob_of_self_quarantined: float,
                                                    traveler_statuses: torch.Tensor,
                                                    E_tensor: torch.Tensor,
                                                    Ia_tensor: torch.Tensor,
                                                    Is_tensor: torch.Tensor,
                                                    Q_tensor: torch.Tensor,
                                                    Qe_tensor: torch.Tensor,
                                                    Qa_tensor: torch.Tensor,
                                                    Qs_tensor: torch.Tensor,
                                                    tested_tensor: torch.Tensor, # shape: [num_of_tested_visitors, 2]
                                                    testing_effective_end_day_idx:int,
                                                    device: str):
        """
        The selected population will be chosen from all travelers who visit the targeted blocks.
        """
        visit_travelers = FacilityManager.get_visitor_ids_in_target_facilities(testing_date,
                                                                               targeted_facilities, 
                                                                               whole_simulation_period_bi,
                                                                               device,
                                                                               num_time_steps)
        testable_mask = ~torch.isin(visit_travelers, tested_tensor[:, 0])
        visit_travelers = visit_travelers[testable_mask]

        # Check if the number of visit_travelers exceeds the desired testing population size
        if visit_travelers.size(0) > testing_population:
            # Generate a random permutation of indices (0 to size-1) and select the first 'testing_population' indices
            selected_indices = torch.randperm(visit_travelers.size(0))[:testing_population]
            # Select a random subset of travelers from visit_travelers using the random indices
            testing_travelers = visit_travelers[selected_indices]
            # Sort the selected travelers in ascending order, keeping only the sorted values
            testing_travelers = torch.sort(testing_travelers)[0]
        else:
            # If the number of visit_travelers is less than or equal to testing_population,
            # sort all visit_travelers in ascending order, keeping only the sorted values
            testing_travelers = torch.sort(visit_travelers)[0]
        
        if testing_travelers.size(0) == 0:
            #return traveler_statuses, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor
            return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor, None
        
        testing_travelers_status = traveler_statuses[testing_travelers] # shape: [num_of_quarantined_travelers]
        s_mask = (testing_travelers_status==STATUS["S"])
        s_travelers = testing_travelers[s_mask]
        e_mask = (testing_travelers_status==STATUS["E"])
        e_travelers = testing_travelers[e_mask]
        ia_mask = (testing_travelers_status==STATUS["Ia"])
        ia_travelers = testing_travelers[ia_mask]
        is_mask = (testing_travelers_status==STATUS["Is"])
        is_travelers = testing_travelers[is_mask]

        # Create a tensor of the same shape filled with the inaccu rate for s
        inaccu_tensor = torch.full_like(s_travelers, fill_value=1-test_accuracy_rate, dtype=torch.float)
        inaccu_mask = torch.bernoulli(inaccu_tensor).bool()
        testing_positive_s_travelers = s_travelers[inaccu_mask]
        quarantine_prob_tensor_for_s = torch.full_like(testing_positive_s_travelers, fill_value=prob_of_self_quarantined, dtype=torch.float)
        quarantine_mask_for_s = torch.bernoulli(quarantine_prob_tensor_for_s).bool()
        quarantined_s_travelers = testing_positive_s_travelers[quarantine_mask_for_s]

        def get_quarantined_travelers(comp_travelers, test_accuracy_rate):
            # Create a tensor of the same shape filled with the accu rate
            accu_tensor = torch.full_like(comp_travelers, fill_value=test_accuracy_rate, dtype=torch.float)
            # Use torch.bernoulli to create a mask
            accu_mask = torch.bernoulli(accu_tensor).bool()
            testing_positive_travelers = comp_travelers[accu_mask]
            # Create a tensor of the same shape filled with the prob_of_self_quarantined
            quarantine_prob_tensor = torch.full_like(testing_positive_travelers, fill_value=prob_of_self_quarantined, dtype=torch.float)
            # Use torch.bernoulli to create a mask
            quarantine_mask = torch.bernoulli(quarantine_prob_tensor).bool()
            quarantined_travelers = testing_positive_travelers[quarantine_mask]
            return quarantined_travelers
        # If a traveler is E then Qe, if Ia then Qa, if Is then Qs
        qe_travelers = get_quarantined_travelers(e_travelers, test_accuracy_rate)
        qa_travelers = get_quarantined_travelers(ia_travelers, test_accuracy_rate)
        qs_travelers = get_quarantined_travelers(is_travelers, test_accuracy_rate)
        quarantined_travelers = torch.cat((quarantined_s_travelers, qe_travelers, qa_travelers, qs_travelers), dim=0)
        # Update tested_tensor with new travelers
        testing_effective_end_day_idxs = torch.full_like(quarantined_travelers, fill_value=testing_effective_end_day_idx, device=device)
        tested_tensor = torch.cat([tested_tensor, torch.stack([quarantined_travelers, testing_effective_end_day_idxs], dim=1)])     

        def remove_travelers_from_comp(tgt_traveler_tensors, comp_travelers_status):
            remove_mask = ~torch.isin(comp_travelers_status[:, 0], tgt_traveler_tensors)
            filtered_comp_traveler_status = comp_travelers_status[remove_mask, :]
            return filtered_comp_traveler_status

        # Update quarantine tensor with new recovered travelers
        if quarantined_s_travelers.size(0) != 0:
            # move falsely positive s travelers to corresponding quarantine compartment
            traveler_statuses[quarantined_s_travelers] = STATUS["Q"]
            q_quarantine_dates = torch.full_like(quarantined_s_travelers, fill_value=q_end_date_idx, device=device)
            Q_tensor = torch.cat([Q_tensor, torch.stack([quarantined_s_travelers, q_quarantine_dates], dim=1)])
        if qe_travelers.size(0) != 0:
            E_tensor = remove_travelers_from_comp(qe_travelers, E_tensor)
            traveler_statuses[qe_travelers] = STATUS["Qe"]
            qe_quarantine_dates = torch.full_like(qe_travelers, fill_value=q_end_date_idx, device=device)
            Qe_tensor = torch.cat([Qe_tensor, torch.stack([qe_travelers, qe_quarantine_dates], dim=1)])
        if qa_travelers.size(0) != 0:
            Ia_tensor = remove_travelers_from_comp(qa_travelers, Ia_tensor)
            traveler_statuses[qa_travelers] = STATUS["Qa"]
            qa_quarantine_dates = torch.full_like(qa_travelers, fill_value=q_end_date_idx, device=device)
            Qa_tensor = torch.cat([Qa_tensor, torch.stack([qa_travelers, qa_quarantine_dates], dim=1)])
        if qs_travelers.size(0) != 0:
            Is_tensor = remove_travelers_from_comp(qs_travelers, Is_tensor)
            traveler_statuses[qs_travelers] = STATUS["Qs"]
            qs_quarantine_dates = torch.full_like(qs_travelers, fill_value=q_end_date_idx, device=device)
            Qs_tensor = torch.cat([Qs_tensor, torch.stack([qs_travelers, qs_quarantine_dates], dim=1)])
        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor, quarantined_travelers

    
    @staticmethod
    def testing_fixed_amount_in_specific_blocks(targeted_block_indices: list,
                                                num_time_steps: int,
                                                whole_simulation_period_bi,
                                                testing_date,
                                                q_end_date_idx: int, 
                                                testing_population: int,
                                                test_accuracy_rate: float, 
                                                prob_of_self_quarantined: float,
                                                traveler_statuses: torch.Tensor,
                                                E_tensor: torch.Tensor,
                                                Ia_tensor: torch.Tensor,
                                                Is_tensor: torch.Tensor,
                                                Q_tensor: torch.Tensor,
                                                Qe_tensor: torch.Tensor,
                                                Qa_tensor: torch.Tensor,
                                                Qs_tensor: torch.Tensor,
                                                tested_tensor: torch.Tensor, # shape: [num_of_tested_visitors, 2]
                                                testing_effective_end_day_idx:int,
                                                device: str):
        """
        The selected population will be chosen from all travelers who visit the targeted blocks.
        """
        visit_travelers = FacilityManager.get_visitor_ids_in_target_blocks(testing_date,
                                                                           targeted_block_indices, 
                                                                           whole_simulation_period_bi,
                                                                           device,
                                                                           num_time_steps)
        testable_mask = ~torch.isin(visit_travelers, tested_tensor[:, 0])
        visit_travelers = visit_travelers[testable_mask]
        # Check if the number of visit_travelers exceeds the desired testing population size
        if visit_travelers.size(0) > testing_population:
            # Generate a random permutation of indices (0 to size-1) and select the first 'testing_population' indices
            selected_indices = torch.randperm(visit_travelers.size(0))[:testing_population]
            # Select a random subset of travelers from visit_travelers using the random indices
            testing_travelers = visit_travelers[selected_indices]
            # Sort the selected travelers in ascending order, keeping only the sorted values
            testing_travelers = torch.sort(testing_travelers)[0]
        else:
            # If the number of visit_travelers is less than or equal to testing_population,
            # sort all visit_travelers in ascending order, keeping only the sorted values
            testing_travelers = torch.sort(visit_travelers)[0]
        
        if testing_travelers.size(0) == 0:
            #return traveler_statuses, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor
            return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor, None

        testing_travelers_status = traveler_statuses[testing_travelers] # shape: [num_of_quarantined_travelers]
        s_mask = (testing_travelers_status==STATUS["S"])
        s_travelers = testing_travelers[s_mask]
        e_mask = (testing_travelers_status==STATUS["E"])
        e_travelers = testing_travelers[e_mask]
        ia_mask = (testing_travelers_status==STATUS["Ia"])
        ia_travelers = testing_travelers[ia_mask]
        is_mask = (testing_travelers_status==STATUS["Is"])
        is_travelers = testing_travelers[is_mask]

        # Create a tensor of the same shape filled with the inaccu rate for s
        inaccu_tensor = torch.full_like(s_travelers, fill_value=1-test_accuracy_rate, dtype=torch.float)
        inaccu_mask = torch.bernoulli(inaccu_tensor).bool()
        testing_positive_s_travelers = s_travelers[inaccu_mask]
        quarantine_prob_tensor_for_s = torch.full_like(testing_positive_s_travelers, fill_value=prob_of_self_quarantined, dtype=torch.float)
        quarantine_mask_for_s = torch.bernoulli(quarantine_prob_tensor_for_s).bool()
        quarantined_s_travelers = testing_positive_s_travelers[quarantine_mask_for_s]

        def get_quarantined_travelers(comp_travelers, test_accuracy_rate):
            # Create a tensor of the same shape filled with the accu rate
            accu_tensor = torch.full_like(comp_travelers, fill_value=test_accuracy_rate, dtype=torch.float)
            # Use torch.bernoulli to create a mask
            accu_mask = torch.bernoulli(accu_tensor).bool()
            testing_positive_travelers = comp_travelers[accu_mask]
            # Create a tensor of the same shape filled with the prob_of_self_quarantined
            quarantine_prob_tensor = torch.full_like(testing_positive_travelers, fill_value=prob_of_self_quarantined, dtype=torch.float)
            # Use torch.bernoulli to create a mask
            quarantine_mask = torch.bernoulli(quarantine_prob_tensor).bool()
            quarantined_travelers = testing_positive_travelers[quarantine_mask]
            return quarantined_travelers
        # If a traveler is E then Qe, if Ia then Qa, if Is then Qs
        qe_travelers = get_quarantined_travelers(e_travelers, test_accuracy_rate)
        qa_travelers = get_quarantined_travelers(ia_travelers, test_accuracy_rate)
        qs_travelers = get_quarantined_travelers(is_travelers, test_accuracy_rate)
        quarantined_travelers = torch.cat((quarantined_s_travelers, qe_travelers, qa_travelers, qs_travelers), dim=0)
        # Update tested_tensor with new travelers
        testing_effective_end_day_idxs = torch.full_like(quarantined_travelers, fill_value=testing_effective_end_day_idx, device=device)
        tested_tensor = torch.cat([tested_tensor, torch.stack([quarantined_travelers, testing_effective_end_day_idxs], dim=1)])     
  

        def remove_travelers_from_comp(tgt_traveler_tensors, comp_travelers_status):
            remove_mask = ~torch.isin(comp_travelers_status[:, 0], tgt_traveler_tensors)
            filtered_comp_traveler_status = comp_travelers_status[remove_mask, :]
            return filtered_comp_traveler_status

        # Update quarantine tensor with new recovered travelers
        if quarantined_s_travelers.size(0) != 0:
            # move falsely positive s travelers to corresponding quarantine compartment
            traveler_statuses[quarantined_s_travelers] = STATUS["Q"]
            q_quarantine_dates = torch.full_like(quarantined_s_travelers, fill_value=q_end_date_idx, device=device)
            Q_tensor = torch.cat([Q_tensor, torch.stack([quarantined_s_travelers, q_quarantine_dates], dim=1)])
        if qe_travelers.size(0) != 0:
            E_tensor = remove_travelers_from_comp(qe_travelers, E_tensor)
            traveler_statuses[qe_travelers] = STATUS["Qe"]
            qe_quarantine_dates = torch.full_like(qe_travelers, fill_value=q_end_date_idx, device=device)
            Qe_tensor = torch.cat([Qe_tensor, torch.stack([qe_travelers, qe_quarantine_dates], dim=1)])
        if qa_travelers.size(0) != 0:
            Ia_tensor = remove_travelers_from_comp(qa_travelers, Ia_tensor)
            traveler_statuses[qa_travelers] = STATUS["Qa"]
            qa_quarantine_dates = torch.full_like(qa_travelers, fill_value=q_end_date_idx, device=device)
            Qa_tensor = torch.cat([Qa_tensor, torch.stack([qa_travelers, qa_quarantine_dates], dim=1)])
        if qs_travelers.size(0) != 0:
            Is_tensor = remove_travelers_from_comp(qs_travelers, Is_tensor)
            traveler_statuses[qs_travelers] = STATUS["Qs"]
            qs_quarantine_dates = torch.full_like(qs_travelers, fill_value=q_end_date_idx, device=device)
            Qs_tensor = torch.cat([Qs_tensor, torch.stack([qs_travelers, qs_quarantine_dates], dim=1)])
        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor, quarantined_travelers


    @staticmethod
    def testing_fixed_amount_in_specific_blocks_by_home_prevalence(q_end_date_idx: int, 
                                                                   testing_population: int,
                                                                   testing_traveler_pool: torch.Tensor,
                                                                   test_accuracy_rate: float, 
                                                                   prob_of_self_quarantined: float,
                                                                   traveler_statuses: torch.Tensor,
                                                                   E_tensor: torch.Tensor,
                                                                   Ia_tensor: torch.Tensor,
                                                                   Is_tensor: torch.Tensor,
                                                                   Q_tensor: torch.Tensor,
                                                                   Qe_tensor: torch.Tensor,
                                                                   Qa_tensor: torch.Tensor,
                                                                   Qs_tensor: torch.Tensor,
                                                                   tested_tensor: torch.Tensor, # shape: [num_of_tested_visitors, 2]
                                                                   testing_effective_end_day_idx:int,
                                                                   device: str):
        """
        The selected population will be chosen from mega agents' residents. Mega agents are ranked by mega agent infection cases.
        """
        testable_mask = ~torch.isin(testing_traveler_pool, tested_tensor[:, 0])
        testing_traveler_pool = testing_traveler_pool[testable_mask]

        # Check if the number of visit_travelers exceeds the desired testing population size
        if testing_traveler_pool.size(0) > testing_population:
            # raise Exception("reach here!")
            # Generate a random permutation of indices (0 to size-1) and select the first 'testing_population' indices
            selected_indices = torch.randperm(testing_traveler_pool.size(0))[:testing_population]
            # Select a random subset of travelers from visit_travelers using the random indices
            testing_travelers = testing_traveler_pool[selected_indices]
            # Sort the selected travelers in ascending order, keeping only the sorted values
            testing_travelers = torch.sort(testing_travelers)[0]
        else:
            # If the number of visit_travelers is less than or equal to testing_population,
            # sort all visit_travelers in ascending order, keeping only the sorted values
            testing_travelers = torch.sort(testing_traveler_pool)[0]
        
        if testing_travelers.size(0) == 0:
            #return traveler_statuses, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor
            return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor, None

        testing_travelers_status = traveler_statuses[testing_travelers] # shape: [num_of_quarantined_travelers]
        s_mask = (testing_travelers_status==STATUS["S"])
        s_travelers = testing_travelers[s_mask]
        e_mask = (testing_travelers_status==STATUS["E"])
        e_travelers = testing_travelers[e_mask]
        ia_mask = (testing_travelers_status==STATUS["Ia"])
        ia_travelers = testing_travelers[ia_mask]
        is_mask = (testing_travelers_status==STATUS["Is"])
        is_travelers = testing_travelers[is_mask]

        # Create a tensor of the same shape filled with the inaccu rate for s
        inaccu_tensor = torch.full_like(s_travelers, fill_value=1-test_accuracy_rate, dtype=torch.float)
        inaccu_mask = torch.bernoulli(inaccu_tensor).bool()
        testing_positive_s_travelers = s_travelers[inaccu_mask]
        quarantine_prob_tensor_for_s = torch.full_like(testing_positive_s_travelers, fill_value=prob_of_self_quarantined, dtype=torch.float)
        quarantine_mask_for_s = torch.bernoulli(quarantine_prob_tensor_for_s).bool()
        quarantined_s_travelers = testing_positive_s_travelers[quarantine_mask_for_s]
        
        def get_quarantined_travelers(comp_travelers, test_accuracy_rate):
            # Create a tensor of the same shape filled with the accu rate
            accu_tensor = torch.full_like(comp_travelers, fill_value=test_accuracy_rate, dtype=torch.float)
            # Use torch.bernoulli to create a mask
            accu_mask = torch.bernoulli(accu_tensor).bool()
            testing_positive_travelers = comp_travelers[accu_mask]
            # Create a tensor of the same shape filled with the prob_of_self_quarantined
            quarantine_prob_tensor = torch.full_like(testing_positive_travelers, fill_value=prob_of_self_quarantined, dtype=torch.float)
            # Use torch.bernoulli to create a mask
            quarantine_mask = torch.bernoulli(quarantine_prob_tensor).bool()
            quarantined_travelers = testing_positive_travelers[quarantine_mask]
            return quarantined_travelers
        # If a traveler is E then Qe, if Ia then Qa, if Is then Qs
        qe_travelers = get_quarantined_travelers(e_travelers, test_accuracy_rate)
        qa_travelers = get_quarantined_travelers(ia_travelers, test_accuracy_rate)
        qs_travelers = get_quarantined_travelers(is_travelers, test_accuracy_rate)
        quarantined_travelers = torch.cat((quarantined_s_travelers, qe_travelers, qa_travelers, qs_travelers), dim=0)
        # Update tested_tensor with new travelers
        testing_effective_end_day_idxs = torch.full_like(quarantined_travelers, fill_value=testing_effective_end_day_idx, device=device)
        tested_tensor = torch.cat([tested_tensor, torch.stack([quarantined_travelers, testing_effective_end_day_idxs], dim=1)])         

        def remove_travelers_from_comp(tgt_traveler_tensors, comp_travelers_status):
            remove_mask = ~torch.isin(comp_travelers_status[:, 0], tgt_traveler_tensors)
            filtered_comp_traveler_status = comp_travelers_status[remove_mask, :]
            return filtered_comp_traveler_status

        # Update quarantine tensor with new recovered travelers
        if quarantined_s_travelers.size(0) != 0:
            # move falsely positive s travelers to corresponding quarantine compartment
            traveler_statuses[quarantined_s_travelers] = STATUS["Q"]
            q_quarantine_dates = torch.full_like(quarantined_s_travelers, fill_value=q_end_date_idx, device=device)
            Q_tensor = torch.cat([Q_tensor, torch.stack([quarantined_s_travelers, q_quarantine_dates], dim=1)])
        if qe_travelers.size(0) != 0:
            E_tensor = remove_travelers_from_comp(qe_travelers, E_tensor)
            traveler_statuses[qe_travelers] = STATUS["Qe"]
            qe_quarantine_dates = torch.full_like(qe_travelers, fill_value=q_end_date_idx, device=device)
            Qe_tensor = torch.cat([Qe_tensor, torch.stack([qe_travelers, qe_quarantine_dates], dim=1)])
        if qa_travelers.size(0) != 0:
            Ia_tensor = remove_travelers_from_comp(qa_travelers, Ia_tensor)
            traveler_statuses[qa_travelers] = STATUS["Qa"]
            qa_quarantine_dates = torch.full_like(qa_travelers, fill_value=q_end_date_idx, device=device)
            Qa_tensor = torch.cat([Qa_tensor, torch.stack([qa_travelers, qa_quarantine_dates], dim=1)])
        if qs_travelers.size(0) != 0:
            Is_tensor = remove_travelers_from_comp(qs_travelers, Is_tensor)
            traveler_statuses[qs_travelers] = STATUS["Qs"]
            qs_quarantine_dates = torch.full_like(qs_travelers, fill_value=q_end_date_idx, device=device)
            Qs_tensor = torch.cat([Qs_tensor, torch.stack([qs_travelers, qs_quarantine_dates], dim=1)])
        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor, quarantined_travelers


    @staticmethod
    def get_random_blocks_with_specified_population(testing_population_count:int, whole_simulation_period_bi):
        def get_facility_visiting_travelers_mapping(whole_simulation_period_bi,
                                                    num_time_steps:int=6)->dict:
            f_travelers_dict = dict()
            for f_name in whole_simulation_period_bi.facility_time_step_urbano_agent_dic.keys():
                time_step_urbano_agent_dic = whole_simulation_period_bi.facility_time_step_urbano_agent_dic[f_name]
                traveler_set = set()
                for ts in range(1, num_time_steps+1):
                    urbano_agents = time_step_urbano_agent_dic[ts]
                    for ua in urbano_agents:
                        traveler_set.update(whole_simulation_period_bi.urbano_agents_travelers_mapping[ua])
                f_travelers_dict[f_name] = traveler_set
            return f_travelers_dict
        
        f_travelers_mapping= get_facility_visiting_travelers_mapping(whole_simulation_period_bi)
        
        # Convert dictionary to list of (block_id, resident_count) tuples
        block_visitors = {}
        for f_name, traveler_set in f_travelers_mapping.items():
            block_id = f_name[1]
            if block_id in block_visitors:
                block_visitors[block_id].update(traveler_set)
            else:
                block_visitors[block_id] = set()
                block_visitors[block_id].update(traveler_set)
        block_visitors = list((block_id, vistors) for block_id, vistors in block_visitors.items())
        
        # Shuffle the list of blocks
        random.shuffle(block_visitors)

        total_count = 0
        selected_blocks = set()
        for (block_id, vistors) in block_visitors:
            if total_count <= testing_population_count:
                total_count += len(vistors)
                selected_blocks.add(block_id)
            else:
                total_count += len(vistors)
                selected_blocks.add(block_id)
                break
        return selected_blocks        


    @staticmethod
    def record_new_daily_I_count(date,
                                 traveler_statuses, 
                                 all_travelers_tensor,
                                 travelers_to_sym_I, 
                                 travelers_to_asym_I, 
                                 ma_manager, 
                                 stat)->None:
        """
        assign Is and Ia to all_mega_agents
        """
        # Get Is, Ia
        Is_mask = (traveler_statuses==STATUS["Is"])
        Is_travelers = all_travelers_tensor[Is_mask]
        Ia_mask = (traveler_statuses==STATUS["Ia"])
        Ia_travelers = all_travelers_tensor[Ia_mask]
        I_travelers = torch.sort(torch.cat((Is_travelers, Ia_travelers),dim=0),descending=False).values

        for mega_agent_name in ma_manager.AllMegaAgentNames:
            # Get traveler indices for this MegaAgent
            mega_traveler_indices = ma_manager.ma_traveler_indices_mapping[mega_agent_name]
            new_sym_infected_mega_travelers = mega_traveler_indices[torch.isin(mega_traveler_indices, travelers_to_sym_I)]
            new_asym_infected_mega_travelers = mega_traveler_indices[torch.isin(mega_traveler_indices, travelers_to_asym_I)]
            I_NewDaily = new_sym_infected_mega_travelers.numel() + new_asym_infected_mega_travelers.numel()
            stat.MegaAgents_I_NewDaily[mega_agent_name][date].append(I_NewDaily)

            current_I_travelers = mega_traveler_indices[torch.isin(mega_traveler_indices, I_travelers)]
            stat.MegaAgents_I_cur[mega_agent_name][date].append(current_I_travelers.numel())


    @staticmethod
    def record_daily_stat(stat, date: datetime, traveler_statuses: torch.Tensor, all_travelers_tensor: torch.Tensor,
                          E_tensor: torch.Tensor, Is_tensor: torch.Tensor, Ia_tensor: torch.Tensor, R_tensor: torch.Tensor,
                          Q_tensor: torch.Tensor, Qe_tensor: torch.Tensor, Qs_tensor: torch.Tensor, Qa_tensor: torch.Tensor,
                          new_Is_count: int, new_Ia_count: int):
        # to record the epi-progression
        s_mask = (traveler_statuses==0) 
        s_travelers = all_travelers_tensor[s_mask] # Shape: [num_of_s_travelers]
        stat.S_agg[date].append(s_travelers.numel())
        stat.E_agg[date].append(E_tensor.size(0))
        stat.I_agg[date].append(Is_tensor.size(0) + Ia_tensor.size(0))
        stat.Is_agg[date].append(Is_tensor.size(0))
        stat.Ia_agg[date].append(Ia_tensor.size(0))
        stat.R_agg[date].append(R_tensor.size(0))
        stat.Q_agg[date].append(Q_tensor.size(0) + Qe_tensor.size(0) + Qs_tensor.size(0) + Qa_tensor.size(0))
        stat.Qsus_agg[date].append(Q_tensor.size(0))
        stat.Qe_agg[date].append(Qe_tensor.size(0))
        stat.Qs_agg[date].append(Qs_tensor.size(0))
        stat.Qa_agg[date].append(Qa_tensor.size(0))
        stat.I_NewDaily_agg[date].append(new_Ia_count + new_Is_count)

        
        # to record data for later calculation of effective reproduction number
        R_eff_dict = dict()
        R_eff_dict["new infectious count"] = dict()
        R_eff_dict["new infectious count"]["Ia count"] = new_Ia_count
        R_eff_dict["new infectious count"]["Is count"] = new_Is_count

        R_eff_dict["infectious count"] = {}
        R_eff_dict["infectious count"]["Ia count"] = Ia_tensor.size(0)
        R_eff_dict["infectious count"]["Is count"] = Is_tensor.size(0)
        stat.R_eff_agg[date].append(R_eff_dict)
    

    @staticmethod
    def reset_all_mega_agents(initial_traveler_statuses: torch.Tensor, 
                              all_travelers_tensor: torch.Tensor,
                              device: str):
        traveler_statuses = initial_traveler_statuses.clone()

        E_tensor = torch.empty((0,2), dtype=torch.long, device=device)
        
        Is_tensor = torch.empty((0,2), dtype=torch.long, device=device)
        Is_mask = (traveler_statuses==2) 
        Is_travelers = all_travelers_tensor[Is_mask] # Shape: [num_of_s_travelers]
        first_date_idx = 0
        Is_dates = torch.full_like(Is_travelers, fill_value=first_date_idx, device=device)
        Is_tensor = torch.cat([Is_tensor, torch.stack([Is_travelers, Is_dates], dim=1)])

        Ia_tensor = torch.empty((0,2), dtype=torch.long, device=device)
        R_tensor = torch.empty((0,2), dtype=torch.long, device=device)

        Q_tensor = torch.empty((0,2), dtype=torch.long, device=device)
        Qe_tensor = torch.empty((0,2), dtype=torch.long, device=device)
        Qa_tensor = torch.empty((0,2), dtype=torch.long, device=device)
        Qs_tensor = torch.empty((0,2), dtype=torch.long, device=device)

        tested_tensor = torch.empty((0,2), dtype=torch.long, device=device)
        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, R_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor
    

    @staticmethod
    def initialize_mega_agents_status(initial_traveler_statuses: torch.Tensor, 
                                      all_travelers_tensor: torch.Tensor,
                                      device: str):
        traveler_statuses = initial_traveler_statuses.clone()

        E_tensor = torch.empty((0,2), dtype=torch.long, device=device)

        Is_tensor = torch.empty((0,2), dtype=torch.long, device=device)
        Is_mask = (traveler_statuses==2) 
        Is_travelers = all_travelers_tensor[Is_mask] # Shape: [num_of_s_travelers]
        first_date_idx = 0
        Is_dates = torch.full_like(Is_travelers, fill_value=first_date_idx, device=device)
        Is_tensor = torch.cat([Is_tensor, torch.stack([Is_travelers, Is_dates], dim=1)])

        Ia_tensor = torch.empty((0,2), dtype=torch.long, device=device)
        R_tensor = torch.empty((0,2), dtype=torch.long, device=device)

        Q_tensor = torch.empty((0,2), dtype=torch.long, device=device)
        Qe_tensor = torch.empty((0,2), dtype=torch.long, device=device)
        Qa_tensor = torch.empty((0,2), dtype=torch.long, device=device)
        Qs_tensor = torch.empty((0,2), dtype=torch.long, device=device)

        tested_tensor = torch.empty((0,2), dtype=torch.long, device=device)
        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, R_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor