from datetime import datetime
import random
import numpy as np
import cupy as cp
from scipy.sparse import csr_matrix
from cupyx.scipy.sparse import csr_matrix as cupy_csr_matrix
import torch


class FacilityManager:
    def __init__(self, whole_simulation_period_bi, hazard_multiplier:dict, device:str):
        self.device = device
        self.hazard_multiplier = hazard_multiplier
        self.whole_simulation_period_bi = whole_simulation_period_bi
        self.dates = whole_simulation_period_bi.Dates
        self.date_idx_dic = {date:date_idx for date_idx, date in enumerate(self.dates)}
        self.idx_date_dic = {date_idx:date for date_idx, date in enumerate(self.dates)}

        self.all_traveler_id_to_index = {traveler: traveler_idx for traveler_idx, traveler in enumerate(self.whole_simulation_period_bi.AllTravelers)}
        self.index_to_traveler_id = {traveler_idx: traveler for traveler, traveler_idx in self.all_traveler_id_to_index.items()}
        self.facility_names = list(whole_simulation_period_bi.FacilityToIndex.keys())
        self.facility_idx_dic = {facility_name:facility_idx for facility_idx, facility_name in enumerate(self.facility_names)}
        self.num_facilities = len(self.facility_names)

        self.time_span_matrix = self.prepare_time_span_of_time_steps_matrix(self.num_facilities) # Shape: [num_facilities, num_time_steps]
        self.facility_time_spent_matrix = self.prepare_facility_time_spent_matrix() # Shape: [num_facilities, num_dates]
        self.facility_visitor_tensors = self.prepare_visitor_matrices()
    

    def prepare_facility_time_spent_matrix(self):
        facility_time_spent_dic = dict()
        for date, FacilityTimeUse_dic in self.whole_simulation_period_bi.AllDatesFacilityTimeUse.items():
            for facility_name, daily_time_spent in FacilityTimeUse_dic.items():
                if not facility_name in facility_time_spent_dic:
                    facility_time_spent_dic[facility_name] = []
                facility_time_spent_dic[facility_name].append(daily_time_spent)
        facility_time_spent_array = np.array(list(facility_time_spent_dic.values()))
        facility_time_spent_matrix = torch.from_numpy(facility_time_spent_array).to(self.device) # Shape: [num_facilities, num_dates]
        return facility_time_spent_matrix # Shape: [num_facilities, num_dates]


    def get_daily_facility_time_spent_matrix(self, date_idx, num_time_steps):
        daily_facility_time_spent = self.facility_time_spent_matrix[:, date_idx]
        daily_facility_time_spent_matrix = daily_facility_time_spent.unsqueeze(1).repeat(1, num_time_steps) # Shape: [num_facilities, num_time_steps]
        return daily_facility_time_spent_matrix


    def prepare_time_span_of_time_steps_matrix(self, num_facilities):
        time_span_array = np.array(list(self.whole_simulation_period_bi.time_span_of_each_time_step_dic.values()))
        time_span_matrix = torch.from_numpy(time_span_array).unsqueeze(0).repeat(num_facilities, 1).to(self.device) # Shape: [num_facilities, num_time_steps]
        return time_span_matrix


    def prepare_visitor_matrices(self):
        # num_dates = len(self.whole_simulation_period_bi.Dates)
        num_time_steps = 6
        num_travelers = len(self.whole_simulation_period_bi.AllTravelers)
        # num_date_time_steps = num_dates * num_time_steps

        # Precompute mappings
        urbano_agent_to_traveler_indices = {
            urbano_agent: np.array(
                [self.all_traveler_id_to_index[traveler] 
                for traveler in self.whole_simulation_period_bi.urbano_agents_travelers_mapping[urbano_agent]], dtype=np.int32)
                for urbano_agent in self.whole_simulation_period_bi.urbano_agents_travelers_mapping
                }

        # Create a list to hold sparse tensors for each facility
        facility_visitor_tensors = []

        for facility_name in self.facility_names:
            facility_dic = self.whole_simulation_period_bi.facility_time_step_urbano_agent_dic.get(facility_name, {})
            indices_list = []

            # for date_idx, date in enumerate(self.dates):
            #     date_dic = facility_dic.get(date, {})
            for time_step in range(1,7):
                time_step_idx = time_step - 1
                #date_time_step_idx = date_idx * num_time_steps + time_step_idx
                urbano_agents = facility_dic.get(time_step, [])

                traveler_indices_list = [urbano_agent_to_traveler_indices[ua] for ua in urbano_agents]
                if not traveler_indices_list:
                    continue

                # Collect traveler indices for all urbano agents at once
                traveler_indices = np.concatenate(traveler_indices_list)

                if traveler_indices.size > 0:
                    time_step_indices = np.full_like(traveler_indices, time_step_idx, dtype=np.int32)
                    indices = np.stack((traveler_indices, time_step_indices))
                    indices_list.append(indices)

            if indices_list:
                indices = np.concatenate(indices_list, axis=1)
                values = np.ones(indices.shape[1], dtype=np.float32)
                indices_torch = torch.from_numpy(indices)
                values_torch = torch.from_numpy(values)
    
                size = torch.Size([num_travelers, num_time_steps])
                visitor_tensor = torch.sparse_coo_tensor(indices_torch, values_torch, size)
            else:
                visitor_tensor = torch.sparse_coo_tensor(torch.empty((2, 0), dtype=torch.int64),
                                                         torch.empty(0, dtype=torch.float32),
                                                         size=(num_travelers, num_time_steps))

            visitor_tensor = visitor_tensor.to(self.device)
            facility_visitor_tensors.append(visitor_tensor)
        return facility_visitor_tensors
    
    
    def prepare_all_mega_agent_visit_prob_matrices(self,
                                                   ma_manager):
        # # Preprocess stationary distributions into a tensor
        # # all_dates_urbano_agents_visit_probs = [] # Shape: [num_dates, num_urbano_agents, num_facilities, num_time_steps]
        # all_dates_mega_agents_visit_probs = [] # Shape: [num_dates, num_mega_agents, num_facilities, num_time_steps]
        # for date in self.dates:
        #     mega_agent_visit_probs = []
        #     # urbano_agents_visit_probs = []
        #     for mega_agent in all_mega_agents.values():
        #         visit_probs = []
        #         for time_step in range(1, 7):
        #             # Get visit probabilities for the mega agent at this time step
        #             visit_prob_sd = torch.from_numpy(mega_agent.FacilityStationaryDistribution[time_step][0]) # Shape: [num_facilities]
        #             visit_probs.append(visit_prob_sd)
        #         visit_probs = torch.stack(visit_probs, dim=1)  # Shape: [num_facilities, num_time_steps]
        #         mega_agent_visit_probs.append(visit_probs)
                     
        #     #     # Get visit probabilities for the urbano agents at this time step
        #     #     for urbano_agent in mega_agent.UrbanoAgents:
        #     #         urbano_agents_visit_probs.append(visit_probs)

        #     # urbano_agents_visit_probs = torch.stack(urbano_agents_visit_probs)  # Shape: [num_urbano_agents, num_facilities, num_time_steps]
        #     # all_dates_urbano_agents_visit_probs.append(urbano_agents_visit_probs)

        #     mega_agent_visit_probs = torch.stack(mega_agent_visit_probs)  # Shape: [num_mega_agents, num_facilities, num_time_steps]
        #     all_dates_mega_agents_visit_probs.append(mega_agent_visit_probs)
        
        # # all_dates_urbano_agents_visit_probs = torch.stack(all_dates_urbano_agents_visit_probs) #.to(device) # Shape: [num_dates, num_urbano_agents, num_facilities, num_time_steps]
        # all_dates_mega_agents_visit_probs = torch.stack(all_dates_mega_agents_visit_probs) #.to(self.device) # Shape: [num_dates, num_mega_agents, num_facilities, num_time_steps]
        # return all_dates_mega_agents_visit_probs # Shape: [num_dates, num_mega_agents, num_facilities, num_time_steps]

        mega_agent_visit_probs = []
        for MegaAgentName in ma_manager.AllMegaAgentNames:
            visit_probs = []
            for time_step in range(1, 7):
                # Get visit probabilities for the mega agent at this time step
                visit_prob_sd = torch.from_numpy(ma_manager.FacilityStationaryDistribution_mapping[MegaAgentName][time_step][0]) # Shape: [num_facilities]
                visit_probs.append(visit_prob_sd)
            visit_probs = torch.stack(visit_probs, dim=1)  # Shape: [num_facilities, num_time_steps]
            mega_agent_visit_probs.append(visit_probs)
        mega_agent_visit_probs = torch.stack(mega_agent_visit_probs)  # Shape: [num_mega_agents, num_facilities, num_time_steps]
        mega_agent_visit_probs = mega_agent_visit_probs.to(self.device)
        return mega_agent_visit_probs


    def compute_all_facility_hazards(self,
                                     date_idx: int,
                                     traveler_statuses: torch.Tensor,
                                     ma_manager,
                                     mega_agents_visit_probs: torch.Tensor, # Shape: [num_mega_agents, num_facilities, num_time_steps]
                                     parameters):
        num_time_steps = 6
        num_facilities = len(self.facility_names)
        num_travelers = traveler_statuses.size(0)

        # Compute date_time_step_indices for the given date
        time_step_indices = torch.arange(num_time_steps, dtype=torch.int32, device=self.device)
       
        # Collect indices and values for all facilities
        combined_indices_list = []
        combined_values_list = []
        for facility_idx, visitor_tensor in enumerate(self.facility_visitor_tensors):
            indices = visitor_tensor._indices()  # Shape: [2, num_nonzero]
            
            ## Mask for the current date's time steps
            #current_time_step_mask = torch.isin(indices[1, :], time_step_indices)
            #if current_time_step_mask.any():
                # Get traveler indices and time_step indices
                # traveler_indices = indices[0, current_time_step_mask]
                # time_step_indices = indices[1, current_time_step_mask] #- date_idx * num_time_steps  # time_step indices within date ?????????????????why the subtraction
            
            traveler_indices = indices[0]
            time_step_indices = indices[1]
            num_indices = traveler_indices.size(0)

            # Create new indices with facility and time_step dimensions
            new_indices = torch.stack([
                torch.full((num_indices,), facility_idx, dtype=torch.long, device=self.device),  # facility_idx
                traveler_indices,  # traveler_idx
                time_step_indices  # time_step_idx within date
            ], dim=0)  # Shape: [3, num_indices]

            combined_indices_list.append(new_indices)
            ones = torch.ones(num_indices, device=self.device)
            combined_values_list.append(ones)  # All values are 1

        if combined_indices_list:
            # Combine indices and values from all facilities
            combined_indices = torch.cat(combined_indices_list, dim=1)
            combined_values = torch.cat(combined_values_list)
            size = torch.Size([num_facilities, num_travelers, num_time_steps])
            # visitor_facility_tensor: [num_facilities, num_travelers, num_time_steps]
            visitor_facility_tensor = torch.sparse_coo_tensor(combined_indices, combined_values, size, device=self.device)

            # Get indices and values
            indices = visitor_facility_tensor._indices()

            # Extract facility, traveler, and time step indices
            facility_indices = indices[0, :]
            traveler_indices = indices[1, :]
            time_step_indices = indices[2, :]

            # Get traveler statuses for these indices
            traveler_statuses_for_indices = traveler_statuses[traveler_indices]#####################

            # Create masks
            symptomatic_mask_for_indices = (traveler_statuses_for_indices == 2)
            asymptomatic_mask_for_indices = (traveler_statuses_for_indices == 3)

            # Initialize counts
            size_counts = (num_facilities, num_time_steps)
            symptomatic_counts = torch.zeros(size_counts, device=self.device)
            asymptomatic_counts = torch.zeros(size_counts, device=self.device)

             # Process symptomatic visitors
            symptomatic_indices = symptomatic_mask_for_indices.nonzero(as_tuple=False).squeeze()
            if symptomatic_indices.numel() > 0:
                facilities_symptomatic = facility_indices[symptomatic_indices]
                time_steps_symptomatic = time_step_indices[symptomatic_indices]
                indices_symptomatic_2d = torch.stack([facilities_symptomatic, time_steps_symptomatic], dim=0)
                values_symptomatic = torch.ones(indices_symptomatic_2d.size(1), device=self.device)
                symptomatic_counts_sparse = torch.sparse_coo_tensor(indices_symptomatic_2d, values_symptomatic, size=size_counts, device=self.device)
                symptomatic_counts = symptomatic_counts_sparse.to_dense()

            # Process asymptomatic visitors
            asymptomatic_indices = asymptomatic_mask_for_indices.nonzero(as_tuple=False).squeeze()
            if asymptomatic_indices.numel() > 0:
                facilities_asymptomatic = facility_indices[asymptomatic_indices]
                time_steps_asymptomatic = time_step_indices[asymptomatic_indices]
                indices_asymptomatic_2d = torch.stack([facilities_asymptomatic, time_steps_asymptomatic], dim=0)
                values_asymptomatic = torch.ones(indices_asymptomatic_2d.size(1), device=self.device)
                asymptomatic_counts_sparse = torch.sparse_coo_tensor(indices_asymptomatic_2d, values_asymptomatic, size=size_counts, device=self.device)
                asymptomatic_counts = asymptomatic_counts_sparse.to_dense()

            # Predefine constants as tensors on the device
            daily_facility_time_spent_matrix = self.get_daily_facility_time_spent_matrix(date_idx, num_time_steps)# .to(self.device) # Shape: [num_facilities, num_time_steps]
            rate_from_S_to_E = torch.tensor(parameters.infection_duration.rate_from_S_to_E, device=self.device)
            asym_hazard_multiplier = torch.tensor(parameters.asym_hazard_multiplier)

            # Find time spent
            time_spent = daily_facility_time_spent_matrix * self.time_span_matrix # Shape: [num_facilities, num_time_steps]
            
            # Compute hazard contributions per facility per time_step
            total_hazard = 0.0
            for mega_agent_idx, MegaAgentName in enumerate(ma_manager.AllMegaAgentNames):
                # Find the faicitliy vist probability
                visit_prob_across_time_steps_at_date = mega_agents_visit_probs[mega_agent_idx].to(self.device) # Shape: [num_facilities, num_time_steps]
                symptomatic_hazard = symptomatic_counts * time_spent * visit_prob_across_time_steps_at_date * rate_from_S_to_E # Shape: [num_facilities, num_time_steps]
                asymptomatic_hazard = asymptomatic_counts * time_spent * visit_prob_across_time_steps_at_date * rate_from_S_to_E * asym_hazard_multiplier # Shape: [num_facilities, num_time_steps]
                total_hazard += symptomatic_hazard + asymptomatic_hazard  # Shape: [num_facilities, num_time_steps]
            facility_hazards = total_hazard # Shape: [num_facilities, num_time_steps]
            facility_infection_count = symptomatic_counts + asymptomatic_counts
        else:
            # No visitors at this date
            facility_hazards = torch.zeros((num_facilities, num_time_steps), device=self.device)
            facility_infection_count = torch.zeros((num_facilities, num_time_steps), device=self.device)
        return facility_hazards, facility_infection_count # Two output have same shape: [num_facilities, num_time_steps]


    def get_hazard_sum_per_day_for_facility(self, 
                                            new_facility_hazards, 
                                            hazard_sum_past_days=None): # old_facility_hazards: [new_facility_hazards.shape[0], num_of_past_days]
        # Compute sum along dim=1, shape becomes [new_facility_hazards.shape[0], 1]
        new_daily_hazard_sum = new_facility_hazards.sum(dim=1, keepdim=True)

        if hazard_sum_past_days is None:
            hazard_sum_past_days = torch.empty(new_daily_hazard_sum.shape[0], 0, dtype=new_daily_hazard_sum.dtype, requires_grad=False, device=self.device)   
            hazard_sum_past_days = torch.cat([hazard_sum_past_days, new_daily_hazard_sum], dim=1)
        else:
            hazard_sum_past_days = torch.cat([hazard_sum_past_days, new_daily_hazard_sum], dim=1)
        return hazard_sum_past_days
    

    # Used in testing_fixed_amount_in_specific_blocks in megaagent
    @staticmethod
    def get_visitor_ids_in_target_blocks(date,
                                        target_block_indices: list, 
                                        whole_simulation_period_bi,
                                        device: str,
                                        num_time_steps:int=6):
        target_facilities = []
        for f_name in whole_simulation_period_bi.facility_time_step_urbano_agent_dic.keys():
            block_index = f_name[1]
            if block_index in target_block_indices:
                target_facilities.append(f_name)

        target_urbano_agents = set()
        for target_f_name in target_facilities:
            time_step_urbano_agent_dic = whole_simulation_period_bi.facility_time_step_urbano_agent_dic[target_f_name]
            for ts in range(1, num_time_steps+1):
                target_urbano_agents.update(time_step_urbano_agent_dic[ts])

        traveler_set = set()
        for ua in target_urbano_agents:
            traveler_set.update(whole_simulation_period_bi.urbano_agents_travelers_mapping[ua])

        traveler_list = list(traveler_set)
        traveler_list.sort()
        return torch.tensor(traveler_list, device=device)
    

    @staticmethod
    def get_visitor_ids_in_target_facilities(date,
                                            target_facilities: list, 
                                            whole_simulation_period_bi,
                                            device: str,
                                            num_time_steps:int=6):
        target_urbano_agents = set()
        for target_f_name in target_facilities:
            time_step_urbano_agent_dic = whole_simulation_period_bi.facility_time_step_urbano_agent_dic[target_f_name]
            for ts in range(1, num_time_steps+1):
                target_urbano_agents.update(time_step_urbano_agent_dic[ts])

        traveler_set = set()
        for ua in target_urbano_agents:
            traveler_set.update(whole_simulation_period_bi.urbano_agents_travelers_mapping[ua])

        traveler_list = list(traveler_set)
        traveler_list.sort()
        return torch.tensor(traveler_list, device=device)
    

    @staticmethod
    def get_random_facilities_with_specified_population(whole_simulation_period_bi, testing_population_count)->set:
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
        
        f_travelers_mapping_list = list(get_facility_visiting_travelers_mapping(whole_simulation_period_bi).items())
        random.shuffle(f_travelers_mapping_list)

        selected_f_names = set()
        fixed_number_travelers = set()
        for f_name_traveler_set in f_travelers_mapping_list:
            f_name = f_name_traveler_set[0]
            traveler_set = f_name_traveler_set[1]
            traveler_set_len = len(fixed_number_travelers)
            if traveler_set_len <= testing_population_count:
                if traveler_set_len + len(traveler_set) <= testing_population_count:
                    fixed_number_travelers.update(traveler_set)
                    selected_f_names.add(f_name)
                else:
                    fixed_number_travelers.update(traveler_set)
                    selected_f_names.add(f_name)
                    break
        return selected_f_names
