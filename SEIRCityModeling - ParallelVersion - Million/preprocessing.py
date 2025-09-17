import itertools
import multiprocessing
from typing import List, Dict, Any
from datetime import datetime, timedelta
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import pandas as pd
import os
import pickle

from FacilityTimeWorkflow import get_baseline_time_and_mobility_change, convert_dfs_to_dict
from StationaryDistributionWorkflow import (create_tm_sd_for_all_homeblock_travelertype_pair, 
                                            compute_stationary_distribution, 
                                            create_transition_tensor,
                                            create_tm_sd_for_exist_homeblock_travelertype_pair)
from FacilityPatronageWorkflow import (reoranize_agent_trip_records, 
                                       map_agent_to_traveler_and_traveler_to_agent, 
                                       create_facility_visit_urbano_agent_record_parallel_computing, 
                                       create_facility_visit_urbano_agent_record)

class SimulationPeriodBasicInfo:
    """
    Contain info that does not change as time passes. 
    Such as facility visited record, traveler's trips.
    """
    def __init__(self, 
                 dates: List[datetime],
                 facility_time_step_urbano_agent_dic:dict,
                 urbano_agent_time_step_facility_dic:dict,

                 urbano_agents_travelers_mapping: dict,
                 traveler_urbano_agent_mapping: dict,
                 baseline_time_use_dict: dict,
                 county_mobility_changes_dict: dict, 
                 stationary_distributions: dict,
                 transition_matrices:dict,
                 facility_to_index : dict):
        self.Dates = dates
        # TODO: if time span in each time step is not the same, adjust this dic
        self.time_span_of_each_time_step_dic = {ts: 1/6 for ts in range(1,7)} 

        # format: {(facility_name, visit_time_step): {time_step: [(home_block, ua_id, ua_type)]}}
        self.facility_time_step_urbano_agent_dic = facility_time_step_urbano_agent_dic
        # format: {(home_block, ua_id, ua_type): set((facility_name, visit_time_step))}
        self.urbano_agent_time_step_facility_dic = urbano_agent_time_step_facility_dic

        # format: {(home_block, ua_id, ua_type):{traveler id}}
        self.urbano_agents_travelers_mapping = urbano_agents_travelers_mapping
        # format: {traveler_id: ((home_block, ua_id, ua_type))}
        self.traveler_urbano_agent_mapping = traveler_urbano_agent_mapping
        # format: {((home_block, ua_type)): [(home_block, ua_id, ua_type)]}
        self.mega_agent_Urbano_mapping = SimulationPeriodBasicInfo.get_MegaAgent_Urbano_mapping(list(urbano_agents_travelers_mapping.keys()))
        # the dict is in the format of: {(home_block, agent_id, agent_type): [travelers' IDs]}
        (self.MegaAgent_Travelers, self.AllTravelers, 
         self.UrbanoAgentsIndicesMapping, self.IndicesUrbanoAgentsMapping) = SimulationPeriodBasicInfo.get_travelers_in_MegaAgents(urbano_agents_travelers_mapping,
                                                                                                                                   list(self.mega_agent_Urbano_mapping))

        # self.AllMegaAgentsNames = all_HomeBlock_TravelerType_pairs
        # all the unique pairs of activity_type and home_block, and its corresponding
        # index, eg:("other",16): 43
        # some facilities may not ever be visited.
        self.FacilityToIndex = facility_to_index
        self.IndexToFacilityObject = {}
        self.AllFacilityNames = list(self.FacilityToIndex.keys())
        # the below two dict are for retrieving facility visit probability. 
        # should be used paired with all_facilities
        self.StationaryDistributions = stationary_distributions
        self.TransitionMatrices = transition_matrices
        # the dict is in the format of: {date: {facilityname: time_use}}
        self.AllDatesFacilityTimeUse = SimulationPeriodBasicInfo.get_facility_time_use_for_all_dates(dates, 
                                                                                                    self.AllFacilityNames, 
                                                                                                    baseline_time_use_dict, 
                                                                                                    county_mobility_changes_dict)

        # date_urbano_agent_timeStep_FacilityTypeVisitCount_dic format: {date: {(home_block, ua_id, ua_type): {facility_type: {time_step: visit_count}}}}
        # date_urbano_agent_timeStep_AllFacilityVisitCount_dic format: {date: {(home_block, ua_id, ua_type): {time_step: all_visited_facility_count}}}
        self.urbano_agent_timeStep_FacilityTypeVisitCount_dic, self.urbano_agent_timeStep_AllFacilityVisitCount_dic = self.get_urbano_agent_facilityVisitCount(urbano_agents_travelers_mapping)


    @staticmethod
    def get_facility_time_use_for_all_dates(dates: List[datetime], 
                                            allFacilityNames, 
                                            baselineTimeUse_dict:dict, 
                                            countyMobilityChanges_dict:dict) -> dict:
        time_use_dict = {}
        for d in dates:
            time_use_dict[d] = {}
            for facilityName in allFacilityNames:
                activity = facilityName[0]
                if_weekday = d.weekday() < 5
                activity_time_use_dict = None
                if if_weekday:
                    activity_time_use_dict = baselineTimeUse_dict["Avg prcntg/day, civilian pop, Weekdays"]
                else:
                    activity_time_use_dict = baselineTimeUse_dict["Avg prcntg/day, civilian pop, Weekends and holidays"]
                
                base_line_time = activity_time_use_dict[activity]
                time_change_percentage = countyMobilityChanges_dict[d][activity]
                
                time_use_dict[d][facilityName] = base_line_time * (1 + time_change_percentage/100)
        return time_use_dict


    @staticmethod
    def get_travelers_in_MegaAgents(urbano_agents_travelers_mapping: dict, 
                                    all_HomeBlock_TravelerType_pairs: List[tuple]) -> dict:
        """
        groups_travelers_mapping is in the format of 
        {(home_block, agent_id, agent_type): [travelers' IDs]}. Convert the format into
        {(home_block, agent_type): [travelers' IDs]}
        """
        homeblock_travelertype_travelers = {}
        all_travelers = set()
        urbano_agents_indices_mapping = dict()
        indices_urbano_agents_mapping = dict()
        for pair in all_HomeBlock_TravelerType_pairs:
            homeblock_travelertype_travelers[pair] = set()

        urbano_agent_iter = 0
        for urbano_agent, travelers in urbano_agents_travelers_mapping.items():
            # group_info is in the format of: (home_block, agent_id, agent_type)
            home_block = urbano_agent[0]
            agent_type = urbano_agent[2]
            mega_agent_name = (home_block, agent_type)
            homeblock_travelertype_travelers[mega_agent_name].update(travelers)
            all_travelers.update(travelers)
            urbano_agents_indices_mapping[urbano_agent] = urbano_agent_iter
            indices_urbano_agents_mapping[urbano_agent_iter] = urbano_agent
            urbano_agent_iter += 1
        return homeblock_travelertype_travelers, all_travelers, urbano_agents_indices_mapping, indices_urbano_agents_mapping

    
    @staticmethod
    def get_MegaAgent_Urbano_mapping(urbano_agent_list):
        MegaAgent_Urbano_map = dict()
        for (home_block, ua_id, ua_type) in urbano_agent_list:
            if (home_block, ua_type) not in MegaAgent_Urbano_map:
                MegaAgent_Urbano_map[(home_block, ua_type)] = set()
            MegaAgent_Urbano_map[(home_block, ua_type)].add(((home_block, ua_id, ua_type)))
        return MegaAgent_Urbano_map


    def get_urbano_agent_facilityVisitCount(self, urbano_agents_travelers_mapping) -> None:
            urbano_agent_timeStep_FacilityTypeVisitCount_dic = dict()
            urbano_agent_timeStep_AllFacilityVisitCount_dic = dict()

            # for date in dates:
            #     date_urbano_agent_timeStep_FacilityTypeVisitCount_dic[date] = dict()
            #     date_urbano_agent_timeStep_AllFacilityVisitCount_dic[date] = dict()

            for urbano_agent, residents in urbano_agents_travelers_mapping.items():
                if urbano_agent not in urbano_agent_timeStep_FacilityTypeVisitCount_dic:
                    urbano_agent_timeStep_FacilityTypeVisitCount_dic[urbano_agent] = dict()
                if urbano_agent not in urbano_agent_timeStep_AllFacilityVisitCount_dic:
                    urbano_agent_timeStep_AllFacilityVisitCount_dic[urbano_agent] = dict()

                visit_facilities = self.urbano_agent_time_step_facility_dic[urbano_agent]
                for facility_name, visit_time_step in visit_facilities:
                    facility_type = facility_name[0]
                    if facility_type not in urbano_agent_timeStep_FacilityTypeVisitCount_dic[urbano_agent]:
                        urbano_agent_timeStep_FacilityTypeVisitCount_dic[urbano_agent][facility_type] = dict()
                    if visit_time_step not in urbano_agent_timeStep_FacilityTypeVisitCount_dic[urbano_agent][facility_type]:
                        urbano_agent_timeStep_FacilityTypeVisitCount_dic[urbano_agent][facility_type][visit_time_step] = 0
                    urbano_agent_timeStep_FacilityTypeVisitCount_dic[urbano_agent][facility_type][visit_time_step] += 1                        
                        
                    if visit_time_step not in urbano_agent_timeStep_AllFacilityVisitCount_dic[urbano_agent]:
                        urbano_agent_timeStep_AllFacilityVisitCount_dic[urbano_agent][visit_time_step] = 0
                    urbano_agent_timeStep_AllFacilityVisitCount_dic[urbano_agent][visit_time_step] += 1
                
            return urbano_agent_timeStep_FacilityTypeVisitCount_dic, urbano_agent_timeStep_AllFacilityVisitCount_dic


GRANULARITY = {"Tract":4, "CBG":3, "Block":1}

class TimeUseDataCreator:
    """
    Create time_use_baseline_dict and county_mobility_changes_dict.
    """
    @staticmethod
    def create(facility_time_use_file: str,
               mobility_change_file: str,
               county: str):
        (time_use_baseline_df, 
         county_mobility_changes_df) = get_baseline_time_and_mobility_change(facility_time_use_file,
                                                                             mobility_change_file,
                                                                             county=county)
        (time_use_baseline_dict, 
         county_mobility_changes_dict) = convert_dfs_to_dict(time_use_baseline_df, 
                                                             county_mobility_changes_df)
        return time_use_baseline_dict, county_mobility_changes_dict

class StationaryDistributionCreator:
    """
    Create facility_to_index and stationary_distributions of visiting facilities.
    stationary_distributions should be updated on daily basis.
    """
    @staticmethod
    def create(urbano_trip_volumn_file: str, granularity=GRANULARITY['Tract']):
        """
        Create stationary distribution of one day.
        """
        # (stationary_distributions, 
        #  facility_to_index, 
        #  ori_block_id_to_index, 
        #  transition_tensors,
        #  f_dfs) = create_tm_sd_for_all_homeblock_travelertype_pair(urbano_trip_volumn_file, granularity=granularity)
        (stationary_distributions, 
         facility_to_index, 
         ori_block_id_to_index) = create_tm_sd_for_all_homeblock_travelertype_pair(urbano_trip_volumn_file, granularity=granularity)
        return stationary_distributions, facility_to_index, ori_block_id_to_index #, transition_tensors, f_dfs
    
    @staticmethod
    def create0(urbano_trip_volumn_file: str,
               max_processor_num: int=16):
        """
        Create stationary distribution of one day.
        """
        urbano_trip_df = pd.read_csv(urbano_trip_volumn_file, header=None)
        new_header = ['TravelerAgentID','TravelerType', 'TravelerHomeBlock', 'TimeOfDay', 'TripOrder', 
                'FromActivity', 'ToActivity', 'OriginBlockID', 'DestBlockID', 'AsPopulation']
        urbano_trip_df.columns = new_header

        # Ensure AsPopulation is of integer type
        urbano_trip_df['AsPopulation'] = urbano_trip_df['AsPopulation'].astype(int)
        # Remove rows where AsPopulation is 0
        urbano_trip_df = urbano_trip_df[urbano_trip_df['AsPopulation'] != 0]
        # Duplicate each row by AsPopulation value
        urbano_trip_df = urbano_trip_df.loc[urbano_trip_df.index.repeat(urbano_trip_df['AsPopulation'])].reset_index(drop=True).drop(columns=['AsPopulation'])
        urbano_trip_df = urbano_trip_df.groupby(['TravelerHomeBlock','TravelerType', 'TimeOfDay', 'FromActivity', 'OriginBlockID', 'ToActivity', 'DestBlockID']).size().reset_index(name='Count')
        # Group the dataframe by 'TravelerHomeBlock' and 'TravelerType'
        groups = list(urbano_trip_df.groupby(['TravelerHomeBlock', 'TravelerType']))

        # Get TotalBlocks_count
        block_set = set()
        block_set.update(urbano_trip_df['TravelerHomeBlock'])
        block_set.update(urbano_trip_df['OriginBlockID'])
        block_set.update(urbano_trip_df['DestBlockID'])

        # Basic parameters of the city and facilities
        Urbano_FacilityTypes = ['home', 'meal', 'other', 'school', 'shoperr', 'socialrec', 'work']
        Facilities = list(product(Urbano_FacilityTypes, block_set))
        size = len(Facilities)
        facility_to_index = {facility: i for i, facility in enumerate(Facilities)} 
        time_steps = [i for i in range(1,7)]

        # stationary_distributions = dict()
        # with ProcessPoolExecutor(max_workers=max_processor_num) as executor:
        #     futures = [executor.submit(StationaryDistributionCreator.process_group, i, groups, time_steps, size, facility_to_index) for i in range(len(groups))]
        #     results = [future.result() for future in futures]
        #     stationary_distributions = dict(results)

        # Create a manager and a shared dictionary
        manager = multiprocessing.Manager()
        stationary_distributions = manager.dict()
        processes = []
        for i in range(len(groups)):
            p = multiprocessing.Process(target=StationaryDistributionCreator.process_group,
                                        args=(i, groups, time_steps, size, facility_to_index, stationary_distributions))
            processes.append(p)
            p.start()

        # Wait for remaining processes to finish
        for p in processes:
            p.join()

        # Convert managed dict to regular dict
        stationary_distributions = dict(stationary_distributions)
        return stationary_distributions, facility_to_index

    @staticmethod
    def process_group(i, groups, time_steps, size, facility_to_index, stationary_distributions):
        (home_block, traveler_type), df = groups[i]
        results = {}
        for time_step in time_steps:
            filtered_df = df[df['TimeOfDay'] == time_step]
            if filtered_df.empty:
                continue  # Skip if there's no data for this time_step
            # Create a transition tensor initialized with zeros
            transition_tensor = create_transition_tensor(size)
            # Update the tensor with counts from filtered_df
            for _, trip in filtered_df.iterrows():
                from_index = facility_to_index[(trip['FromActivity'], trip['OriginBlockID'])]
                to_index = facility_to_index[(trip['ToActivity'], trip['DestBlockID'])]
                count = trip['Count']
                transition_tensor[from_index, to_index] += count
            # Move tensor to GPU and normalize
            transition_tensor = transition_tensor.cuda()
            transition_tensor = transition_tensor / transition_tensor.sum(dim=1, keepdim=True)
            # Compute stationary distribution
            stationary_distribution = compute_stationary_distribution(transition_tensor, iteration=50)
            stationary_distribution = stationary_distribution.cpu().detach().numpy()
            results[time_step] = stationary_distribution
        # Store the result in the shared dictionary
        stationary_distributions[(home_block, traveler_type)] = results

class TripDataCreator:
    """
    Create urbano_agents_travelers_mapping, traveler_urbano_agent_mapping, 
    facility_date_time_step_urbano_agent_dic and urbano_agent_date_time_step_facility_dic.
    """
    @staticmethod
    def create(#start_date_string: str, 
               #simulation_date_count: int,
               urbano_trip_volumn_file: str, 
               all_facilities: List[tuple], 
               granularity=GRANULARITY['Tract']
               #max_processor_num: int=16
               ):
        # if simulation_date_count != len(urbano_trip_volumn_files):
        #     raise ValueError("number of days should be equal to number of urbano_trip_volumn_file")

        # Prepare arguments for the executor
        # args = list(zip(urbano_trip_volumn_files, itertools.repeat(all_facilities), itertools.repeat(granularity)))
        # with ProcessPoolExecutor(max_workers=max_processor_num) as executor:
        #     results = list(executor.map(TripDataCreator.process_file, args))       

        # start_date_time = datetime.strptime(start_date_string, '%Y-%m-%d')
        # dates = [start_date_time + timedelta(i) for i in range(simulation_date_count)]
        
        # facility_date_time_step_urbano_agent_dic = {}
        # urbano_agent_date_time_step_facility_dic = {}
        # for i in range(len(results)):
        #     dictionary = results[i]
        #     # date = dates[i]
        #     facility_time_step_urbano_agent_dic = dictionary['facility_time_step_urbano_agent_dic']
        #     for facility_name, time_step_urbano_agent_dic in facility_time_step_urbano_agent_dic.items():
        #         if facility_name not in facility_date_time_step_urbano_agent_dic:
        #             facility_date_time_step_urbano_agent_dic[facility_name] = dict()
        #         facility_date_time_step_urbano_agent_dic[facility_name][date] = time_step_urbano_agent_dic
            
        #     urbano_agent_time_step_facility_dic = dictionary['urbano_agent_time_step_facility_dic']
        #     for urbano_agent, time_step_facilities in urbano_agent_time_step_facility_dic.items():
        #         if urbano_agent not in urbano_agent_date_time_step_facility_dic:
        #             urbano_agent_date_time_step_facility_dic[urbano_agent] = dict()
        #         urbano_agent_date_time_step_facility_dic[urbano_agent][date] = time_step_facilities

        # agents_population_mapping = results[-1]['agents_population_mapping']
        # (urbano_agents_travelers_mapping, 
        #  traveler_urbano_agent_mapping, _) = map_agent_to_traveler_and_traveler_to_agent(agents_population_mapping)
        # return (urbano_agents_travelers_mapping, 
        #         traveler_urbano_agent_mapping, 
        #         facility_date_time_step_urbano_agent_dic, 
        #         urbano_agent_date_time_step_facility_dic)


        agents_trips_record, agents_population_mapping = reoranize_agent_trip_records(urbano_trip_volumn_file, granularity=granularity)
        # Create facility visit records using parallel computing
        facility_time_step_urbano_agent_dic, urbano_agent_time_step_facility_dic = create_facility_visit_urbano_agent_record(agents_trips_record, all_facilities)
          
        (urbano_agents_travelers_mapping, 
         traveler_urbano_agent_mapping, _) = map_agent_to_traveler_and_traveler_to_agent(agents_population_mapping)
        return (urbano_agents_travelers_mapping, 
                traveler_urbano_agent_mapping, 
                facility_time_step_urbano_agent_dic, 
                urbano_agent_time_step_facility_dic)


    @staticmethod
    def process_file(args):
        (urbano_trip_volumn_file, all_facilities, granularity) = args
        # Reorganize agent trip records
        agents_trips_record, agents_population_mapping = reoranize_agent_trip_records(urbano_trip_volumn_file, granularity=granularity)
        # Create facility visit records using parallel computing
        facility_time_step_urbano_agent_dic, urbano_agent_time_step_facility_dic = create_facility_visit_urbano_agent_record(agents_trips_record, all_facilities)
        return {
            'agents_trips_record': agents_trips_record,
            'agents_population_mapping': agents_population_mapping,
            'facility_time_step_urbano_agent_dic': facility_time_step_urbano_agent_dic,
            'urbano_agent_time_step_facility_dic': urbano_agent_time_step_facility_dic}

