import numpy as np
import pandas as pd
from itertools import product
from collections import defaultdict
from datetime import datetime
from typing import List, Dict, Optional, Union
import concurrent.futures

# This code is to find visitors corresponding to each facility, and performs the following steps: 
# 1.Loads trip information into a DataFrame from an Excel file.
# 2.Defines city and facility parameters.
# 3.Identifies unique agents based on combinations of TravelerHomeBlock and TravelerAgentID.\
# 4.Records each agent's trips and the number of travelers they represent.
# 5.Assigns a unique ID to individual travelers represented by each agent.
# 6.Initializes and populates records of facilities visited by each agent.
# 7.Converts agent-based facility visit records to individual traveler-based records, aggregating all traveler IDs visiting each facility.



def getTotalPopulation(date_facility_visit_travelers_dict):
    ts = set()
    first_date = list(date_facility_visit_travelers_dict.keys())[0]
    for f, visitors in date_facility_visit_travelers_dict[first_date].items():
        ts.update(visitors)
    return ts

GRANULARITY = {"Tract":4, "CBG":3, "Block":1}

def from_block_to_cbg(column_name:str, urbano_trip_df, granularity=GRANULARITY["Tract"]):
        # Ensure column_name is of string type
        urbano_trip_df[column_name] = urbano_trip_df[column_name].astype(str)
        # Remove last three char, the meaning of the number is from block to census block group
        if granularity != GRANULARITY["Block"]:
            urbano_trip_df[column_name] = urbano_trip_df[column_name].str[:-granularity]##########################################
        # Ensure column_name is of int type
        urbano_trip_df[column_name] = urbano_trip_df[column_name].astype("int64")
        return urbano_trip_df

def reoranize_agent_trip_records(urbano_trip_volumn_file, granularity=GRANULARITY["Tract"]):
    # Load the data into a pandas DataFrame
    #urbano_trip_df = pd.read_excel(urbano_trip_file, sheet_name='TripInformation')
    #############################modified for csv###########################################
    urbano_trip_df = pd.read_csv(urbano_trip_volumn_file, header=None)
    new_header = ['TravelerAgentID','TravelerType', 'TravelerHomeBlock', 'TimeOfDay', 'TripOrder', 
              'FromActivity', 'ToActivity', 'OriginBlockID', 'DestBlockID', 'AsPopulation']
    urbano_trip_df.columns = new_header
    #######################################################################################

    # Ensure AsPopulation is of integer type
    urbano_trip_df['AsPopulation'] = urbano_trip_df['AsPopulation'].astype(int)
    # Remove rows where AsPopulation is 0
    urbano_trip_df = urbano_trip_df[urbano_trip_df['AsPopulation'] != 0]

    # aggregate blocks to cbg
    urbano_trip_df = from_block_to_cbg("TravelerHomeBlock", urbano_trip_df, granularity)
    urbano_trip_df = from_block_to_cbg("OriginBlockID", urbano_trip_df, granularity)
    urbano_trip_df = from_block_to_cbg("DestBlockID", urbano_trip_df, granularity)

    # Get TotalBlocks_count
    block_id_set = set()
    block_id_set.update(urbano_trip_df['TravelerHomeBlock'])
    block_id_set.update(urbano_trip_df['OriginBlockID'])
    block_id_set.update(urbano_trip_df['DestBlockID'])

    # Indexing and Substituting Large Values
    # Step 1: Identify unique values and create a mapping
    ori_block_id_to_index = {ori_block_id: index for index, ori_block_id in enumerate(block_id_set)}
    # Step 2: Replace values with indices
    urbano_trip_df['TravelerHomeBlock'] = urbano_trip_df['TravelerHomeBlock'].map(ori_block_id_to_index)
    urbano_trip_df['OriginBlockID'] = urbano_trip_df['OriginBlockID'].map(ori_block_id_to_index)
    urbano_trip_df['DestBlockID'] = urbano_trip_df['DestBlockID'].map(ori_block_id_to_index)

    #############################################slow version#######################################
    # # Unique pairs of TravelerHomeBlock and TravelerID and TravelerType
    # # Each pair indicates a unique agent
    # # Note that one agent might represent a group of travelers with the exactly same schedules
    # unique_pairs = urbano_trip_df[['TravelerHomeBlock', 'TravelerAgentID', 'TravelerType']].drop_duplicates()

    # # Initialize dictionaries for storing trips and population sizes by agent, and travelers' IDs by agent
    # urbano_agents_trips_record = {} # format => Traveler Agent ID: dataframe of trips
    # agents_population_mapping = {} # format => Traveler Agent ID: agent population

    # for _, row in unique_pairs.iterrows():
    #     home_block = row["TravelerHomeBlock"]
    #     agent_id = row["TravelerAgentID"]
    #     agent_type = row['TravelerType']
    #     agent_df = urbano_trip_df[(urbano_trip_df['TravelerAgentID'] == agent_id)&
    #                               (urbano_trip_df['TravelerHomeBlock'] == home_block)&
    #                               (urbano_trip_df['TravelerType'] == agent_type)]

    #     agent_homeblock_id_type = (home_block, agent_id, agent_type)
    #     urbano_agents_trips_record[agent_homeblock_id_type] = agent_df  
    #     agents_population_mapping[agent_homeblock_id_type] = agent_df.iloc[0]["AsPopulation"]
    ################################################################################################
    
    # Initialize dictionaries for storing trips and population sizes by agent, and travelers' IDs by agent
    urbano_agents_trips_record = {} # format => Traveler Agent ID: dataframe of trips
    agents_population_mapping = {} # format => Traveler Agent ID: agent population

    # Group by the relevant columns
    grouped = urbano_trip_df.groupby(['TravelerHomeBlock', 'TravelerAgentID', 'TravelerType'])

    # Process each group
    for (home_block, agent_id, agent_type), agent_df in grouped:
        agent_homeblock_id_type = (home_block, agent_id, agent_type)
        urbano_agents_trips_record[agent_homeblock_id_type] = agent_df  
        agents_population_mapping[agent_homeblock_id_type] = agent_df.iloc[0]["AsPopulation"]
    return urbano_agents_trips_record, agents_population_mapping


def map_agent_to_traveler_and_traveler_to_agent(agents_population_mapping: dict):
    # Initialize a dictionary for tracking each agent's travelers' IDs
    # Meanwhile, create mapping between individual traveler and its belonging agent
    agents_travelers_mapping = {} # format => Agent ID: [travelers' id]
    traveler_agent_mapping = {} # format => Trvaler's ID: Agent ID
    id_iter = 0 # Unique ID counter for individual travelers
    
    for agent_info, population in agents_population_mapping.items():
        traveler_ids = set()
        # Assign unique IDs to travelers represented by this agent
        for _ in range(population):
            traveler_id = id_iter
            traveler_ids.add(traveler_id)
            traveler_agent_mapping[traveler_id] = agent_info

            id_iter += 1
        agents_travelers_mapping[agent_info] = traveler_ids

    total_population = id_iter
    return agents_travelers_mapping, traveler_agent_mapping, total_population


def create_facility_visit_urbano_agent_record(urbano_agents_trips_record: dict,
                                              all_facilities: List[tuple]):
    """
    A dictionary to contain visiting records for each facility by date.
    The dictionary is in the format of: {date:{facilities:[travelers]}}
    """ 
    # Initialize a dictionary to store facilities and the agents who visited them
    facility_time_step_urbano_agent_dic = {facility: 
                                            {time_step: set() for time_step in range(1, 7)} 
                                            for facility in all_facilities
                                          }
    
    # Iterate through each agent's trip records to populate the facility visitation records
    for agent_info, trip_df in urbano_agents_trips_record.items():  
        AgentHomeBlock,AgentID,AgentType = agent_info[0], agent_info[1], agent_info[2]
        trip_df = adjust_urbano_agent_trip_record(trip_df, AgentHomeBlock, AgentID, AgentType)
        
        ###################################slow version######################################
        # for time_step in range(1,7):
        #     time_step_trips_df = trips_df[trips_df['TimeOfDay']==time_step]

        #     # Iterate through the trips DataFrame for this agent
        #     for _, trip_row in time_step_trips_df.iterrows():
        #         # Identify facilities involved in each trip (both departure and arrival)
        #         # from_facility = (trip_row['FromActivity'], trip_row['OriginBlockID'])
        #         to_facility = (trip_row['ToActivity'], trip_row['DestBlockID'])

        #         # Update facility visit records with this agent's ID
        #         # facility_visit_agent_record[from_facility][time_step].add(agent_info)
        #         facility_time_step_urbano_agent_dic[to_facility][time_step].add(agent_info)
        #####################################################################################
        
        # Create a 'to_facility' column
        trip_df['to_facility'] = list(zip(trip_df['ToActivity'], trip_df['DestBlockID']))
        # Get unique pairs of 'to_facility' and 'TimeOfDay'
        unique_facility_time_steps = trip_df[['to_facility', 'TimeOfDay']].drop_duplicates()
        
        # Efficiently update the visitation records
        for to_facility, time_step in unique_facility_time_steps.itertuples(index=False):
            facility_time_step_urbano_agent_dic[to_facility][time_step].add(agent_info)

    # Map facilities to urbano_agent
    urbano_agent_time_step_facility_dic = dict()

    for facility, timeStep_agents_dict in facility_time_step_urbano_agent_dic.items():
        for time_step, agents in timeStep_agents_dict.items():
            # urbano_agent is (home_block, ua_id, ua_type)
            for urbano_agent in agents:
                if urbano_agent not in urbano_agent_time_step_facility_dic:
                    urbano_agent_time_step_facility_dic[urbano_agent] = set()
                urbano_agent_time_step_facility_dic[urbano_agent].add((facility, time_step))
    return facility_time_step_urbano_agent_dic, urbano_agent_time_step_facility_dic


def create_facility_visit_urbano_agent_record_parallel_computing(urbano_agents_trips_record: dict,
                                                                 all_facilities: List[tuple],
                                                                 max_processor_num: int=4):
    """
    A dictionary to contain visiting records for each facility by date.
    The dictionary is in the format of: {date:{facilities:[travelers]}}
    """    
    # Iterate through each agent's trip records to populate the facility visitation records
    # Convert the dictionary items to a list to be compatible with executor.map
    items = list(urbano_agents_trips_record.items())

    # Using ProcessPoolExecutor to parallelize processing
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_processor_num) as executor:
        results = dict(executor.map(supplement_agent_trips_one_by_one, items))
    # Wait for all tasks to complete (implicit in map)

    # recreate the dictionary with processed data
    items = list(results.items())

    # Using ProcessPoolExecutor to parallelize processing
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_processor_num) as executor:
        results = list(executor.map(get_facility_visit_agent_record, items))

    # Initialize a dictionary to store facilities and the agents who visited them
    facility_time_step_urbano_agent_dic = {facility: 
                                            {time_step: set() for time_step in range(1, 7)}
                                            for facility in all_facilities
                                          }
    # Iterate through the list of dictionaries and merge the lists
    for dictionary in results:
        for facility, time_step_agents in dictionary.items():
            for time_step, agents in time_step_agents.items():
                facility_time_step_urbano_agent_dic[facility][time_step].update(agents) # Merge lists for the same keys

    # Map facilities to urbano_agent
    urbano_agent_time_step_facility_dic = dict()

    for facility, timeStep_agents_dict in facility_time_step_urbano_agent_dic.items():
        for time_step, agents in timeStep_agents_dict.items():
            # urbano_agent is (home_block, ua_id, ua_type)
            for urbano_agent in agents:
                if urbano_agent not in urbano_agent_time_step_facility_dic:
                    urbano_agent_time_step_facility_dic[urbano_agent] = set()
                urbano_agent_time_step_facility_dic[urbano_agent].add((facility, time_step))
    return facility_time_step_urbano_agent_dic, urbano_agent_time_step_facility_dic


def adjust_urbano_agent_trip_record(trip_df, AgentHomeBlock, AgentID, AgentType):
    # Ensure trip_df is sorted by TimeOfDay and TripOrder
    trip_df = trip_df.sort_values(['TimeOfDay', 'TripOrder']).reset_index(drop=True)

    # Function to get the last facility visited before a given time step
    def get_last_facility(trip_df, time_step, default_activity='home', default_block=AgentHomeBlock):
        prev_trips = trip_df[trip_df['TimeOfDay'] < time_step]
        if prev_trips.empty:
            return default_activity, default_block
        else:
            last_trip = prev_trips.iloc[-1]
            return last_trip['ToActivity'], last_trip['DestBlockID']

    # Collect new rows to be added
    new_rows = []

    for current_time_step in range(1, 7):
        # Check if there are trips at the current time step
        if not (trip_df['TimeOfDay'] == current_time_step).any():
            # Initialize row_dict with default values
            row_dict = {
                'TravelerAgentID': AgentID,
                'TravelerType': AgentType,
                'TravelerHomeBlock': AgentHomeBlock,
                'TimeOfDay': current_time_step,
                'TripOrder': 1,
                'FromActivity': 'home',
                'ToActivity': 'home',
                'OriginBlockID': AgentHomeBlock,
                'DestBlockID': AgentHomeBlock,
                'AsPopulation': trip_df['AsPopulation'].iloc[0] if not trip_df.empty else None
            }

            if current_time_step == 1:
                # First time step, stay at home
                pass  # Defaults are already set
            elif current_time_step in range(2, 6):
                # Time steps 2-5, continue from last facility
                last_activity, last_block = get_last_facility(trip_df, current_time_step)
                row_dict.update({
                    'FromActivity': last_activity,
                    'ToActivity': last_activity,
                    'OriginBlockID': last_block,
                    'DestBlockID': last_block
                })
            elif current_time_step == 6:
                # Last time step, return home if not already there
                last_activity, last_block = get_last_facility(trip_df, current_time_step)
                if last_activity != 'home':
                    row_dict.update({
                        'FromActivity': last_activity,
                        'OriginBlockID': last_block,
                        'ToActivity': 'home',
                        'DestBlockID': AgentHomeBlock
                    })
                # Else, stay at home (defaults are set)
            new_rows.append(row_dict)

    # Append new rows if any
    if new_rows:
        trip_df = pd.concat([trip_df, pd.DataFrame(new_rows)], ignore_index=True)

    # Sort the DataFrame
    trip_df = trip_df.sort_values(['TimeOfDay', 'TripOrder']).reset_index(drop=True)
    return trip_df


def supplement_agent_trips_one_by_one(agent_trips_tuple):
    """
    This function is created for parallel computing. It supplements the trips of one agent to 
    make every time step will have at least one trip happens.
    """
    agent_info, trip_df = agent_trips_tuple[0], agent_trips_tuple[1]
    AgentHomeBlock,AgentID,AgentType = agent_info[0], agent_info[1], agent_info[2]
    trip_df = adjust_urbano_agent_trip_record(trip_df, AgentHomeBlock, AgentID, AgentType)
    return (agent_info, trip_df)


def get_facility_visit_agent_record(agent_trips_tuple):
    agent_info, trip_df = agent_trips_tuple[0], agent_trips_tuple[1]
    facility_time_step_urbano_agent_dic = dict()

    ########################slow version#################################
    # for time_step in range(1,7):
    #     time_step_trips_df = trip_df[trip_df['TimeOfDay']==time_step]

    #     # Iterate through the trips DataFrame for this agent
    #     for _, trip_row in time_step_trips_df.iterrows():
    #         # Identify facilities involved in each trip (both departure and arrival)
    #         # from_facility = (trip_row['FromActivity'], trip_row['OriginBlockID'])
    #         to_facility = (trip_row['ToActivity'], trip_row['DestBlockID'])

    #         # Update facility visit records with this agent's ID
    #         # facility_visit_agent_record[from_facility][time_step].add(agent_info)
    #         if to_facility not in facility_time_step_urbano_agent_dic:
    #             facility_time_step_urbano_agent_dic[to_facility] = dict()
    #         if time_step not in facility_time_step_urbano_agent_dic[to_facility]:
    #             facility_time_step_urbano_agent_dic[to_facility][time_step] = set()
    #         facility_time_step_urbano_agent_dic[to_facility][time_step].add(agent_info)
    #####################################################################

    # Create a 'to_facility' column
    trip_df['to_facility'] = list(zip(trip_df['ToActivity'], trip_df['DestBlockID']))
    # Get unique pairs of 'to_facility' and 'TimeOfDay'
    unique_facility_time_steps = trip_df[['to_facility', 'TimeOfDay']].drop_duplicates()
    
    # Efficiently update the visitation records
    for to_facility, time_step in unique_facility_time_steps.itertuples(index=False):
        if to_facility not in facility_time_step_urbano_agent_dic:
            facility_time_step_urbano_agent_dic[to_facility] = dict()
        if time_step not in facility_time_step_urbano_agent_dic[to_facility]:
            facility_time_step_urbano_agent_dic[to_facility][time_step] = set()
        facility_time_step_urbano_agent_dic[to_facility][time_step].add(agent_info)
    return facility_time_step_urbano_agent_dic


