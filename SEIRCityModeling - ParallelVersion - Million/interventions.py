from datetime import datetime, timedelta
import numpy as np
from megaagent import MegaAgentManager
import torch

class DefaultTesting:
    def __init__(self, 
                probs_to_be_tested: float,
                test_accuracy_rate: float, 
                quarantine_prob: float,
                quarantine_length: int):
        pass
    def __str__(self):
        return 'DefaultTesting(no testing)'
    def test_and_quarantine(self,
                            f_manager, 
                            facility_hazards,
                            testing_date: datetime, 
                            traveler_statuses: torch.Tensor, 
                            all_travelers_tensor: torch.Tensor,
                            E_tensor: torch.Tensor,
                            Is_tensor: torch.Tensor,
                            Ia_tensor: torch.Tensor,
                            Q_tensor: torch.Tensor,
                            Qe_tensor: torch.Tensor,
                            Qs_tensor: torch.Tensor,
                            Qa_tensor: torch.Tensor,
                            tested_tensor: torch.Tensor,
                            device,
                            ma_manager,
                            sd_iteration:int=30) -> None:
        #return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor
        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor


class FixAmountTesting:
    """
    Test fixed amount of population.
    """
    def __init__(self, 
                testing_population: int,
                test_accuracy_rate: float, 
                testing_effective_day_legnth:int,
                quarantine_prob: float,
                quarantine_length: int):
        self.testing_population = testing_population
        self.test_accuracy_rate = test_accuracy_rate
        self.testing_effective_day_legnth = testing_effective_day_legnth
        self.quarantine_prob = quarantine_prob
        self.quarantine_length = quarantine_length
    
    def __str__(self):
        note = "Tesing: Testing population: " + str(self.testing_population) + \
                " Test Accuracy: " + str(self.test_accuracy_rate) +\
                " Probability that the traveler self quarantined if test positive: " + str(self.quarantine_prob)  
        return note
    
    def test_and_quarantine(self,
                            f_manager, 
                            facility_hazards,
                            quaranting_start_date: datetime, 
                            traveler_statuses: torch.Tensor, 
                            all_travelers_tensor: torch.Tensor,
                            E_tensor: torch.Tensor,
                            Is_tensor: torch.Tensor,
                            Ia_tensor: torch.Tensor,
                            Q_tensor: torch.Tensor,
                            Qe_tensor: torch.Tensor,
                            Qs_tensor: torch.Tensor,
                            Qa_tensor: torch.Tensor,
                            tested_tensor: torch.Tensor,
                            device,
                            ma_manager,
                            sd_iteration:int=30) -> None:
        quarantine_end_date = quaranting_start_date + timedelta(days = self.quarantine_length)
        testing_effective_end_date = quaranting_start_date + timedelta(days = self.testing_effective_day_legnth)
        num_dates = len(f_manager.date_idx_dic)
        quarantine_end_date_idx = f_manager.date_idx_dic.get(quarantine_end_date, num_dates)
        testing_effective_end_date_idx = f_manager.date_idx_dic.get(testing_effective_end_date, num_dates)

        (traveler_statuses, 
        E_tensor, Is_tensor, Ia_tensor, 
        Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor,
        quarantined_travelers) = MegaAgentManager.testing_fixed_amount_random_residents(quarantine_end_date_idx, 
                                                                                self.testing_population,
                                                                                self.test_accuracy_rate, 
                                                                                self.quarantine_prob,
                                                                                traveler_statuses,
                                                                                all_travelers_tensor,
                                                                                E_tensor,
                                                                                Ia_tensor,
                                                                                Is_tensor,
                                                                                Q_tensor,
                                                                                Qe_tensor,
                                                                                Qa_tensor,
                                                                                Qs_tensor,
                                                                                tested_tensor,
                                                                                testing_effective_end_date_idx,
                                                                                device)

        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor



class TargetFacilitiesTesting:
    """
    Test fixed amount of population visiting targeted facilities.
    """
    def __init__(self,
                 whole_simulation_period_bi,
                 targeted_facilities: list,
                 testing_population: int,
                 test_accuracy_rate: float, 
                 testing_effective_day_legnth:int,
                 quarantine_prob: float,
                 quarantine_length: int):
        self.targeted_facilities = targeted_facilities
        self.testing_population = testing_population
        self.test_accuracy_rate = test_accuracy_rate
        self.testing_effective_day_legnth = testing_effective_day_legnth
        self.quarantine_prob = quarantine_prob
        self.quarantine_length = quarantine_length
        self.whole_simulation_period_bi = whole_simulation_period_bi
    
    def test_and_quarantine(self,
                            f_manager, 
                            facility_hazards,
                            quaranting_start_date: datetime, 
                            traveler_statuses: torch.Tensor, 
                            all_travelers_tensor: torch.Tensor,
                            E_tensor: torch.Tensor,
                            Is_tensor: torch.Tensor,
                            Ia_tensor: torch.Tensor,
                            Q_tensor: torch.Tensor,
                            Qe_tensor: torch.Tensor,
                            Qs_tensor: torch.Tensor,
                            Qa_tensor: torch.Tensor,
                            tested_tensor: torch.Tensor,
                            device,
                            ma_manager,
                            sd_iteration:int=30) -> None:
        quarantine_end_date = quaranting_start_date + timedelta(days = self.quarantine_length)
        testing_effective_end_date = quaranting_start_date + timedelta(days = self.testing_effective_day_legnth)
        num_dates = len(f_manager.date_idx_dic)
        quarantine_end_date_idx = f_manager.date_idx_dic.get(quarantine_end_date, num_dates)
        testing_effective_end_date_idx = f_manager.date_idx_dic.get(testing_effective_end_date, num_dates)
        num_time_steps = 6   

        (traveler_statuses, 
        E_tensor, Is_tensor, Ia_tensor, 
        Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor,
        quarantined_travelers) = MegaAgentManager.testing_fixed_amount_in_specific_facilities(self.targeted_facilities,
                                                                                num_time_steps,
                                                                                self.whole_simulation_period_bi,
                                                                                quaranting_start_date,
                                                                                quarantine_end_date_idx, 
                                                                                self.testing_population,
                                                                                self.test_accuracy_rate, 
                                                                                self.quarantine_prob,
                                                                                traveler_statuses,
                                                                                E_tensor,
                                                                                Ia_tensor,
                                                                                Is_tensor,
                                                                                Q_tensor,
                                                                                Qe_tensor,
                                                                                Qa_tensor,
                                                                                Qs_tensor,
                                                                                tested_tensor, # shape: [2, num_of_tested_visitors]
                                                                                testing_effective_end_date_idx,
                                                                                device)

        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor



class FixedAmountResidentsWeighedByIndividualRiskTesting:
    """
    Test fixed amount of population.
    """
    def __init__(self, 
                whole_simulation_period_bi,
                testing_population: int,
                test_accuracy_rate: float, 
                testing_effective_day_legnth:int,
                quarantine_prob: float,
                quarantine_length: int):
        self.testing_population = testing_population
        self.test_accuracy_rate = test_accuracy_rate
        self.testing_effective_day_legnth = testing_effective_day_legnth
        self.quarantine_prob = quarantine_prob
        self.quarantine_length = quarantine_length
        self.whole_simulation_period_bi = whole_simulation_period_bi
    
    def __str__(self):
        note = "Tesing: Testing population: " + str(self.testing_population) + \
                " Test Accuracy: " + str(self.test_accuracy_rate) +\
                " Probability that the traveler self quarantined if test positive: " + str(self.quarantine_prob)  
        return note
    
    def test_and_quarantine(self,
                            f_manager, 
                            facility_hazards,
                            quaranting_start_date: datetime, 
                            traveler_statuses: torch.Tensor, 
                            all_travelers_tensor: torch.Tensor,
                            E_tensor: torch.Tensor,
                            Is_tensor: torch.Tensor,
                            Ia_tensor: torch.Tensor,
                            Q_tensor: torch.Tensor,
                            Qe_tensor: torch.Tensor,
                            Qs_tensor: torch.Tensor,
                            Qa_tensor: torch.Tensor,
                            tested_tensor: torch.Tensor,
                            device,
                            ma_manager,
                            sd_iteration:int=30) -> None:
        quarantine_end_date = quaranting_start_date + timedelta(days = self.quarantine_length)
        testing_effective_end_date = quaranting_start_date + timedelta(days = self.testing_effective_day_legnth)
        num_dates = len(f_manager.date_idx_dic)
        quarantine_end_date_idx = f_manager.date_idx_dic.get(quarantine_end_date, num_dates)
        testing_effective_end_date_idx = f_manager.date_idx_dic.get(testing_effective_end_date, num_dates)

        (traveler_statuses, 
        E_tensor, Is_tensor, Ia_tensor, 
        Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor,
        quarantined_travelers) = MegaAgentManager.testing_fixed_amount_residents_weighed_by_individual_risk(quaranting_start_date,
                                                                                                            facility_hazards,
                                                                                                            f_manager,
                                                                                                            ma_manager,
                                                                                                            self.whole_simulation_period_bi,
                                                                                                            quarantine_end_date_idx, 
                                                                                                            self.testing_population,
                                                                                                            self.test_accuracy_rate, 
                                                                                                            self.quarantine_prob,
                                                                                                            traveler_statuses,
                                                                                                            E_tensor,
                                                                                                            Ia_tensor,
                                                                                                            Is_tensor,
                                                                                                            Q_tensor,
                                                                                                            Qe_tensor,
                                                                                                            Qa_tensor,
                                                                                                            Qs_tensor,
                                                                                                            tested_tensor,
                                                                                                            testing_effective_end_date_idx,
                                                                                                            device)

        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor



class TargetBlocksTesting:
    """
    Test fixed amount of population visiting targeted blocks.
    """
    def __init__(self, 
                whole_simulation_period_bi,
                targeted_block_indices: list,
                testing_population: int,
                test_accuracy_rate: float, 
                testing_effective_day_legnth:int,
                quarantine_prob: float,
                quarantine_length: int):
        self.targeted_block_indices = targeted_block_indices
        self.testing_population = testing_population
        self.test_accuracy_rate = test_accuracy_rate
        self.testing_effective_day_legnth = testing_effective_day_legnth
        self.quarantine_prob = quarantine_prob
        self.quarantine_length = quarantine_length
        self.whole_simulation_period_bi = whole_simulation_period_bi
    
    def __str__(self):
        note = "Tesing: Testing population: " + str(self.testing_population) + \
                " Test Accuracy: " + str(self.test_accuracy_rate) +\
                " Probability that the traveler self quarantined if test positive: " + str(self.quarantine_prob)  
        return note
    
    def test_and_quarantine(self,
                            f_manager, 
                            facility_hazards,
                            quaranting_start_date: datetime, 
                            traveler_statuses: torch.Tensor, 
                            all_travelers_tensor: torch.Tensor,
                            E_tensor: torch.Tensor,
                            Is_tensor: torch.Tensor,
                            Ia_tensor: torch.Tensor,
                            Q_tensor: torch.Tensor,
                            Qe_tensor: torch.Tensor,
                            Qs_tensor: torch.Tensor,
                            Qa_tensor: torch.Tensor,
                            tested_tensor: torch.Tensor,
                            device,
                            ma_manager,
                            sd_iteration:int=30) -> None:
        quarantine_end_date = quaranting_start_date + timedelta(days = self.quarantine_length)
        testing_effective_end_date = quaranting_start_date + timedelta(days = self.testing_effective_day_legnth)
        num_dates = len(f_manager.date_idx_dic)
        quarantine_end_date_idx = f_manager.date_idx_dic.get(quarantine_end_date, num_dates)
        testing_effective_end_date_idx = f_manager.date_idx_dic.get(testing_effective_end_date, num_dates)

        num_time_steps = 6                             
        (traveler_statuses, 
        E_tensor, Is_tensor, Ia_tensor, 
        Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor,
        quarantined_travelers) = MegaAgentManager.testing_fixed_amount_in_specific_blocks(self.targeted_block_indices,
                                                                                          num_time_steps,
                                                                                          self.whole_simulation_period_bi,
                                                                                          quaranting_start_date,
                                                                                          quarantine_end_date_idx, 
                                                                                          self.testing_population,
                                                                                          self.test_accuracy_rate, 
                                                                                          self.quarantine_prob,
                                                                                          traveler_statuses,
                                                                                          E_tensor,
                                                                                          Ia_tensor,
                                                                                          Is_tensor,
                                                                                          Q_tensor,
                                                                                          Qe_tensor,
                                                                                          Qa_tensor,
                                                                                          Qs_tensor,
                                                                                          tested_tensor,
                                                                                          testing_effective_end_date_idx,
                                                                                          device)
        
        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor
    


class RandomBlocksTesting:
    """
    Test random blocks whose total population adding up to a specified population threshold.
    """
    def __init__(self, 
                 whole_simulation_period_bi,
                 testing_population: int,
                 test_accuracy_rate: float, 
                 testing_effective_day_legnth:int,
                 quarantine_prob: float,
                 quarantine_length: int):
        self.testing_population = testing_population
        self.test_accuracy_rate = test_accuracy_rate
        self.testing_effective_day_legnth = testing_effective_day_legnth
        self.quarantine_prob = quarantine_prob
        self.quarantine_length = quarantine_length
        self.whole_simulation_period_bi = whole_simulation_period_bi
    
    def __str__(self):
        note = "Tesing: Testing population: " + str(self.testing_population) + \
                " Test Accuracy: " + str(self.test_accuracy_rate) +\
                " Probability that the traveler self quarantined if test positive: " + str(self.quarantine_prob)  
        return note
    
    def test_and_quarantine(self,
                            f_manager, 
                            facility_hazards,
                            quaranting_start_date: datetime, 
                            traveler_statuses: torch.Tensor, 
                            all_travelers_tensor: torch.Tensor,
                            E_tensor: torch.Tensor,
                            Is_tensor: torch.Tensor,
                            Ia_tensor: torch.Tensor,
                            Q_tensor: torch.Tensor,
                            Qe_tensor: torch.Tensor,
                            Qs_tensor: torch.Tensor,
                            Qa_tensor: torch.Tensor,
                            tested_tensor: torch.Tensor,
                            device,
                            ma_manager,
                            sd_iteration:int=30) -> None:
        quarantine_end_date = quaranting_start_date + timedelta(days = self.quarantine_length)
        testing_effective_end_date = quaranting_start_date + timedelta(days = self.testing_effective_day_legnth)
        num_dates = len(f_manager.date_idx_dic)
        quarantine_end_date_idx = f_manager.date_idx_dic.get(quarantine_end_date, num_dates)
        testing_effective_end_date_idx = f_manager.date_idx_dic.get(testing_effective_end_date, num_dates)
        targeted_block_indices = MegaAgentManager.get_random_blocks_with_specified_population(self.testing_population, self.whole_simulation_period_bi)

        # Compute date_time_step_indices for the given date
        num_time_steps = 6                             
        (traveler_statuses, 
        E_tensor, Is_tensor, Ia_tensor, 
        Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor,
        quarantined_travelers) = MegaAgentManager.testing_fixed_amount_in_specific_blocks(targeted_block_indices,
                                                                                             num_time_steps,
                                                                                             self.whole_simulation_period_bi,
                                                                                             quaranting_start_date,
                                                                                             quarantine_end_date_idx, 
                                                                                             self.testing_population,
                                                                                             self.test_accuracy_rate, 
                                                                                             self.quarantine_prob,
                                                                                             traveler_statuses,
                                                                                             E_tensor,
                                                                                             Ia_tensor,
                                                                                             Is_tensor,
                                                                                             Q_tensor,
                                                                                             Qe_tensor,
                                                                                             Qa_tensor,
                                                                                             Qs_tensor,
                                                                                             tested_tensor,
                                                                                             testing_effective_end_date_idx,
                                                                                             device)
        
        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor



class TargetBlocksTesting_HomePrevalence:
    """
    Test fixed amount of population of mega agents ranked by mega agent infection cases.
    """
    def __init__(self, 
                whole_simulation_period_bi,
                targeted_block_indices: list,
                testing_population: int,
                testing_traveler_pool: torch.Tensor,
                test_accuracy_rate: float, 
                testing_effective_day_legnth:int,
                quarantine_prob: float,
                quarantine_length: int):
        self.targeted_block_indices = targeted_block_indices
        self.testing_population = testing_population
        self.testing_traveler_pool = testing_traveler_pool
        self.test_accuracy_rate = test_accuracy_rate
        self.testing_effective_day_legnth = testing_effective_day_legnth
        self.quarantine_prob = quarantine_prob
        self.quarantine_length = quarantine_length
        self.whole_simulation_period_bi = whole_simulation_period_bi
    
    def __str__(self):
        note = "Tesing: Testing population: " + str(self.testing_population) + \
                " Test Accuracy: " + str(self.test_accuracy_rate) +\
                " Probability that the traveler self quarantined if test positive: " + str(self.quarantine_prob)  
        return note
    
    def test_and_quarantine(self,
                            f_manager, 
                            facility_hazards,
                            quaranting_start_date: datetime, 
                            traveler_statuses: torch.Tensor, 
                            all_travelers_tensor: torch.Tensor,
                            E_tensor: torch.Tensor,
                            Is_tensor: torch.Tensor,
                            Ia_tensor: torch.Tensor,
                            Q_tensor: torch.Tensor,
                            Qe_tensor: torch.Tensor,
                            Qs_tensor: torch.Tensor,
                            Qa_tensor: torch.Tensor,
                            tested_tensor: torch.Tensor,
                            device,
                            ma_manager,
                            sd_iteration:int=30) -> None:
        quarantine_end_date = quaranting_start_date + timedelta(days = self.quarantine_length)
        testing_effective_end_date = quaranting_start_date + timedelta(days = self.testing_effective_day_legnth)
        num_dates = len(f_manager.date_idx_dic)
        quarantine_end_date_idx = f_manager.date_idx_dic.get(quarantine_end_date, num_dates)
        testing_effective_end_date_idx = f_manager.date_idx_dic.get(testing_effective_end_date, num_dates)

        num_time_steps = 6                             
        (traveler_statuses, 
        E_tensor, Is_tensor, Ia_tensor, 
        Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor,
        quarantined_travelers) = MegaAgentManager.testing_fixed_amount_in_specific_blocks_by_home_prevalence(quarantine_end_date_idx, 
                                                                                                            self.testing_population,
                                                                                                            self.testing_traveler_pool,
                                                                                                            self.test_accuracy_rate, 
                                                                                                            self.quarantine_prob,
                                                                                                            traveler_statuses,
                                                                                                            E_tensor,
                                                                                                            Ia_tensor,
                                                                                                            Is_tensor,
                                                                                                            Q_tensor,
                                                                                                            Qe_tensor,
                                                                                                            Qa_tensor,
                                                                                                            Qs_tensor,
                                                                                                            tested_tensor,
                                                                                                            testing_effective_end_date_idx,
                                                                                                            device)
        return traveler_statuses, E_tensor, Is_tensor, Ia_tensor, Q_tensor, Qe_tensor, Qa_tensor, Qs_tensor, tested_tensor