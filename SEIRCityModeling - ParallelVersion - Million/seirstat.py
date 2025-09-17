import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from typing import List
from datetime import datetime
import numpy as np
import torch

from scipy.optimize import fsolve
from scipy.special import gamma
from scipy.stats import norm


class Weibull:
    def __init__(self, mean_rate, std_day):
        self.mean_day = 1.0/mean_rate  # Mean time (days)
        self.std_day = std_day    # Standard deviation (days)
        self.cv = self.std_day / self.mean_day

        # Solve for k numerically using scipy's fsolve
        k_initial_guess = 1.0
        self.weibull_k, = fsolve(self.cv_difference, k_initial_guess)
        self.weibull_lambda = self.mean_day / gamma(1 + 1 / self.weibull_k)

    def cv_difference(self, k):
        if k <= 0:
            return np.inf
        cv_theoretical = np.sqrt(
            gamma(1 + 2 / k) / (gamma(1 + 1 / k) ** 2) - 1
        )
        return cv_theoretical - self.cv

    def weibull_cdf(self, day_len):
        cdf = 1 - np.exp(- (day_len / self.weibull_lambda) ** self.weibull_k)
        cdf = max(cdf, 1e-6)  # Equivalent to torch.clamp with min=1e-6
        return cdf


class Statistics:
    def __init__(self, dates: List[datetime], ma_manager):
        self.Tn = dates
        self.dates = dates
        self.ma_manager = ma_manager

        # to record city level progression
        # format: {date: [travelers_count_of_each_iteration]}
        self.S_agg = {d: [] for d in dates}
        self.E_agg = {d: [] for d in dates}
        self.I_agg = {d: [] for d in dates}
        self.Is_agg = {d: [] for d in dates}
        self.Ia_agg = {d:[] for d in dates}
        self.R_agg = {d: [] for d in dates}
        self.Q_agg = {d: [] for d in dates}
        self.Qsus_agg = {d: [] for d in dates}
        self.Qe_agg = {d: [] for d in dates}
        self.Qa_agg = {d: [] for d in dates}
        self.Qs_agg = {d: [] for d in dates}

        self.I_NewDaily_agg = {d: [] for d in dates}
        self.R_eff_agg = {d: [] for d in dates}
        self.R_eff_agg_for_plot = None

        self.MegaAgents_I_NewDaily = {}
        self.MegaAgents_I_cur = {}
        self.initialize_stats()
        self.block_mean_progression = None
        self.facility_daily_hazard_sum = None # shape: [num_facilities, num_dates]


    @staticmethod
    def retrieve_necessary_data(stat):
        dic = dict()
        dic["S_agg"] = stat.S_agg
        dic["E_agg"] = stat.E_agg
        dic["I_agg"] = stat.I_agg
        dic["Is_agg"] = stat.Is_agg
        dic["Ia_agg"] = stat.Ia_agg
        dic["R_agg"] = stat.R_agg
        dic["Q_agg"] = stat.Q_agg
        dic["Qsus_agg"] = stat.Qsus_agg
        dic["Qe_agg"] = stat.Qe_agg
        dic["Qa_agg"] = stat.Qa_agg
        dic["Qs_agg"] = stat.Qs_agg

        dic["I_NewDaily_agg"] = stat.I_NewDaily_agg
        dic["R_eff_agg"] = stat.R_eff_agg
        dic["R_eff_agg_for_plot"] = stat.R_eff_agg_for_plot

        dic["MegaAgents_I_NewDaily"] = stat.MegaAgents_I_NewDaily
        dic["MegaAgents_I_cur"] = stat.MegaAgents_I_cur

        dic["block_mean_progression"] = stat.block_mean_progression
        dic["facility_daily_hazard_sum"] = stat.facility_daily_hazard_sum
        return dic


    def initialize_stats(self):
        for mega_agent_name in self.ma_manager.AllMegaAgentNames:
            if self.ma_manager.MegaAgentPopulation_mapping[mega_agent_name] == 0:
                continue  # Skip this iteration if population is zero
            self.MegaAgents_I_NewDaily[mega_agent_name] = {}
            self.MegaAgents_I_cur[mega_agent_name] = {}

            for date in self.dates:
                self.MegaAgents_I_NewDaily[mega_agent_name][date] = []
                self.MegaAgents_I_cur[mega_agent_name][date] = []


    def get_aggregated_progression(self, 
                                   progressions: dict) -> dict:
        """
        progressions should be one of self.S_agg, self.E_agg, 
        self.I_agg, self.R_agg, and self.Q_agg
        """
        aggregated = {}
        for d in self.dates:
            day_sum_res_array = np.array(progressions[d])
            day_sum_res_list = day_sum_res_array.tolist()
            aggregated[d] = day_sum_res_list
        return aggregated


    def plot_confidence_interval(self, compartment_progression, date_list, ax, visualize_dates=None):
        if visualize_dates is not None:
            assert len(visualize_dates) == len(date_list)
        else:
            visualize_dates = date_list
        # plot 95% confidence interval for total exposed
        means = [np.mean(compartment_progression[t]) for t in date_list]
        c_intervals_es = [1.96 * np.std(compartment_progression[t])/np.sqrt(len(compartment_progression[t])) for t in date_list]
        lower_bound_es = [ii-jj for ii,jj in zip(means,c_intervals_es)]
        upper_bound_es = [ii+jj for ii,jj in zip(means,c_intervals_es)]
        ax.plot(visualize_dates, means)
        ax.fill_between(visualize_dates, lower_bound_es, upper_bound_es, color='b',alpha=0.4)


    def get_aggregated_R_effs(self, 
                            parameters):
        """
        Effective reproduction number is to divide the number of 
        new infections on day t by the number of actively infectious 
        people on day t, multiplied by the average duration of infectiousness.
        """
        wbd = Weibull(parameters.infection_duration.rate_from_E_to_I, parameters.infection_duration.std_from_E_to_I)
        aggregated = {}
        total_new_Ia_count_dict = {}
        total_new_Is_count_dict = {}
        for d in self.dates:
            total_new_Ia_count_dict[d] = []
            total_new_Is_count_dict[d] = []
            day_R_effs = []
            for i in range(parameters.Iteration):
                total_new_Ia_count = self.R_eff_agg[d][i]["new infectious count"]["Ia count"]
                total_new_Is_count = self.R_eff_agg[d][i]["new infectious count"]["Is count"]
                total_Ia_count = self.R_eff_agg[d][i]["infectious count"]["Ia count"]
                total_Is_count = self.R_eff_agg[d][i]["infectious count"]["Is count"]
        
                total_new_Ia_count_dict[d].append(total_new_Ia_count)
                total_new_Is_count_dict[d].append(total_new_Is_count)

                if total_Ia_count == 0 and total_Is_count == 0:
                    day_R_eff = 0
                    day_R_effs.append(day_R_eff)
                else:
                    ################################################################################
                    # prob_asymI_to_R = parameters.infection_duration.rate_from_asymI_to_R
                    # Ia_denominator = 1e-9
                    # for day, total_new_Ia_count_list in total_new_Ia_count_dict.items():
                    #     day_diff = (d-day).days
                    #     if day_diff == 0:
                    #         day_diff = 1
                    #     #geometric_prob = prob_asymI_to_R * ((1.0-prob_asymI_to_R)**(day_diff-1.0))
                    #     weibull_prob = wbd.weibull_cdf(day_diff)
                    #     new_Ia_on_day = total_new_Ia_count_list[i]
                    #     # Ia_denominator += geometric_prob * new_Ia_on_day
                    #     Ia_denominator += weibull_prob * new_Ia_on_day
                    # R_eff_Ia = total_new_Ia_count/Ia_denominator                
                    
                    # prob_symI_to_R = parameters.infection_duration.rate_from_symI_to_R
                    # Is_denominator = 1e-9
                    # for day, total_new_Is_count_list in total_new_Is_count_dict.items():
                    #     day_diff = (d-day).days
                    #     if day_diff == 0:
                    #         day_diff = 1
                    #     # geometric_prob = prob_symI_to_R * ((1.0-prob_symI_to_R)**(day_diff-1.0))
                    #     weibull_prob = wbd.weibull_cdf(day_diff)
                    #     new_Is_on_day = total_new_Is_count_list[i]
                    #     # Is_denominator += geometric_prob * new_Is_on_day
                    #     Is_denominator += weibull_prob * new_Is_on_day
                    # R_eff_Is = total_new_Is_count/Is_denominator

                    # day_R_eff = parameters.infection_duration.asym_fraction * R_eff_Ia +\
                    #             (1-parameters.infection_duration.asym_fraction) * R_eff_Is

                    ################################################################################
                    # days_Ia_infectious = 1.0/parameters.infection_duration.rate_from_asymI_to_R
                    # Ia_denominator = total_Ia_count * days_Ia_infectious
                    # R_eff_Ia = total_new_Ia_count/Ia_denominator  

                    # days_Is_infectious = 1.0/parameters.infection_duration.rate_from_symI_to_R
                    # Is_denominator = total_Is_count * days_Is_infectious
                    # R_eff_Is = total_new_Ia_count/Is_denominator    

                    # day_R_eff = parameters.asym_fraction * R_eff_Ia +\
                    #             (1-parameters.asym_fraction) * R_eff_Is
                    ################################################################################

                    day_R_eff = (total_new_Ia_count+total_new_Is_count)/(total_Ia_count+total_Is_count)

                    day_R_effs.append(day_R_eff)
            aggregated[d] = day_R_effs
        return aggregated


    def plot_aggregated_progression(self, 
                                    parameters,
                                    if_plot_seperate=False,
                                    visualize_dates=None):
        if visualize_dates is not None:
            assert len(visualize_dates) == len(self.dates)
        else:
            visualize_dates = self.dates

        locator = mdates.AutoDateLocator(interval_multiples = False)
        formatter = mdates.AutoDateFormatter(locator)

        self.S_agg = self.get_aggregated_progression(self.S_agg)
        self.E_agg = self.get_aggregated_progression(self.E_agg)
        self.I_agg = self.get_aggregated_progression(self.I_agg)
        self.R_agg = self.get_aggregated_progression(self.R_agg)
        self.Q_agg = self.get_aggregated_progression(self.Q_agg)
        self.I_NewDaily_agg = self.get_aggregated_progression(self.I_NewDaily_agg)
        self.R_eff_agg_for_plot = self.get_aggregated_R_effs(parameters)

        print('Average final exposure count is', np.mean(self.R_agg[max(self.R_agg)]))
        if (len(self.R_agg[max(self.R_agg)]) > 1):
            print('Sample Standard deviation is:', np.std(self.R_agg[max(self.R_agg)], ddof = 1))

            # Plot percentiles
        ps = [1, 5, 25, 50, 75, 95, 100]
        ps.sort(reverse = True)

        if if_plot_seperate == True:
            fig, axes = plt.subplots(2, 2, figsize=(20, 20))
            ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]           
            
            Sp = {p : [np.percentile(self.S_agg[d], p) for d in self.dates] for p in ps}
            for p in ps:
                ax1.plot(visualize_dates, Sp[p])

            Ep = {p : [np.percentile(self.E_agg[d], p) for d in self.dates] for p in ps}
            for p in ps:
                ax2.plot(visualize_dates, Ep[p])

            Ip = {p : [np.percentile(self.I_agg[d], p) for d in self.dates] for p in ps}
            for p in ps:
                ax3.plot(visualize_dates, Ip[p])

            Rp = {p : [np.percentile(self.R_agg[d], p) for d in self.dates] for p in ps}
            for p in ps:
                ax4.plot(visualize_dates, Rp[p])

            if parameters.Iteration >= 30:
                self.plot_confidence_interval(self.S_agg, self.dates, ax1)
                self.plot_confidence_interval(self.E_agg, self.dates, ax2)
                self.plot_confidence_interval(self.I_agg, self.dates, ax3)
                self.plot_confidence_interval(self.R_agg, self.dates, ax4)

            ax1.set_title('Aggregated Progression: Percentiles of Susceptible People')
            ax2.set_title('Aggregated Progression: Percentiles of Exposed People')
            ax3.set_title('Aggregated Progression: Percentiles of Infected People')
            ax4.set_title('Aggregated Progression: Percentiles of Recovered People')
            for ax in (ax1, ax2, ax3, ax4):
                ax.legend(list(map(lambda x : str(x) + '%', ps)))
                ax.set_ylabel('Number of People')
                ax.set_xlabel('Day of Year')
                ax.grid(True)
                ax.tick_params(axis='x', rotation=45)  # Rotate x-axis labels 45 degrees
                ax.xaxis.set_major_locator(locator)
                ax.xaxis.set_major_formatter(formatter)
        else:
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize = (20, 5))
            ax1.plot(visualize_dates, [np.mean(self.S_agg[d]) for d in self.dates])
            ax1.plot(visualize_dates, [np.mean(self.E_agg[d]) for d in self.dates])
            ax1.plot(visualize_dates, [np.mean(self.I_agg[d]) for d in self.dates])
            ax1.plot(visualize_dates, [np.mean(self.R_agg[d]) for d in self.dates])
            ax1.plot(visualize_dates, [np.mean(self.Q_agg[d]) for d in self.dates])
            ax1.plot(visualize_dates, [np.mean(self.I_NewDaily_agg[d]) for d in self.dates])
            ax1.legend(['S', 'E', 'I', 'R', 'Q', 'I_DailyNew'])
            ax1.set_title('Aggregated Epidemic Progression')
            ax1.set_xlabel('Day of Year')
            ax1.set_ylabel('Number of People')
            ax1.xaxis.set_major_locator(locator)
            ax1.xaxis.set_major_formatter(formatter)
            ax1.grid(True)
            ax1.tick_params(axis='x', rotation=45)

            # Plot percentiles for total exposed.
            Ep = {p : [np.percentile(self.E_agg[d], p) for d in self.dates] for p in ps}
            for p in ps:
                ax2.plot(visualize_dates, Ep[p])
            ax2.legend(list(map(lambda x : str(x) + '%', ps)))
            ax2.set_title('Aggregated Progression: Percentiles of Exposed People')
            ax2.set_ylabel('Number of People')
            ax2.set_xlabel('Day of Year')
            ax2.grid(True)
            ax2.tick_params(axis='x', rotation=45)

            # Plot percentiles for number infectious.
            Ip = {p : [np.percentile(self.I_agg[d], p) for d in self.dates] for p in ps}
            for p in ps:
                ax3.plot(visualize_dates, Ip[p])
            ax3.legend(list(map(lambda x : str(x) + '%', ps)))
            ax3.set_title('Aggregated Progression: Percentiles of Infected People')
            ax3.set_ylabel('Number of People')
            ax3.set_xlabel('Day of Year')
            ax3.grid(True)
            ax3.tick_params(axis='x', rotation=45)

            if parameters.Iteration >= 30:
                self.plot_confidence_interval(self.E_agg, self.dates, ax2, visualize_dates)
                self.plot_confidence_interval(self.I_agg, self.dates, ax3, visualize_dates)
            
            # plot effective reproduction value
            plt.figure(figsize=(8,4.5))
            for i in range(parameters.Iteration):
                plt.plot(visualize_dates, [self.R_eff_agg_for_plot[d][i] for d in self.dates])
            plt.title('Effective Reproduction Number')
            plt.xlabel('Day of Year')
            plt.ylabel('Value')
            # Show the grid, legend, and the plot
            plt.grid(True)
            plt.legend()
            plt.xticks(rotation=45)  # Rotate date labels if they overlap
            plt.tight_layout()


    def get_MegaAgents_progressions(self):
        # S_dict = {}
        # E_dict = {}
        # I_dict = {}
        # R_dict = {}
        MegaAgent_I_NewDaily_dict = {}
        for mega_agent_name in self.ma_manager.AllMegaAgentNames:
            if self.ma_manager.MegaAgentPopulation_mapping[mega_agent_name] == 0:
                continue  # Skip this iteration if population is zero
            # Ss = [np.mean(self.MegaAgents_Sn[mega_agent_name][d]) for d in self.Tn]
            # S_dict[mega_agent_name] = Ss
            # Es = [np.mean(self.MegaAgents_En[mega_agent_name][d]) for d in self.Tn]
            # E_dict[mega_agent_name] = Es
            # Is = [np.mean(self.MegaAgents_In[mega_agent_name][d]) for d in self.Tn]
            # I_dict[mega_agent_name] = Is
            # Rs = [np.mean(self.MegaAgents_Rn[mega_agent_name][d]) for d in self.Tn]
            # R_dict[mega_agent_name] = Rs

            MegaAgent_I_NewDaily = [np.mean(self.MegaAgents_I_NewDaily[mega_agent_name][d]) for d in self.Tn]
            MegaAgent_I_NewDaily_dict[mega_agent_name] = MegaAgent_I_NewDaily
        #return S_dict, E_dict, I_dict, R_dict
        return MegaAgent_I_NewDaily_dict


    def plot_MegaAgents_progressions(self, visualize_dates=None):
        if visualize_dates is not None:
            assert len(visualize_dates) == len(self.dates)
        else:
            visualize_dates = self.dates

        locator = mdates.AutoDateLocator(interval_multiples = False)
        formatter = mdates.AutoDateFormatter(locator)
        # fig, axes = plt.subplots(2, 2, figsize=(20, 20))
        # ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
        plt.figure(figsize=(10,5))

        for mega_agent_name in self.ma_manager.AllMegaAgentNames:
            if self.ma_manager.MegaAgentPopulation_mapping[mega_agent_name] == 0:
                continue  # Skip this iteration if population is zero

            # Ss = [np.mean(self.MegaAgents_Sn[mega_agent_name][d]) for d in self.Tn]
            # ax1.plot(self.Tn, Ss)
            # Es = [np.mean(self.MegaAgents_En[mega_agent_name][d]) for d in self.Tn]
            # ax2.plot(self.Tn, Es)            
            # Is = [np.mean(self.MegaAgents_In[mega_agent_name][d]) for d in self.Tn]
            # ax3.plot(self.Tn, Is)            
            # Rs = [np.mean(self.MegaAgents_Rn[mega_agent_name][d]) for d in self.Tn]
            # ax4.plot(self.Tn, Rs)    
            MegaAgent_I_NewDaily = [np.mean(self.MegaAgents_I_NewDaily[mega_agent_name][d]) for d in self.dates]
            plt.plot(visualize_dates, MegaAgent_I_NewDaily)

        # ax1.set_title('Epidemic Progression of Individual MegaAgents: S')
        # ax2.set_title('Epidemic Progression of Individual MegaAgents: E')
        # ax3.set_title('Epidemic Progression of Individual MegaAgents: I')
        # ax4.set_title('Epidemic Progression of Individual MegaAgents: R')
        plt.title("Epidemic Progression of Individual MegaAgent")
        plt.xlabel("Day of Year")
        plt.ylabel("Number of People")
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.legend()


    def plot_blocks_progressions(self, visualize_dates=None):
        if visualize_dates is not None:
            assert len(visualize_dates) == len(self.dates)
        else:
            visualize_dates = self.dates

        homeblock_infections_dict = {}
        for mega_name in self.MegaAgents_I_NewDaily.keys():
            block_id = mega_name[0]
            if block_id not in homeblock_infections_dict:
                homeblock_infections_dict[block_id] = np.array(list(self.MegaAgents_I_NewDaily[mega_name].values()))
            else:
                mega_agent_progression = np.array(list(self.MegaAgents_I_NewDaily[mega_name].values()))
                homeblock_infections_dict[block_id] = homeblock_infections_dict[block_id] + mega_agent_progression

        plt.figure(figsize=(10,5))
        block_mean_progression = {}
        for block_id, progression_array in homeblock_infections_dict.items(): 
            block_I_NewDaily = np.mean(progression_array, axis=1)
            block_mean_progression[block_id] = block_I_NewDaily
            plt.plot(visualize_dates, block_I_NewDaily)
        self.block_mean_progression = block_mean_progression
        plt.title("Epidemic Progression of Individual Block")
        plt.xlabel("Day of Year")
        plt.ylabel("Number of People")
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.legend()


    def plot_facility_hazard_progressions(self, visualize_dates=None):
        if visualize_dates is not None:
            assert len(visualize_dates) == len(self.dates)
        else:
            visualize_dates = self.dates

        shp = self.facility_daily_hazard_sum.shape
        reshaped_facility_daily_hazard_sum = self.facility_daily_hazard_sum.view(shp[0], shp[1]//len(visualize_dates), len(visualize_dates)).permute(0, 2, 1)
        facility_daily_hazard_mean_np = reshaped_facility_daily_hazard_sum.mean(dim=-1).cpu().numpy()

        plt.figure(figsize=(10,5))
        for i in range(facility_daily_hazard_mean_np.shape[0]): 
            plt.plot(visualize_dates, facility_daily_hazard_mean_np[i])
        plt.title("Epidemic Progression of Facility Hazard")
        plt.xlabel("Day of Year")
        plt.ylabel("Number of People")
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.legend()
    
