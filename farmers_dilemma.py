"""
Created by Leela Krishna Battu on 11/19/2025
"""
"""
The Farmers problem is from Chapter 1, Introduction to Stochastic Programming (by Birge and Louveaux) 
"""
from dataclasses import dataclass

from pulp import LpProblem, LpMinimize, LpVariable, getSolver

@dataclass
class Crop:
    planting_cost: int
    selling_price: int
    purchase_price: int = 0
    minimum_requirement: int = 0
    selling_price_above_quota: int = 0
    crop_yield: float = None

class Scenario:

    def __init__(self, scenario='avg', wheat_yield=0.0, corn_yield=0.0, beets_yield=0.0):
        self.suffix = f"{scenario}_scenario"
        self.wheat_yield = wheat_yield
        self.corn_yield = corn_yield
        self.beets_yield = beets_yield
        self.probability = 1 / 3
        self.num_purchased_wheat = LpVariable(f"num_purchased_wheat_{self.suffix}", lowBound=0)
        self.num_purchased_corn = LpVariable(f"num_purchased_corn_{self.suffix}", lowBound=0)
        self.num_sold_wheat = LpVariable(f"num_sold_wheat_{self.suffix}", lowBound=0)
        self.num_sold_corn = LpVariable(f"num_sold_corn_{self.suffix}", lowBound=0)
        self.num_sold_beets = LpVariable(f"num_sold_beets_{self.suffix}", lowBound=0)
        self.num_sold_beets_quota_exceeded = LpVariable(f"num_sold_beets_quota_exceeded_{self.suffix}", lowBound=0)


class FarmersDilemma:

    def __init__(self):
        self.total_acres = 500
        self.wheat_data = Crop(planting_cost=150, selling_price=170, purchase_price=238, minimum_requirement=200)
        self.corn_data = Crop(planting_cost=230, selling_price=150, purchase_price=210, minimum_requirement=240)
        self.beets_data = Crop(planting_cost=260, selling_price=36, selling_price_above_quota=10)
        self.avg_scenario = Scenario(wheat_yield=2.5, corn_yield=3, beets_yield=20, scenario="avg")
        self.below_scenario = Scenario(wheat_yield=0.8 * 2.5, corn_yield=0.8 * 3, beets_yield=0.8 * 20,
                                       scenario="below")
        self.above_scenario = Scenario(wheat_yield=1.2 * 2.5, corn_yield=1.2 * 3, beets_yield=1.2 * 20,
                                       scenario="above")

        self.scenario_dict = {"avg": self.avg_scenario, "below": self.below_scenario, "above": self.above_scenario}

        self.wheat_acres = LpVariable("wheat_acres", 0, 500)
        self.corn_acres = LpVariable("corn_acres", 0, 500)
        self.beets_acres = LpVariable("beets_acres", 0, 500)

        self.planting_cost = self.calculate_planting_cost()

    def calculate_planting_cost(self):
        return (
                    self.wheat_acres * self.wheat_data.planting_cost + self.corn_acres * self.corn_data.planting_cost + self.beets_acres * self.beets_data.planting_cost)

    def calculate_expected_purchase_cost(self):
        expected_purchase_cost = 0
        for scenario in self.scenario_dict.values():
            expected_purchase_cost += self.wheat_data.purchase_price * scenario.num_purchased_wheat * scenario.probability
            expected_purchase_cost += self.corn_data.purchase_price * scenario.num_purchased_corn * scenario.probability
        return expected_purchase_cost

    def calculate_expected_revenue(self):
        expected_revenue = 0
        for scenario in self.scenario_dict.values():
            expected_revenue += ((scenario.num_sold_wheat * self.wheat_data.selling_price
                                 + scenario.num_sold_corn * self.corn_data.selling_price
                                 + scenario.num_sold_beets * self.beets_data.selling_price
                                 + scenario.num_sold_beets_quota_exceeded * self.beets_data.selling_price_above_quota)
                                 * scenario.probability)
        return expected_revenue

    def calculate_net_wheat(self, scenario="avg"):
        wheat_yield_total = self.scenario_dict[scenario].wheat_yield * self.wheat_acres
        wheat_purchased = self.scenario_dict[scenario].num_purchased_wheat
        wheat_sold = self.scenario_dict[scenario].num_sold_wheat
        return wheat_yield_total + wheat_purchased - wheat_sold

    def calculate_net_corn(self, scenario="avg"):
        corn_yield_total = self.scenario_dict[scenario].corn_yield * self.corn_acres
        corn_purchased = self.scenario_dict[scenario].num_purchased_corn
        corn_sold = self.scenario_dict[scenario].num_sold_corn
        return corn_yield_total + corn_purchased - corn_sold

    def calculate_net_beets(self, scenario="avg"):
        beets_yield_total = self.scenario_dict[scenario].beets_yield * self.beets_acres
        return beets_yield_total





farmers_dilemma = FarmersDilemma()

problem = LpProblem("farmers_plan", LpMinimize)
cost = farmers_dilemma.planting_cost + farmers_dilemma.calculate_expected_purchase_cost() - farmers_dilemma.calculate_expected_revenue()
problem += (cost, "objective")

problem += farmers_dilemma.wheat_acres + farmers_dilemma.corn_acres + farmers_dilemma.beets_acres <= farmers_dilemma.total_acres
wheat_yield_avg_scenario = farmers_dilemma.calculate_net_wheat(scenario="avg")
wheat_yield_below_scenario = farmers_dilemma.calculate_net_wheat(scenario="below")
wheat_yield_above_scenario = farmers_dilemma.calculate_net_wheat(scenario="above")

wheat_min_requirement = farmers_dilemma.wheat_data.minimum_requirement
problem += wheat_yield_avg_scenario >= wheat_min_requirement
problem += wheat_yield_below_scenario >= wheat_min_requirement
problem += wheat_yield_above_scenario >= wheat_min_requirement

corn_yield_avg_scenario = farmers_dilemma.calculate_net_corn(scenario="avg")
corn_yield_below_scenario = farmers_dilemma.calculate_net_corn(scenario="below")
corn_yield_above_scenario = farmers_dilemma.calculate_net_corn(scenario="above")

corn_min_requirement = farmers_dilemma.corn_data.minimum_requirement
problem += corn_yield_avg_scenario >= corn_min_requirement
problem += corn_yield_below_scenario >= corn_min_requirement
problem += corn_yield_above_scenario >= corn_min_requirement

beets_yield_avg_scenario = farmers_dilemma.calculate_net_beets(scenario="avg")

problem += (farmers_dilemma.scenario_dict["avg"].num_sold_beets + farmers_dilemma.scenario_dict[
    "avg"].num_sold_beets_quota_exceeded <= beets_yield_avg_scenario)
problem += (farmers_dilemma.scenario_dict["avg"].num_sold_beets <= 6000)

beets_yield_below_scenario = farmers_dilemma.calculate_net_beets(scenario="below")
problem += (farmers_dilemma.scenario_dict["below"].num_sold_beets + farmers_dilemma.scenario_dict[
    "below"].num_sold_beets_quota_exceeded <= beets_yield_below_scenario)
problem += (farmers_dilemma.scenario_dict["below"].num_sold_beets <= 6000)

beets_yield_above_scenario = farmers_dilemma.calculate_net_beets(scenario="above")
problem += (farmers_dilemma.scenario_dict["above"].num_sold_beets + farmers_dilemma.scenario_dict[
    "above"].num_sold_beets_quota_exceeded <= beets_yield_above_scenario)
problem += (farmers_dilemma.scenario_dict["above"].num_sold_beets <= 6000)

solver = getSolver('PULP_CBC_CMD')
solver.keepFiles = True
problem.solve(solver=solver)
problem.writeLP("farmers_problem.lp")
print("Status:", LpProblem.solve(problem))
print("Solver:", problem.solver)
print("Optimal value:", problem.objective.value())
for v in problem.variables():
    print(v.name, "=", v.varValue)
