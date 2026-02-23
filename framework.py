from abc import ABC
from pulp import LpProblem, LpMinimize, LpVariable, getSolver, LpStatus


# ============================================================
# Core Node Abstractions
# ============================================================

class Node(ABC):
    def __init__(self, name):
        self.name = name
        self.parents = []

    def depends_on(self, *nodes):
        self.parents.extend(nodes)
        return self


class DecisionNode(Node):
    """
    Decision node automatically creates:
    - One variable if no chance dependency
    - Scenario-indexed variables if dependent on a ChanceNode
    """

    def __init__(self, name, low=0, up=None):
        super().__init__(name)
        self.low = low
        self.up = up
        self.variables = {}

    def variable(self, scenario="__root__"):
        if scenario not in self.variables:
            suffix = "" if scenario == "__root__" else f"_{scenario}"
            self.variables[scenario] = LpVariable(
                f"{self.name}{suffix}",
                lowBound=self.low,
                upBound=self.up
            )
        return self.variables[scenario]


class ChanceNode(Node):
    def __init__(self, name, outcomes: dict):
        super().__init__(name)
        self.outcomes = outcomes  # {scenario_name: probability}

    def scenarios(self):
        return self.outcomes.keys()


class UtilityNode(Node):
    def __init__(self, name, fn):
        super().__init__(name)
        self.fn = fn  # fn(model, scenario)

    def expression(self, model, scenario):
        return self.fn(model, scenario)


class ConstraintNode(Node):
    def __init__(self, name, fn):
        super().__init__(name)
        self.fn = fn  # fn(model, scenario, problem)

    def apply(self, model, scenario, problem):
        self.fn(model, scenario, problem)


# ============================================================
# Influence Diagram Model
# ============================================================

class InfluenceDiagramModel:
    def __init__(self, name="influence_diagram"):
        self.problem = LpProblem(name, LpMinimize)
        self.decisions = {}
        self.chance_nodes = {}
        self.utilities = []
        self.constraints = []

    def add_decision(self, node):
        self.decisions[node.name] = node

    def add_chance(self, node):
        self.chance_nodes[node.name] = node

    def add_utility(self, node):
        self.utilities.append(node)

    def add_constraint(self, node):
        self.constraints.append(node)

    def compile(self):
        chance = next(iter(self.chance_nodes.values()))
        scenarios = chance.scenarios()

        # Objective
        objective = 0
        for s, p in chance.outcomes.items():
            for u in self.utilities:
                objective += p * u.expression(self, s)

        self.problem += objective

        # Constraints
        for s in scenarios:
            for c in self.constraints:
                c.apply(self, s, self.problem)

    def solve(self, solver_name="PULP_CBC_CMD"):
        solver = getSolver(solver_name)
        self.problem.solve(solver)
        return LpStatus[self.problem.status]

    def solution(self):
        sol = {}
        for d in self.decisions.values():
            sol[d.name] = {
                scenario: var.varValue
                for scenario, var in d.variables.items()
            }
        return sol


# ============================================================
# Farmer’s Problem Using Influence Diagram
# ============================================================

def main():

    model = InfluenceDiagramModel("farmers_problem")

    # -----------------------
    # Stage 1 Decisions
    # -----------------------
    wheat = DecisionNode("wheat_acres", 0, 500)
    corn = DecisionNode("corn_acres", 0, 500)
    beets = DecisionNode("beets_acres", 0, 500)

    # -----------------------
    # Stage 2 Decisions
    # -----------------------
    buy_wheat = DecisionNode("buy_wheat", 0)
    buy_corn = DecisionNode("buy_corn", 0)
    sell_wheat = DecisionNode("sell_wheat", 0)
    sell_corn = DecisionNode("sell_corn", 0)
    sell_beets = DecisionNode("sell_beets", 0)
    sell_beets_excess = DecisionNode("sell_beets_excess", 0)

    # Register decisions
    for d in [wheat, corn, beets,
              buy_wheat, buy_corn,
              sell_wheat, sell_corn,
              sell_beets, sell_beets_excess]:
        model.add_decision(d)

    # -----------------------
    # Chance Node
    # -----------------------
    yield_node = ChanceNode(
        "yield",
        {
            "avg": 1/3,
            "below": 1/3,
            "above": 1/3
        }
    )
    model.add_chance(yield_node)

    yields = {
        "avg": {"wheat": 2.5, "corn": 3.0, "beets": 20},
        "below": {"wheat": 2.0, "corn": 2.4, "beets": 16},
        "above": {"wheat": 3.0, "corn": 3.6, "beets": 24},
    }

    # -----------------------
    # Utilities
    # -----------------------

    planting_cost = UtilityNode(
        "planting_cost",
        lambda m, s: (
            150 * wheat.variable()
            + 230 * corn.variable()
            + 260 * beets.variable()
        )
    )

    market_utility = UtilityNode(
        "market",
        lambda m, s: (
            238 * buy_wheat.variable(s)
            + 210 * buy_corn.variable(s)
            - 170 * sell_wheat.variable(s)
            - 150 * sell_corn.variable(s)
            - 36 * sell_beets.variable(s)
            - 10 * sell_beets_excess.variable(s)
        )
    )

    model.add_utility(planting_cost)
    model.add_utility(market_utility)

    # -----------------------
    # Constraints
    # -----------------------

    def land_constraint(m, s, p):
        p += wheat.variable() + corn.variable() + beets.variable() <= 500

    def wheat_balance(m, s, p):
        p += (
            yields[s]["wheat"] * wheat.variable()
            + buy_wheat.variable(s)
            - sell_wheat.variable(s)
            >= 200
        )

    def corn_balance(m, s, p):
        p += (
            yields[s]["corn"] * corn.variable()
            + buy_corn.variable(s)
            - sell_corn.variable(s)
            >= 240
        )

    def beets_constraint(m, s, p):
        p += (
            sell_beets.variable(s)
            + sell_beets_excess.variable(s)
            <= yields[s]["beets"] * beets.variable()
        )
        p += sell_beets.variable(s) <= 6000

    model.add_constraint(ConstraintNode("land", land_constraint))
    model.add_constraint(ConstraintNode("wheat_balance", wheat_balance))
    model.add_constraint(ConstraintNode("corn_balance", corn_balance))
    model.add_constraint(ConstraintNode("beets_constraint", beets_constraint))

    # -----------------------
    # Build + Solve
    # -----------------------
    model.compile()
    status = model.solve()

    print("Status:", status)
    print("Objective value:", model.problem.objective.value())

    solution = model.solution()

    print("\nStage 1 Decisions:")
    for var in ["wheat_acres", "corn_acres", "beets_acres"]:
        print(var, "=", solution[var]["__root__"])

    print("\nStage 2 Decisions:")
    for var, vals in solution.items():
        if "__root__" not in vals:
            print(f"\n{var}")
            for s, v in vals.items():
                print(f"  {s}: {v}")


if __name__ == "__main__":
    main()