"""
Nash Equilibrium Solver (Pure + Mixed)
Uses Z3 SMT Solver
Supports N-player games
"""

from z3 import *
import itertools
from fractions import Fraction


# -------------------------------------------------
# Utility
# -------------------------------------------------

def all_profiles(action_counts):
    return list(itertools.product(*[range(k) for k in action_counts]))


# -------------------------------------------------
# PURE NASH EQUILIBRIA
# -------------------------------------------------

def find_all_pure_nash(n_players, action_counts, payoff_matrices):

    equilibria = []
    profiles = all_profiles(action_counts)

    for profile in profiles:

        is_ne = True

        for i in range(n_players):

            current_payoff = payoff_matrices[i][profile]

            for alt in range(action_counts[i]):

                if alt == profile[i]:
                    continue

                new_profile = list(profile)
                new_profile[i] = alt
                new_profile = tuple(new_profile)

                if payoff_matrices[i][new_profile] > current_payoff:
                    is_ne = False
                    break

            if not is_ne:
                break

        if is_ne:
            equilibria.append(profile)

    return equilibria


# -------------------------------------------------
# MIXED NASH EQUILIBRIA
# -------------------------------------------------

def find_mixed_nash(n_players, action_counts, payoff_matrices):

    def support_combinations():

        player_supports = []

        for i in range(n_players):

            supports = []

            for size in range(1, action_counts[i] + 1):
                for combo in itertools.combinations(range(action_counts[i]), size):
                    supports.append(combo)

            player_supports.append(supports)

        return list(itertools.product(*player_supports))

    supports = support_combinations()

    equilibria = []

    for support in supports:

        solver = Solver()

        p = {}

        for i in range(n_players):

            p[i] = {}

            for a in support[i]:
                p[i][a] = Real(f"p_{i}_{a}")
                
                # --- CHANGED: Enforce strict positivity for actions IN the support ---
                # Previously: solver.add(p[i][a] >= 0)
                # This prevents the solver from outputting the same equilibrium multiple times
                solver.add(p[i][a] > 0)
                # ---------------------------------------------------------------------

        v = [Real(f"v_{i}") for i in range(n_players)]

        for i in range(n_players):
            solver.add(Sum([p[i][a] for a in support[i]]) == 1)

        def expected_utility(player, action):

            opponents = [j for j in range(n_players) if j != player]
            opp_supports = [support[j] for j in opponents]

            opp_profiles = list(itertools.product(*opp_supports))

            eu = RealVal(0)

            for opp in opp_profiles:

                prob = RealVal(1)

                for idx, j in enumerate(opponents):
                    prob *= p[j][opp[idx]]

                full = list(opp)
                full.insert(player, action)
                full = tuple(full)

                payoff = RealVal(str(payoff_matrices[player][full]))

                eu += prob * payoff

            return eu

        for i in range(n_players):

            for a in support[i]:
                solver.add(expected_utility(i, a) == v[i])

            for a in range(action_counts[i]):
                if a not in support[i]:
                    solver.add(expected_utility(i, a) <= v[i])

        if solver.check() == sat:

            model = solver.model()

            strategies = []

            for i in range(n_players):

                strat = {}

                for a in range(action_counts[i]):

                    if a in support[i]:

                        val = model.eval(p[i][a])
                        
                        # --- CHANGED: Handle irrational (algebraic) numbers safely ---
                        # Previously this assumed all probabilities were clean fractions.
                        # N>=3 games often result in irrational probabilities.
                        if is_rational_value(val):
                            num = val.numerator_as_long()
                            den = val.denominator_as_long()
                            strat[a] = Fraction(num, den)
                        else:
                            # If it's irrational, convert to a decimal float safely.
                            # Z3 appends '?' to truncated decimals, so we strip it.
                            decimal_str = val.as_decimal(6).replace('?', '')
                            strat[a] = float(decimal_str)
                        # -------------------------------------------------------------

                    else:
                        strat[a] = Fraction(0, 1)

                strategies.append(strat)

            equilibria.append((strategies, support))

    return equilibria


# -------------------------------------------------
# INPUT
# -------------------------------------------------

def parse_game():

    print("\nN-PLAYER STRATEGIC GAME")

    n = int(input("Enter number of players: "))

    action_counts = []

    for i in range(n):
        k = int(input(f"Actions for Player {i+1}: "))
        action_counts.append(k)

    payoff = [{} for _ in range(n)]

    profiles = all_profiles(action_counts)

    for profile in profiles:

        label = ", ".join(
            [f"P{i+1}=A{profile[i]+1}" for i in range(n)]
        )

        print(f"\nProfile ({label})")

        for i in range(n):

            val = float(input(f"Payoff Player {i+1}: "))
            payoff[i][profile] = val

    return n, action_counts, payoff


# -------------------------------------------------
# DISPLAY
# -------------------------------------------------

def show_pure(pure):

    print("\n==============================")
    print("PURE NASH EQUILIBRIA")
    print("==============================")

    if not pure:
        print("None")
        return

    for eq in pure:

        txt = "("

        for i in range(len(eq)):
            txt += f"A{eq[i]+1}"

            if i != len(eq)-1:
                txt += ","

        txt += ")"

        print(txt)


def show_mixed(results, n_players, action_counts):

    print("\n==============================")
    print("MIXED NASH EQUILIBRIA")
    print("==============================")

    if not results:
        print("None")
        return

    eq_id = 1

    for strat, support in results:

        print(f"\nEquilibrium {eq_id}")
        eq_id += 1

        for i in range(n_players):

            print(f"Player {i+1}")

            for a in range(action_counts[i]):
                print(f"  σ(A{a+1}) = {strat[i][a]}")


# -------------------------------------------------
# MAIN
# -------------------------------------------------

def main():

    n, actions, payoff = parse_game()

    pure = find_all_pure_nash(n, actions, payoff)
    show_pure(pure)

    mixed = find_mixed_nash(n, actions, payoff)
    show_mixed(mixed, n, actions)


if __name__ == "__main__":
    main()
