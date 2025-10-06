import json
import sys

print("Testing imports...")
try:
    import horizons as hz
    print("✓ horizons module loaded")
except Exception as e:
    print(f"✗ Failed to load horizons: {e}")
    sys.exit(1)

try:
    import runtime as rt
    print("✓ runtime module loaded")
except Exception as e:
    print(f"✗ Failed to load runtime: {e}")
    sys.exit(1)

print("\nTesting horizons functions...")
try:
    E_test = 1e27
    A_test = hz.A_of_E_CS(E_test)
    print(f"✓ A_of_E_CS({E_test:.2e}) = {A_test:.4f}")
except Exception as e:
    print(f"✗ Failed A_of_E_CS: {e}")
    sys.exit(1)

print("\nTesting runtime functions...")
try:
    tau_test = rt.tau_of_percentile(0.5)
    print(f"✓ tau_of_percentile(0.5) = {tau_test:.2e}")
except Exception as e:
    print(f"✗ Failed tau_of_percentile: {e}")
    sys.exit(1)

print("\nTesting parameter loading...")
try:
    with open('params.json', 'r') as f:
        params = json.load(f)
    print(f"✓ Loaded {len(params)} parameters")
    print(f"  Sample: t_0={params['t_0']}, t_cap={params['t_cap']}")
except Exception as e:
    print(f"✗ Failed to load params: {e}")
    sys.exit(1)

print("\nTesting simulation module...")
try:
    import simulation as sim
    print("✓ simulation module loaded")
except Exception as e:
    print(f"✗ Failed to load simulation: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nTesting EconomicState initialization...")
try:
    state = sim.EconomicState(params)
    print(f"✓ EconomicState created")
    print(f"  Q={state.Q:.2e}, S={state.S:.2e}, K={state.K:.2e}")
    print(f"  C_T={state.C_T:.2e}")
    print(f"  n_tasks_G={state.n_tasks_G}, n_tasks_R={state.n_tasks_R}")
except Exception as e:
    print(f"✗ Failed to create EconomicState: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nTesting GWP computation...")
try:
    gwp = sim.compute_gwp(state)
    print(f"✓ compute_gwp() = {gwp:.2e}")
except Exception as e:
    print(f"✗ Failed compute_gwp: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nTesting derivatives...")
try:
    derivs = sim.compute_derivatives(state, params['time_step_years'])
    print(f"✓ compute_derivatives() succeeded")
    print(f"  dQ={derivs['dQ']:.2e}, dS={derivs['dS']:.2e}")
    print(f"  gwp={derivs['gwp']:.2e}")
except Exception as e:
    print(f"✗ Failed compute_derivatives: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nTesting single step...")
try:
    gwp = sim.step_simulation(state, params['time_step_years'])
    print(f"✓ step_simulation() succeeded")
    print(f"  GWP after step: {gwp:.2e}")
except Exception as e:
    print(f"✗ Failed step_simulation: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n✓ All tests passed!") 