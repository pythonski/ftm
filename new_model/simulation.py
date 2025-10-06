import json
import math
import numpy as np
from scipy.optimize import minimize, LinearConstraint
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from collections import deque

import horizons as hz
import runtime as rt

class EconomicState:
    def __init__(self, params):
        self.p = params
        
        self.Q = params['initial_hardware_production']
        self.S = params['initial_software']
        self.H = 1.0
        self.K = params['initial_capital']
        self.L = params['initial_population']
        self.TFP_goods = params['initial_tfp_goods']
        self.TFP_rnd = params['initial_tfp_rnd']
        self.U = 0.0
        
        self.T = params['initial_biggest_training_run']
        
        p_lambda = params['rnd_parallelization_penalty']
        I_H_0 = self.compute_initial_rnd_input_hardware()
        I_S_0 = self.compute_initial_rnd_input_software()
        self.Q_H = (I_H_0 ** p_lambda) / (params['ratio_initial_to_cumulative_input_hardware_rnd'] * p_lambda)
        self.Q_S = (I_S_0 ** p_lambda) / (params['ratio_initial_to_cumulative_input_software_rnd'] * p_lambda)
        
        self.b_C_T = math.log(params['initial_frac_compute_training'])
        self.b_C_S = math.log(params['initial_frac_compute_software_rnd'])
        self.b_C_H = math.log(params['initial_frac_compute_hardware_rnd'])
        self.b_C_exp = math.log(params['initial_frac_compute_experiments'])
        self.b_F_C = math.log(params['initial_frac_gwp_compute'])
        
        self.b_L_S = math.log(params['initial_frac_labour_software_rnd'])
        self.b_L_H = math.log(params['initial_frac_labour_hardware_rnd'])
        
        self.b_K_H = math.log(params['initial_frac_capital_hardware_rnd'])
        
        self.hardware_history = deque(maxlen=int(params['hardware_delay'] / params['time_step_years']) + 2)
        for _ in range(len(self.hardware_history) or 1):
            self.hardware_history.append(self.H)
        
        self.n_tasks_G = params['n_labour_tasks']
        self.n_tasks_R = params['n_labour_tasks_rnd']
        
        self.alpha_G = None
        self.alpha_H = None
        self.alpha_S = None
        self.beta_G_0 = None
        self.beta_G_1 = None
        self.beta_R_0 = None
        self.beta_R_1 = None
        
        self.calibrate_production_weights()
        
        self.tau_G_grid = self.build_task_thresholds('goods')
        self.tau_R_grid = self.build_task_thresholds('rnd')
        self.eta_G_grid = self.build_runtime_efficiencies('goods')
        self.eta_R_grid = self.build_runtime_efficiencies('rnd')
        
        self.L_alloc_G_prev = np.zeros(self.n_tasks_G)
        self.L_alloc_R_prev = np.zeros(self.n_tasks_R)
        self.A_frac_G_prev = self.get_automation_fraction_goods()
        
    def compute_initial_rnd_input_hardware(self):
        F_K_H = self.p['initial_frac_capital_hardware_rnd']
        F_L_H = self.p['initial_frac_labour_hardware_rnd']
        K_H = F_K_H * self.K
        L_H = F_L_H * self.L
        alpha_H_guess = 0.5
        rho_H = self.p['capital_substitution_goods']
        return (alpha_H_guess * K_H**rho_H + (1 - alpha_H_guess) * L_H**rho_H)**(1.0/rho_H)
    
    def compute_initial_rnd_input_software(self):
        F_L_S = self.p['initial_frac_labour_software_rnd']
        F_C_exp = self.p['initial_frac_compute_experiments']
        L_S = F_L_S * self.L
        Q_exp = F_C_exp * self.Q
        alpha_S_guess = 0.5
        rho_S = self.p['capital_substitution_goods']
        zeta = self.p['research_experiments_substitution_software']
        return (alpha_S_guess * Q_exp**(zeta*rho_S) + (1 - alpha_S_guess) * L_S**rho_S)**(1.0/rho_S)
    
    def calibrate_production_weights(self):
        rho_G = self.p['capital_substitution_goods']
        psi_G = self.p['labour_substitution_goods']
        
        K_share = self.p['capital_share_of_gwp']
        L_share = self.p['labour_share_of_gwp']
        C_share = self.p['compute_share_of_gwp']
        
        Cog_share = L_share + C_share
        
        K_G_init = 0.99 * self.K
        L_G_init = 0.999 * self.L
        C_G_0_init = 0.001 * self.S * self.Q
        
        CogC_G_init = (L_G_init**psi_G + 0.01 * C_G_0_init**psi_G)**(1.0/psi_G)
        
        ratio_K_Cog = K_share / Cog_share
        self.alpha_G = ratio_K_Cog * (CogC_G_init / K_G_init)**rho_G / (1.0 + ratio_K_Cog * (CogC_G_init / K_G_init)**rho_G)
        
        ratio_C_L = C_share / L_share
        self.beta_G_0 = ratio_C_L * (L_G_init / C_G_0_init)**psi_G / (1.0 + ratio_C_L * (L_G_init / C_G_0_init)**psi_G)
        self.beta_G_1 = (1.0 - self.beta_G_0) / self.n_tasks_G
        
        self.alpha_H = 0.5
        self.alpha_S = 0.5
        self.beta_R_0 = 0.1
        self.beta_R_1 = (1.0 - self.beta_R_0) / self.n_tasks_R
        
    def build_task_thresholds(self, sector='goods'):
        p_grid = np.linspace(1.0 / (2.0 * self.n_tasks_G if sector == 'goods' else 2.0 * self.n_tasks_R),
                             1.0 - 1.0 / (2.0 * self.n_tasks_G if sector == 'goods' else 2.0 * self.n_tasks_R),
                             self.n_tasks_G if sector == 'goods' else self.n_tasks_R)
        
        thresholds = []
        for p in p_grid:
            if sector == 'goods':
                tau = rt.tau_of_percentile(p, E_p=self.p['E_p'], H_today=self.p['H_today'],
                                          H_100=self.p['H_100'], H_mode=self.p['H_mode'],
                                          kappa=self.p['kappa'], r0=self.p['r0'], r1=self.p['r1'])
            else:
                tau = rt.tau_of_percentile_RD(p, E_p=self.p['E_p'], H_today=self.p['H_today'],
                                             H_100=self.p['H_100'], H_mode=self.p['H_mode'],
                                             kappa=self.p['kappa'], r0=self.p['r0'], r1=self.p['r1'])
            thresholds.append(tau)
        
        return np.array(thresholds)
    
    def build_runtime_efficiencies(self, sector='goods'):
        efficiencies = []
        n_tasks = self.n_tasks_G if sector == 'goods' else self.n_tasks_R
        tau_grid = self.tau_G_grid if sector == 'goods' else self.tau_R_grid
        
        for tau in tau_grid:
            iota = rt.iota_runtime_fps(tau, r_tps=self.p['r_tps'], u_fanout=self.p['u_fanout'],
                                       m_cot=self.p['m_cot'], a_ff=self.p['a_ff'], a_att=self.p['a_att'],
                                       L=self.p['L_'], L0=self.p['L0'], theta=self.p['theta'],
                                       k=self.p['k'], f_act=self.p['f_act'])
            eta_bar = 1.0 / iota if iota > 0 else 1e-20
            efficiencies.append(eta_bar)
        
        return np.array(efficiencies)
    
    def get_effective_compute(self):
        return self.S * self.Q
    
    def get_automation_fraction_goods(self):
        C = self.get_effective_compute()
        return hz.A_of_E_CS(C, E_p=self.p['E_p'], H_today=self.p['H_today'],
                           H_100=self.p['H_100'], H_mode=self.p['H_mode'],
                           kappa=self.p['kappa'], A_today=self.p['A_today'],
                           r0=self.p['r0'], r1=self.p['r1'])
    
    def get_automation_fraction_rnd(self):
        C = self.get_effective_compute()
        return hz.A_of_E_CS_RD(C, E_p=self.p['E_p'], H_today=self.p['H_today'],
                              H_100=self.p['H_100'], H_mode=self.p['H_mode'],
                              kappa=self.p['kappa'], A_today=self.p['A_today'],
                              r0=self.p['r0'], r1=self.p['r1'])
    
    def get_automation_index_goods(self):
        # We need to ensure automation doesn't exceed the number of tasks.
        A_frac = self.get_automation_fraction_goods()
        return min(self.n_tasks_G -1, int(A_frac * self.n_tasks_G))
    
    def get_automation_index_rnd(self):
        # We need to ensure automation doesn't exceed the number of tasks.
        A_frac = self.get_automation_fraction_rnd()
        return min(self.n_tasks_R -1, int(A_frac * self.n_tasks_R))
    
    def apply_training_inference_tradeoff(self, eta_bar, tau_task):
        delta = self.p['runtime_training_tradeoff']
        if tau_task <= 0 or self.T <= 0:
            return eta_bar
        ratio = self.T / tau_task
        return eta_bar * (ratio ** delta) if ratio > 1.0 else eta_bar

def compute_ces_aggregator(inputs, betas, psi):
    if abs(psi) < 1e-10:
        return np.prod([x**beta for x, beta in zip(inputs, betas)])
    total = sum(beta * (x**psi) for x, beta in zip(inputs, betas))
    return total**(1.0/psi) if total > 0 else 1e-20

def compute_gwp(state):
    fracs = get_allocation_fractions(state)
    
    K_G = fracs['F_K_G'] * state.K
    L_G_avail = (state.L - state.U) * fracs['F_L_G']
    C_eff = state.get_effective_compute()
    C_G_total = fracs['F_C_G'] * C_eff
    
    A_idx_G = state.get_automation_index_goods()
    
    L_alloc, C_alloc = allocate_intraperiod(state, L_G_avail, C_G_total, A_idx_G, 'goods')
    
    T_inputs = [state.beta_G_0 * C_alloc[0]**state.p['labour_substitution_goods']]
    for i in range(state.n_tasks_G):
        eta_eff = state.apply_training_inference_tradeoff(state.eta_G_grid[i], state.tau_G_grid[i])
        T_i = L_alloc[i] + eta_eff * C_alloc[i+1]
        T_inputs.append(state.beta_G_1 * T_i**state.p['labour_substitution_goods'])
    
    CogC_G = (sum(T_inputs))**(1.0/state.p['labour_substitution_goods'])
    
    rho_G = state.p['capital_substitution_goods']
    gwp = state.TFP_goods * (state.alpha_G * K_G**rho_G + (1 - state.alpha_G) * CogC_G**rho_G)**(1.0/rho_G)
    
    return max(gwp, 1e-10)

def compute_rnd_output_hardware(state):
    fracs = get_allocation_fractions(state)
    
    K_H = fracs['F_K_H'] * state.K
    L_H_avail = (state.L - state.U) * fracs['F_L_H']
    C_eff = state.get_effective_compute()
    C_H_total = fracs['F_C_H'] * C_eff
    
    A_idx_R = state.get_automation_index_rnd()
    
    L_alloc, C_alloc = allocate_intraperiod(state, L_H_avail, C_H_total, A_idx_R, 'rnd')
    
    T_inputs = [state.beta_R_0 * C_alloc[0]**state.p['labour_substitution_rnd']]
    for i in range(state.n_tasks_R):
        eta_eff = state.apply_training_inference_tradeoff(state.eta_R_grid[i], state.tau_R_grid[i])
        T_i = L_alloc[i] + eta_eff * C_alloc[i+1]
        T_inputs.append(state.beta_R_1 * T_i**state.p['labour_substitution_rnd'])
    
    CogC_H = (sum(T_inputs))**(1.0/state.p['labour_substitution_rnd'])
    
    rho_H = state.p['capital_substitution_goods']
    R_H = state.TFP_rnd * (state.alpha_H * K_H**rho_H + (1 - state.alpha_H) * CogC_H**rho_H)**(1.0/rho_H)
    
    return max(R_H, 1e-20)

def compute_rnd_output_software(state):
    fracs = get_allocation_fractions(state)
    
    F_C_exp = fracs['F_C_exp']
    Q_exp = F_C_exp * state.Q
    
    L_S_avail = (state.L - state.U) * fracs['F_L_S']
    C_eff = state.get_effective_compute()
    C_S_total = fracs['F_C_S'] * C_eff
    
    A_idx_R = state.get_automation_index_rnd()
    
    L_alloc, C_alloc = allocate_intraperiod(state, L_S_avail, C_S_total, A_idx_R, 'rnd')
    
    T_inputs = [state.beta_R_0 * C_alloc[0]**state.p['labour_substitution_rnd']]
    for i in range(state.n_tasks_R):
        eta_eff = state.apply_training_inference_tradeoff(state.eta_R_grid[i], state.tau_R_grid[i])
        T_i = L_alloc[i] + eta_eff * C_alloc[i+1]
        T_inputs.append(state.beta_R_1 * T_i**state.p['labour_substitution_rnd'])
    
    CogC_S = (sum(T_inputs))**(1.0/state.p['labour_substitution_rnd'])
    
    rho_S = state.p['capital_substitution_goods']
    zeta = state.p['research_experiments_substitution_software']
    R_S = state.TFP_rnd * (state.alpha_S * Q_exp**(zeta*rho_S) + (1 - state.alpha_S) * CogC_S**rho_S)**(1.0/rho_S)
    
    return max(R_S, 1e-20)

def allocate_intraperiod(state, L_total, C_total, A_idx, sector='goods'):
    n_tasks = state.n_tasks_G if sector == 'goods' else state.n_tasks_R
    psi = state.p['labour_substitution_goods'] if sector == 'goods' else state.p['labour_substitution_rnd']
    eta_grid = state.eta_G_grid if sector == 'goods' else state.eta_R_grid
    tau_grid = state.tau_G_grid if sector == 'goods' else state.tau_R_grid
    beta_1 = state.beta_G_1 if sector == 'goods' else state.beta_R_1

    def objective(x):
        L_alloc = x[:n_tasks]
        C_alloc_tasks = x[n_tasks:]
        
        total_output = 0
        for i in range(n_tasks):
            eta_eff = state.apply_training_inference_tradeoff(eta_grid[i], tau_grid[i])
            T_i = L_alloc[i] + eta_eff * C_alloc_tasks[i]
            if T_i > 0:
                total_output += beta_1 * (T_i ** psi)
        return -total_output

    x0 = np.concatenate([
        np.full(n_tasks, L_total / n_tasks if n_tasks > 0 else 0),
        np.full(n_tasks, C_total / n_tasks if n_tasks > 0 else 0)
    ])

    bounds = [(0, L_total) for _ in range(n_tasks)] + [(0, C_total) for _ in range(n_tasks)]

    cons = [
        {'type': 'eq', 'fun': lambda x: np.sum(x[:n_tasks]) - L_total},
        {'type': 'eq', 'fun': lambda x: np.sum(x[n_tasks:]) - C_total}
    ]

    res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons, options={'maxiter': 50})

    L_alloc_opt = res.x[:n_tasks]
    C_alloc_tasks_opt = res.x[n_tasks:]
    
    C_alloc_final = np.zeros(n_tasks + 1)
    C_alloc_final[1:] = C_alloc_tasks_opt
    
    return L_alloc_opt, C_alloc_final

def get_allocation_fractions(state):
    # Effective Compute Allocation
    b_C_logits = np.array([
        state.b_C_T, 
        state.b_C_S, 
        state.b_C_H, 
        state.b_C_exp, 
        0.0
    ])
    e_b_C = np.exp(b_C_logits - np.max(b_C_logits))
    norm_C = np.sum(e_b_C)
    F_C_T, F_C_S, F_C_H, F_C_exp, F_C_G = e_b_C / norm_C

    # Labor Allocation
    b_L_logits = np.array([state.b_L_S, state.b_L_H, 0.0])
    e_b_L = np.exp(b_L_logits - np.max(b_L_logits))
    norm_L = np.sum(e_b_L)
    F_L_S, F_L_H, F_L_G = e_b_L / norm_L
    
    # Capital Allocation
    b_K_logits = np.array([state.b_K_H, 0.0])
    e_b_K = np.exp(b_K_logits - np.max(b_K_logits))
    norm_K = np.sum(e_b_K)
    F_K_H, F_K_G = e_b_K / norm_K

    F_C = np.exp(state.b_F_C)

    return {
        'F_C_T': F_C_T, 'F_C_S': F_C_S, 'F_C_H': F_C_H, 'F_C_G': F_C_G, 'F_C_exp': F_C_exp,
        'F_L_S': F_L_S, 'F_L_H': F_L_H, 'F_L_G': F_L_G,
        'F_K_H': F_K_H, 'F_K_G': F_K_G,
        'F_C': F_C
    }

def compute_derivatives(state, dt):
    p = state.p
    
    gwp = compute_gwp(state)
    R_H = compute_rnd_output_hardware(state)
    R_S = compute_rnd_output_software(state)
    
    fracs = get_allocation_fractions(state)
    
    dL = p['labour_growth'] * state.L
    dTFP_goods = p['tfp_growth'] * state.TFP_goods
    dTFP_rnd = p['tfp_growth'] * state.TFP_rnd
    
    dK = p['investment_rate'] * gwp - p['capital_depreciation'] * state.K
    
    H_delayed = state.hardware_history[0] if len(state.hardware_history) > 0 else state.H
    dQ = fracs['F_C'] * gwp * H_delayed - p['compute_depreciation'] * state.Q
    
    p_lambda = p['rnd_parallelization_penalty']
    dQ_H = (R_H ** p_lambda)
    dQ_S = (R_S ** p_lambda)
    
    r_H = p['hardware_returns']
    r_S = p['software_returns']
    
    U_H = p['hardware_performance_ceiling']
    U_S = p['software_ceiling']
    H_0 = 1.0
    S_0 = p['initial_software']
    
    P_H = math.log(U_H / state.H) / math.log(U_H / H_0) if state.H < U_H else 1e-10
    P_S = math.log(U_S / state.S) / math.log(U_S / S_0) if state.S < U_S else 1e-10
    
    g_Q_H = dQ_H / state.Q_H if state.Q_H > 0 else 0
    g_Q_S = dQ_S / state.Q_S if state.Q_S > 0 else 0
    
    g_H = r_H * P_H * g_Q_H
    g_S = r_S * P_S * g_Q_S
    
    dH = g_H * state.H
    dS = g_S * state.S
    
    C_eff = state.get_effective_compute()
    dT = fracs['F_C_T'] * C_eff
    
    db_C_T = (math.log(p['base_growth_frac_compute_training']) / dt)
    db_C_S = (math.log(p['base_growth_frac_compute_software_rnd']) / dt)
    db_C_H = (math.log(p['base_growth_frac_compute_hardware_rnd']) / dt)
    db_C_exp = (math.log(p['base_growth_frac_compute_experiments']) / dt)
    db_F_C = (math.log(p['base_growth_frac_gwp_compute']) / dt)
    db_L_S = (math.log(p['base_growth_frac_labour_software_rnd']) / dt)
    db_L_H = (math.log(p['base_growth_frac_labour_hardware_rnd']) / dt)
    db_K_H = (math.log(p['base_growth_frac_capital_hardware_rnd']) / dt)
    
    A_G_current = state.get_automation_fraction_goods()
    displaced = compute_displacement(state, A_G_current)
    redeployed = p['redeployment_rate'] * displaced
    h_t = p['job_finding_base_rate'] * math.exp(-p['scarring_lambda'] * (state.U / max(state.L, 1)))
    hires = h_t * state.U
    
    new_entrants = state.L * p['labour_growth'] * dt
    dU = max(0, displaced - redeployed - hires) + new_entrants
    
    return {
        'dQ': dQ, 'dS': dS, 'dH': dH, 'dK': dK, 'dL': dL,
        'dTFP_goods': dTFP_goods, 'dTFP_rnd': dTFP_rnd,
        'dU': dU, 'dQ_H': dQ_H, 'dQ_S': dQ_S, 'dT': dT,
        'db_C_T': db_C_T, 'db_C_S': db_C_S, 'db_C_H': db_C_H,
        'db_C_exp': db_C_exp, 'db_F_C': db_F_C,
        'db_L_S': db_L_S, 'db_L_H': db_L_H, 'db_K_H': db_K_H,
        'gwp': gwp
    }

def compute_displacement(state, A_current):
    p = state.p
    
    freed_G = np.sum(np.maximum(0, state.L_alloc_G_prev - state.L_alloc_G))
    freed_R = np.sum(np.maximum(0, state.L_alloc_R_prev - state.L_alloc_R))
    freed_total = freed_G + freed_R
    
    delta_auto = A_current - state.A_frac_G_prev
    k1 = p['displacement_k_unemployment']
    k2 = p['displacement_mid_unemployment']
    disp_frac = 1.0 / (1.0 + math.exp(-k1 * (delta_auto - k2)))
    
    return disp_frac * freed_total

def step_simulation(state, dt):
    fracs = get_allocation_fractions(state)
    
    L_G_avail = (state.L - state.U) * fracs['F_L_G']
    C_G_total = state.get_effective_compute() * fracs['F_C_G']
    A_idx_G = state.get_automation_index_goods()
    state.L_alloc_G, _ = allocate_intraperiod(state, L_G_avail, C_G_total, A_idx_G, 'goods')
    
    L_R_avail = (state.L - state.U) * (fracs['F_L_H'] + fracs['F_L_S'])
    C_R_total = state.get_effective_compute() * (fracs['F_C_H'] + fracs['F_C_S'])
    A_idx_R = state.get_automation_index_rnd()
    state.L_alloc_R, _ = allocate_intraperiod(state, L_R_avail, C_R_total, A_idx_R, 'rnd')

    derivs = compute_derivatives(state, dt)
    
    state.Q += derivs['dQ'] * dt
    state.S += derivs['dS'] * dt
    state.H += derivs['dH'] * dt
    state.K += derivs['dK'] * dt
    state.L += derivs['dL'] * dt
    state.TFP_goods += derivs['dTFP_goods'] * dt
    state.TFP_rnd += derivs['dTFP_rnd'] * dt
    state.U += derivs['dU'] * dt
    state.Q_H += derivs['dQ_H'] * dt
    state.Q_S += derivs['dQ_S'] * dt
    state.T += derivs['dT'] * dt
    
    state.b_C_T += derivs['db_C_T'] * dt
    state.b_C_S += derivs['db_C_S'] * dt
    state.b_C_H += derivs['db_C_H'] * dt
    state.b_C_exp += derivs['db_C_exp'] * dt
    state.b_F_C += derivs['db_F_C'] * dt
    state.b_L_S += derivs['db_L_S'] * dt
    state.b_L_H += derivs['db_L_H'] * dt
    state.b_K_H += derivs['db_K_H'] * dt
    
    state.Q = max(state.Q, 1e10)
    state.S = max(state.S, 0.1)
    state.H = max(state.H, 0.1)
    state.K = max(state.K, 1e10)
    state.L = max(state.L, 1e6)
    state.U = max(0, min(state.U, state.L * 0.99))
    state.T = max(state.T, 1e20)
    
    state.hardware_history.append(state.H)
    
    state.L_alloc_G_prev = state.L_alloc_G.copy()
    state.L_alloc_R_prev = state.L_alloc_R.copy()
    state.A_frac_G_prev = state.get_automation_fraction_goods()

    return derivs['gwp']

def run_simulation(params_file='params.json'):
    import os
    if not os.path.isabs(params_file):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        params_file = os.path.join(script_dir, params_file)
    
    with open(params_file, 'r') as f:
        params = json.load(f)
    
    state = EconomicState(params)
    
    t_0 = params['t_0']
    t_cap = params['t_cap']
    dt = params['time_step_years']
    
    n_steps = int((t_cap - t_0) / dt)
    
    times = []
    gwps = []
    largest_runs = []
    unemployment_rates = []
    automation_fracs = []
    
    t = t_0
    for step in range(n_steps):
        gwp = step_simulation(state, dt)
        
        times.append(t)
        gwps.append(gwp)
        largest_runs.append(state.T)
        unemployment_rates.append(state.U / state.L if state.L > 0 else 0)
        automation_fracs.append(state.get_automation_fraction_goods())
        
        t += dt
        
        if step % 10 == 0:
            print(f"Year {t:.1f}: GWP={gwp:.2e}, Training={state.T:.2e}, Unemployment={unemployment_rates[-1]*100:.2f}%, Automation={automation_fracs[-1]*100:.2f}%")
    
    return {
        'times': np.array(times),
        'gwps': np.array(gwps),
        'largest_runs': np.array(largest_runs),
        'unemployment_rates': np.array(unemployment_rates),
        'automation_fracs': np.array(automation_fracs)
    }

def plot_results(results):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    ax = axes[0, 0]
    ax.plot(results['times'], results['gwps'])
    ax.set_xlabel('Year')
    ax.set_ylabel('GWP ($)')
    ax.set_title('Gross World Product')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    ax = axes[0, 1]
    ax.plot(results['times'], results['largest_runs'])
    ax.set_xlabel('Year')
    ax.set_ylabel('Training FLOP')
    ax.set_title('Largest Training Run')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 0]
    ax.plot(results['times'], results['unemployment_rates'] * 100)
    ax.set_xlabel('Year')
    ax.set_ylabel('Unemployment Rate (%)')
    ax.set_title('Unemployment Rate')
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 1]
    ax.plot(results['times'], results['automation_fracs'] * 100)
    ax.set_xlabel('Year')
    ax.set_ylabel('Automation (%)')
    ax.set_title('Economic Automation Fraction')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('simulation_results.png', dpi=150)
    plt.show()

if __name__ == "__main__":
    results = run_simulation('params.json')
    plot_results(results) 