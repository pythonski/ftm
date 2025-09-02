import numpy as np


def odds_to_probs(o):
  """ Stable implementation of conversion between odds and probs
  """
  if o < 1e-10:
    p = o
    p_not = 1.-p
  elif o > 1e10:
    p = 1 - 1/o
    p_not = 1/o
  else:
    p = 1/(1+1/o)
    p_not = 1.-p

  assert 0. <= p <= 1., f"o = {o}, p = {p}"
  assert 0. <= p_not <= 1., f"o = {o}, p_not = {p_not}"
  if o > 0:
    assert np.abs(p/p_not / o - 1.) < 1e-4
  return p, p_not


def ces_production_function(inputs, alphas, rho, tfp=1):
  return tfp*np.sum(alphas*(inputs**rho) / alphas.sum())**(1./rho)


def nested_ces_production_function(
  capital, cognitive_inputs,
  outer_weights, inner_weights,
  outer_rho, inner_rho,
  tfp=1):

  cognitive_output = ces_production_function(
    cognitive_inputs,
    inner_weights,
    inner_rho
  )

  production = tfp*ces_production_function(
    np.array([capital, cognitive_output]),
    outer_weights,
    outer_rho
  )

  return production


def adjust_task_weights(
    capital,
    labour_task_input,
    compute_task_input,
    task_compute_to_labour_ratio,
    capital_substitution,
    labour_substitution,
    capital_to_cognitive_share_ratio,
    compute_to_labour_share_ratio,
  ):
  """ Computes the task weights that would result in a
      target capital_to_labour_share_ratio and compute_to_labour_share_ratio of the economy
  """

  task_input = \
    labour_task_input + \
    task_compute_to_labour_ratio*compute_task_input

  labour_share = np.sum(
    labour_task_input * \
    task_input**(labour_substitution-1)
  )

  compute_share = np.sum(
    task_compute_to_labour_ratio * \
    compute_task_input * \
    task_input**(labour_substitution-1)
  )

  assert np.all(compute_task_input[1:] == 0.)
  assert labour_task_input[0] == 0.
  compute_to_labour_task_weight_ratio = \
    compute_to_labour_share_ratio * labour_share / compute_share

  compute_task_weight, labour_task_weight = \
    odds_to_probs(compute_to_labour_task_weight_ratio)

  n_labour_tasks = len(labour_task_input)-1
  inner_task_weights = \
    np.array([compute_task_weight] +
             [labour_task_weight for i in range(n_labour_tasks)]
             )

  cognitive_input = \
    ces_production_function(
      task_input,
      inner_task_weights,
      labour_substitution
    )

  capital_share = capital**capital_substitution
  cognitive_share = cognitive_input**capital_substitution

  capital_to_cognitive_task_weight_ratio = \
    capital_to_cognitive_share_ratio * cognitive_share / capital_share

  capital_task_weight, cognitive_task_weight = \
    odds_to_probs(capital_to_cognitive_task_weight_ratio)
  outer_task_weights = np.array([capital_task_weight, cognitive_task_weight])

  return outer_task_weights, inner_task_weights


def compute_shares(
        capital,
        labour_task_input,
        compute_task_input,
        capital_task_weights,
        labour_task_weights,
        task_compute_to_labour_ratio,
        capital_substitution,
        labour_substitution,
    ):

  task_input = \
    labour_task_input + \
    compute_task_input*task_compute_to_labour_ratio

  cognitive_input = \
    ces_production_function(
      task_input,
      labour_task_weights,
      labour_substitution
    )

  capital_task_weight = capital_task_weights[0]
  cognitive_task_weight = capital_task_weights[1]

  capital_share = capital_task_weight*capital**capital_substitution
  cognitive_share = cognitive_task_weight*cognitive_input**capital_substitution

  sum_val = capital_share + cognitive_share
  capital_share /= sum_val
  cognitive_share /= sum_val

  labour_share = np.sum(labour_task_weights \
                 * labour_task_input \
                 * task_input**(labour_substitution-1))

  compute_share = np.sum(labour_task_weights \
                  * compute_task_input*task_compute_to_labour_ratio \
                  * task_input**(labour_substitution-1))

  sum_val = labour_share + compute_share
  labour_share /= sum_val
  compute_share /= sum_val

  labour_share *= cognitive_share
  compute_share *= cognitive_share

  return capital_share, cognitive_share, labour_share, compute_share


def solve_allocation(L, C, β, ρ, η, AT):
  """
  Solve the input allocation problem for
  L = Labour budget
  C = Compute budget
  β = task weights
  ρ = labour / capital substitution parameter
  η = compute / labour substitution ratio
  AT = number of automatable tasks

  See description of solution at the end of the notebook
  We assume that
    * η is monotonically decreasing on its index.
    * task 0 is automatable
  """

  assert np.all(np.diff(η) <= 0.)
  assert AT > 0

  N = len(β)
  σ = 1. / (1.-ρ)

  sums_β = np.zeros(N + 1)
  sums_β[:-1] = np.cumsum(β[::-1]**σ)[::-1]

  sums_β_η = np.zeros(N + 1)
  sums_β_η[1:] = np.cumsum(β[:]**σ * η[:]**(σ-1))

  for I in range(AT):
    labour_input_task = np.zeros(N)
    compute_input_task = np.zeros(N)

    A = η[I]**σ * sums_β[I]
    B = sums_β_η[I]
    compute_input_task[I] =\
      (C*A - L*B) / (A + η[I]*B)

    labour_input_task[I] =\
      (L + η[I]*compute_input_task[I]) \
      * (β[I]**σ / sums_β[I]) \
      - η[I]*compute_input_task[I]

    if labour_input_task[I] >= 0:
      labour_input_task[I+1:] =\
        (L + η[I]*compute_input_task[I]) \
        * (β[I+1:]**σ / sums_β[I])

      Z = sums_β_η[I+1]
      compute_input_task[:I] =\
        (C + labour_input_task[I]/η[I]) \
        * β[:I]**σ * η[:I]**(σ-1) / Z

      if I > 0 and compute_input_task[I] < 0:
        compute_input_task[I:] = 0
        compute_input_task[:I] =\
          C \
          * β[:I]**σ * η[:I]**(σ-1) / sums_β_η[I]

        labour_input_task[:I] = 0
        labour_input_task[I:] =\
          L \
          * (β[I:]**σ / sums_β[I])

      break
  else:
    I = AT-1

    labour_input_task = np.zeros(N)
    compute_input_task = np.zeros(N)

    Z = sums_β_η[I+1]
    compute_input_task[:I+1] =\
      C * β[:I+1]**σ * η[:I+1]**(σ-1) / Z

    labour_input_task[I] = 0

    labour_input_task[I+1:] =\
      L * (β[I+1:]**σ / sums_β[I+1])

  if np.all(labour_input_task==0):
    labour_input_task[-1] = L

  return labour_input_task, compute_input_task 