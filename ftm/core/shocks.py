import os
import numpy as np
import pandas as pd


def load_shocks(shocks):
  if shocks is None:
    return []
  if isinstance(shocks, str):
    if os.path.isfile(shocks):
      df = pd.read_csv(shocks)
      return df.to_dict(orient='records')
    raise ValueError(f"Shocks file '{shocks}' not found")
  if isinstance(shocks, list):
    return shocks
  raise TypeError("'shocks' must be None, a CSV path or a list of dictionaries")


def apply_shocks(model, t_idx):
  if not model.shocks:
    return
  if not hasattr(model, '_shocks_applied'):
    model._shocks_applied = set()
  t_year = model.index_to_time(t_idx)
  for shock in model.shocks:
    name = str(shock.get('name', '')).strip()
    year = shock.get('year')
    enabled = shock.get('enabled', False)
    if not enabled:
      continue
    if name in model._shocks_applied:
      continue
    if year is not None and t_year >= year:
      apply_shock(model, shock)
      model._shocks_applied.add(name)


def apply_shock(model, shock):
  name_lc = str(shock.get('name', '')).lower()
  print("Applying shock: ", name_lc)

  if 'algorithmic' in name_lc:
    ooms = float(shock.get('ooms'))
    factor = 10 ** (-ooms)

    old_training_goods = model.automation_training_flops_goods.copy()
    old_training_rnd   = model.automation_training_flops_rnd.copy()

    model.full_automation_requirements_training *= factor

    software_multiplier = shock.get('software_multiplier', 1.0)
    model.software_returns *= software_multiplier

    model.process_automation_costs()

    try:
      import matplotlib.pyplot as plt
      from ftm.core.utils import get_option

      plot_dir = get_option('plot_dir', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'plots')))
      os.makedirs(plot_dir, exist_ok=True)

      def _plot_curve(old, new, fname, title):
        idx = np.arange(len(old))
        plt.figure(figsize=(10, 6))
        plt.plot(idx, old, label='Before shock')
        plt.plot(idx, new, label='After shock')
        plt.yscale('log')
        plt.xlabel('Task index')
        plt.ylabel('Training FLOPs')
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, fname), dpi=300, bbox_inches='tight')
        plt.close()

      import re
      title_attr = getattr(model, 'title', None)
      if title_attr:
        safe_title = re.sub(r'[\W]+', '_', title_attr)
      else:
        safe_title = 'plots'
      plot_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', safe_title))
      os.makedirs(plot_dir, exist_ok=True)

      idx = np.arange(len(old_training_goods))

      plt.figure(figsize=(10, 6))
      plt.plot(idx, old_training_goods, color='blue')
      plt.yscale('log'); plt.xlabel('Task index'); plt.ylabel('Training FLOPs')
      plt.title('Automation training FLOPs – GOODS (before shock)')
      plt.tight_layout()
      plt.savefig(os.path.join(plot_dir, 'automation_thresholds_before.png'), dpi=300, bbox_inches='tight')
      plt.close()

      plt.figure(figsize=(10, 6))
      plt.plot(idx, model.automation_training_flops_goods, color='green')
      plt.yscale('log'); plt.xlabel('Task index'); plt.ylabel('Training FLOPs')
      plt.title('Automation training FLOPs – GOODS (after shock)')
      plt.tight_layout()
      plt.savefig(os.path.join(plot_dir, 'automation_thresholds_after.png'), dpi=300, bbox_inches='tight')
      plt.close()
    except Exception as e:
      print(f"[Shock-plot] Warning: failed to save automation-threshold plot: {e}")

    print(f"[Shock] Algorithmic breakthrough applied in year {shock.get('year')}: training requirements ÷10^{ooms}, software returns ×{software_multiplier}. Threshold plots saved to '{plot_dir}'.")
  else:
    print(f"[Shock] Unrecognised shock '{shock.get('name')}', no action taken.") 