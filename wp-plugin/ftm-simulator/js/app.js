(function () {
  const root = document.getElementById('ftm-simulator-root');
  if (!root) return;

  const apiBase = (window.ftmSimulatorSettings && window.ftmSimulatorSettings.apiBase) || root.getAttribute('data-api-base') || 'http://127.0.0.1:5000';

  const el = {
    scenarioSelect: document.getElementById('ftm-scenario-select'),
    uploadInput: document.getElementById('ftm-upload-input'),
    runBtn: document.getElementById('ftm-run-btn'),
    plots: {
      gwp: document.getElementById('ftm-plot-gwp'),
      automation: document.getElementById('ftm-plot-automation'),
      ltr: document.getElementById('ftm-plot-ltr'),
      unemp: document.getElementById('ftm-plot-unemployment'),
    }
  };

  const PLOT_HEIGHT = 360;
  // Ensure container elements have adequate height for visibility
  try {
    el.plots.gwp.style.height = PLOT_HEIGHT + 'px';
    el.plots.automation.style.height = PLOT_HEIGHT + 'px';
    el.plots.ltr.style.height = PLOT_HEIGHT + 'px';
    el.plots.unemp.style.height = PLOT_HEIGHT + 'px';
  } catch (_) {}

  const state = {
    years: [],
    scenarios: {}, // default scenarios
    userScenarios: {}, // user-added scenarios
    selectedScenarios: new Set(),
    pendingUpload: null,
    colorByScenario: {},
    colorPalette: [
      '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
      '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
      '#bcbd22', '#17becf'
    ]
  };

  function assignColors() {
    const keys = Object.keys(state.scenarios).concat(Object.keys(state.userScenarios));
    let i = 0;
    for (const key of keys) {
      if (!state.colorByScenario[key]) {
        state.colorByScenario[key] = state.colorPalette[i % state.colorPalette.length];
        i++;
      }
    }
  }

  function createCheckbox(key, label) {
    const id = `ftm-sel-${key}`;
    const wrapper = document.createElement('label');
    wrapper.style.display = 'inline-flex';
    wrapper.style.alignItems = 'center';
    wrapper.style.gap = '6px';

    const input = document.createElement('input');
    input.type = 'checkbox';
    input.id = id;
    input.value = key;
    input.checked = state.selectedScenarios.has(key);
    input.addEventListener('change', () => {
      if (input.checked) state.selectedScenarios.add(key);
      else state.selectedScenarios.delete(key);
      renderPlots();
    });

    const colorDot = document.createElement('span');
    colorDot.style.display = 'inline-block';
    colorDot.style.width = '10px';
    colorDot.style.height = '10px';
    colorDot.style.borderRadius = '50%';
    colorDot.style.background = state.colorByScenario[key] || '#000';

    const text = document.createElement('span');
    text.textContent = label;

    wrapper.appendChild(input);
    wrapper.appendChild(colorDot);
    wrapper.appendChild(text);
    return wrapper;
  }

  function rebuildScenarioSelector() {
    el.scenarioSelect.innerHTML = '';
    const all = Object.assign({}, state.scenarios, state.userScenarios);
    for (const [key, obj] of Object.entries(all)) {
      const label = obj.label || key;
      const cb = createCheckbox(key, label);
      el.scenarioSelect.appendChild(cb);
    }
  }

  function tracesForScenario(key, data, opts) {
    const color = state.colorByScenario[key] || '#000';
    const dashSecondary = 'dot';
    const label = data.label || key;
    const years = state.years;

    const traces = {
      gwp: [{
        x: years,
        y: data.GWP || [],
        name: `GWP - ${label}`,
        mode: 'lines',
        line: { color }
      }],
      automation: [
        {
          x: years,
          y: data.Goods_Automation || [],
          name: `Goods Auto - ${label}`,
          mode: 'lines',
          line: { color }
        },
        {
          x: years,
          y: data.RND_Automation || [],
          name: `R&D Auto - ${label}`,
          mode: 'lines',
          line: { color, dash: dashSecondary }
        }
      ],
      ltr: [{
        x: years,
        y: data.Largest_Training_Run || [],
        name: `Largest Training Run - ${label}`,
        mode: 'lines',
        line: { color }
      }],
      unemp: [{
        x: years,
        y: data.Unemployment_Rate || [],
        name: `Unemployment - ${label}`,
        mode: 'lines',
        line: { color }
      }]
    };

    return traces;
  }

  function renderPlots() {
    const selected = Array.from(state.selectedScenarios);
    const all = Object.assign({}, state.scenarios, state.userScenarios);

    const traces = { gwp: [], automation: [], ltr: [], unemp: [] };

    for (const key of selected) {
      const data = all[key];
      if (!data) continue;
      const t = tracesForScenario(key, data, {});
      traces.gwp.push(...t.gwp);
      traces.automation.push(...t.automation);
      traces.ltr.push(...t.ltr);
      traces.unemp.push(...t.unemp);
    }

    const minYear = (state.years && state.years.length) ? state.years[0] : 2025;
    const xRange = [minYear, 2037];

    const commonLayout = {
      height: PLOT_HEIGHT,
      margin: { l: 60, r: 20, t: 40, b: 50 },
      legend: { orientation: 'h' }
    };
    const commonConfig = { responsive: true, displayModeBar: false };

    const layoutGWP = Object.assign({}, commonLayout, {
      title: 'Global World Product (GWP)',
      xaxis: { range: xRange },
      yaxis: { type: 'log' }
    });
    const layoutAutomation = Object.assign({}, commonLayout, {
      title: 'Automation Levels (Goods + R&D)',
      xaxis: { range: xRange },
      yaxis: { type: 'linear', rangemode: 'tozero' }
    });
    const layoutLTR = Object.assign({}, commonLayout, {
      title: 'Largest Training Run',
      xaxis: { range: xRange },
      yaxis: { type: 'log' }
    });
    const layoutUnemp = Object.assign({}, commonLayout, {
      title: 'Unemployment Rate',
      xaxis: { range: xRange },
      yaxis: { type: 'linear', rangemode: 'tozero' }
    });

    Plotly.react(el.plots.gwp, traces.gwp, layoutGWP, commonConfig);
    Plotly.react(el.plots.automation, traces.automation, layoutAutomation, commonConfig);
    Plotly.react(el.plots.ltr, traces.ltr, layoutLTR, commonConfig);
    Plotly.react(el.plots.unemp, traces.unemp, layoutUnemp, commonConfig);
  }

  async function fetchOverlay() {
    const res = await fetch(`${apiBase}/api/overlay_data`);
    if (!res.ok) throw new Error('Failed to load overlay data');
    const json = await res.json();
    state.years = json.years || [];
    state.scenarios = json.scenarios || {};
    state.userScenarios = json.user_scenarios || {};

    // Default select all base scenarios if first load
    if (state.selectedScenarios.size === 0) {
      const baseKeys = ['plateau', 'big_ai', 'race', 'take_off'];
      const present = Object.keys(state.scenarios);
      for (const k of baseKeys) if (present.includes(k)) state.selectedScenarios.add(k);
      // Add any remaining scenarios
      for (const key of present) state.selectedScenarios.add(key);
    }

    assignColors();
    rebuildScenarioSelector();
    renderPlots();
  }

  async function uploadModel(file) {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`${apiBase}/api/upload_model`, {
      method: 'POST',
      body: form
    });
    if (!res.ok) throw new Error('Upload failed');
    const json = await res.json();
    return json; // {status, id, title}
  }

  async function runModel(id) {
    const res = await fetch(`${apiBase}/api/run_model`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id })
    });
    if (!res.ok) throw new Error('Run failed');
    const json = await res.json();
    return json; // {status, title, scenario}
  }

  // Wire upload & run
  el.uploadInput.addEventListener('change', async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    el.runBtn.disabled = true;
    try {
      const up = await uploadModel(file);
      state.pendingUpload = up; // {id, title}
      el.runBtn.disabled = false;
      el.runBtn.textContent = `Run (${up.title || 'Custom'})`;
    } catch (err) {
      console.error(err);
      alert('Upload failed. Please ensure a valid JSON file.');
      state.pendingUpload = null;
      el.runBtn.disabled = true;
      el.runBtn.textContent = 'Run';
    }
  });

  el.runBtn.addEventListener('click', async () => {
    if (!state.pendingUpload || !state.pendingUpload.id) return;
    el.runBtn.disabled = true;
    try {
      const res = await runModel(state.pendingUpload.id);
      const key = res.title || `Scenario-${Date.now()}`;
      state.userScenarios[key] = Object.assign({}, res.scenario, { label: key });
      assignColors();
      // Add to selected scenarios by default
      state.selectedScenarios.add(key);
      rebuildScenarioSelector();
      renderPlots();
      // Reset controls
      state.pendingUpload = null;
      el.uploadInput.value = '';
      el.runBtn.textContent = 'Run';
    } catch (err) {
      console.error(err);
      alert('Run failed.');
    } finally {
      el.runBtn.disabled = false;
    }
  });

  // Initial load
  fetchOverlay().catch((err) => {
    console.error(err);
    alert('Failed to initialize dashboard. Is the API running?');
  });
})();
