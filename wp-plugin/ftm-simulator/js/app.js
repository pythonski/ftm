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
    },
    slidersContainer: document.getElementById('ftm-sliders-container')
  };

  const PLOT_HEIGHT = 360;
  try {
    el.plots.gwp.style.height = PLOT_HEIGHT + 'px';
    el.plots.automation.style.height = PLOT_HEIGHT + 'px';
    el.plots.ltr.style.height = PLOT_HEIGHT + 'px';
    el.plots.unemp.style.height = PLOT_HEIGHT + 'px';
  } catch (_) {}

  const state = {
    years: [],
    scenarios: {},
    userScenarios: {},
    scenarioParameters: {},
    userParameters: {},
    selectedScenarios: new Set(),
    pendingUpload: null,
    colorByScenario: {},
    colorPalette: [
      '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
      '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
      '#bcbd22', '#17becf'
    ]
  };

  const PARAMETER_CONFIGS = {
    full_automation_requirements_training: {
      label: 'AGI training requirements',
      help: true,
      range: { min: 32, max: 42, step: 1 },
      type: 'scientific',
      format: (val) => formatSci(val)
    },
    full_automation_requirements_runtime: {
      label: 'AGI runtime requirements',
      range: { min: 15, max: 22, step: 1 },
      type: 'scientific',
      format: (val) => formatSci(val)
    },
    flop_gap_training: {
      label: 'FLOP gap training',
      range: { min: 0, max: 12, step: 1 },
      type: 'scientific',
      format: (val) => formatSci(val)
    },
    flop_gap_runtime: {
      label: 'FLOP gap runtime',
      range: { min: 0, max: 4, step: 1 },
      type: 'scientific',
      format: (val) => formatSci(val)
    },
    hardware_returns: {
      label: 'Hardware returns',
      range: { min: 0, max: 5, step: 0.1 },
      type: 'linear',
      format: (val) => val.toFixed(1)
    },
    software_returns: {
      label: 'Software returns',
      range: { min: 0, max: 5, step: 0.1 },
      type: 'linear',
      format: (val) => val.toFixed(1)
    },
    gamma_data: {
      label: 'Data production curvature',
      range: { min: 0, max: 1, step: 0.01 },
      type: 'linear',
      format: (val) => val.toFixed(2)
    }
  };

  function formatSci(x) {
    if (!Number.isFinite(x) || x === 0) return String(x);
    const exp = Math.floor(Math.log10(Math.abs(x)));
    const coeff = Math.round(x / Math.pow(10, exp));
    return `${coeff}e${exp}`;
  }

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
      rebuildSliders();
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

  // Scientific slider mapping with coefficients 1..9 per exponent step
  function scientificMaxPos(config) {
    const expCount = (config.range.max - config.range.min + 1);
    return expCount * 9 - 1; // 9 coefficients per exponent
  }

  function valueToSliderPos(value, config) {
    if (config.type === 'scientific') {
      if (!Number.isFinite(value) || value <= 0) return 0;
      let exp = Math.floor(Math.log10(value));
      let coeff = Math.round(value / Math.pow(10, exp));
      if (coeff <= 0) coeff = 1;
      if (coeff >= 10) {
        // roll over to next exponent as 10eN == 1e(N+1)
        exp += 1;
        coeff = 1;
      }
      const expIdx = Math.max(0, Math.min(exp - config.range.min, (config.range.max - config.range.min)));
      const coeffIdx = Math.max(0, Math.min(coeff - 1, 8)); // 0..8 for 1..9
      return expIdx * 9 + coeffIdx;
    } else {
      return Math.round((value - config.range.min) / config.range.step);
    }
  }

  function sliderPosToValue(pos, config) {
    if (config.type === 'scientific') {
      const maxPos = scientificMaxPos(config);
      const p = Math.max(0, Math.min(Number(pos), maxPos));
      const exp = config.range.min + Math.floor(p / 9);
      const coeff = 1 + (p % 9); // 1..9
      return coeff * Math.pow(10, exp);
    } else {
      return config.range.min + pos * config.range.step;
    }
  }

  function buildParameterHeader(config) {
    const header = document.createElement('div');
    header.style.display = 'inline-flex';
    header.style.alignItems = 'center';
    header.style.gap = '6px';
    header.style.margin = '8px 0 4px 0';
    header.style.fontWeight = 'bold';
    header.textContent = config.label;

    if (config.help) {
      const help = document.createElement('span');
      help.className = 'ftm-help';
      help.tabIndex = 0;
      help.textContent = '?';
      const tt = document.createElement('div');
      tt.className = 'ftm-tooltip';
      tt.setAttribute('role', 'tooltip');
      tt.innerHTML = '<p>Training a powerful AI system that can fully automate human-level thinking across all tasks would likely require around 1e38 total operations.</p><p>This estimate starts from the human brain, which processes about 1e15 operations per second (<a href="#" target="_blank" rel="noopener">previous explanation</a>). If we want to build a machine with similar abilities, it might need a huge model with hundreds of trillions of parameters. But unlike simpler AI systems that learn from individual examples, AGI needs to learn from long, complex sequences of reasoning—like solving a multi-day problem or planning across many steps.</p><p>Because each useful training example might represent hours or even days of thinking, the total amount of compute adds up quickly. Taking all this into account, training an AGI could require somewhere between 1e34 and 1e42 operations (as measured in 2025 FLOP), with 1e38 as a central guess.</p>';
      help.style.position = 'relative';
      help.appendChild(tt);
      header.appendChild(help);
    }

    return header;
  }

  function buildParameterSlider(paramKey, scenarioKey, scenarioLabel, defaultValue, config) {
    const color = state.colorByScenario[scenarioKey] || '#000';
    const row = document.createElement('div');
    row.style.display = 'grid';
    row.style.gridTemplateColumns = '180px 200px 100px';
    row.style.alignItems = 'center';
    row.style.gap = '8px';
    row.style.marginBottom = '4px';

    const name = document.createElement('div');
    name.textContent = `${scenarioLabel}`;
    name.style.color = color;
    name.style.fontSize = '13px';

    const slider = document.createElement('input');
    slider.type = 'range';

    const maxPos = (config.type === 'scientific') ? scientificMaxPos(config) : Math.round((config.range.max - config.range.min) / config.range.step);
    slider.min = '0';
    slider.max = String(maxPos);
    slider.step = '1';

    const initialPos = valueToSliderPos(Number(defaultValue) || config.range.min, config);
    slider.value = String(Math.max(0, Math.min(maxPos, Math.round(initialPos))));

    slider.style.appearance = 'none';
    slider.style.height = '6px';
    slider.style.borderRadius = '4px';
    slider.style.background = '#ddd';
    slider.style.outline = 'none';
    slider.style.setProperty('--track-color', color);

    const valueLabel = document.createElement('div');
    valueLabel.style.textAlign = 'right';
    valueLabel.style.minWidth = '80px';
    valueLabel.style.fontSize = '13px';

    const updateLabel = () => {
      const val = sliderPosToValue(Number(slider.value), config);
      valueLabel.textContent = config.format(val);
    };
    updateLabel();

    slider.addEventListener('input', updateLabel);

    row.appendChild(name);
    row.appendChild(slider);
    row.appendChild(valueLabel);

    const style = document.createElement('style');
    style.textContent = `
      input[type="range"]::-webkit-slider-runnable-track { height: 6px; background: linear-gradient(90deg, var(--track-color), var(--track-color)); }
      input[type="range"]::-webkit-slider-thumb { -webkit-appearance: none; appearance: none; width: 14px; height: 14px; background: var(--track-color); border-radius: 50%; margin-top: -4px; }
      input[type="range"]::-moz-range-track { height: 6px; background: var(--track-color); }
      input[type="range"]::-moz-range-thumb { width: 14px; height: 14px; background: var(--track-color); border-radius: 50%; }
    `;
    row.appendChild(style);

    return row;
  }

  function rebuildSliders() {
    el.slidersContainer.innerHTML = '';
    const all = Object.assign({}, state.scenarios, state.userScenarios);
    const allParams = Object.assign({}, state.scenarioParameters, state.userParameters);

    for (const paramKey of Object.keys(PARAMETER_CONFIGS)) {
      const config = PARAMETER_CONFIGS[paramKey];
      let hasAnyScenario = false;

      if (config.help) {
        const header = buildParameterHeader(config);
        el.slidersContainer.appendChild(header);
      } else {
        const spacerTitle = document.createElement('div');
        spacerTitle.style.fontWeight = 'bold';
        spacerTitle.style.margin = '8px 0 4px 0';
        spacerTitle.textContent = config.label;
        el.slidersContainer.appendChild(spacerTitle);
      }

      for (const scenarioKey of Array.from(state.selectedScenarios)) {
        const scenarioData = all[scenarioKey];
        if (!scenarioData) continue;

        const scenarioParams = allParams[scenarioKey] || {};
        const defaultValue = scenarioParams[paramKey];
        if (defaultValue === undefined) continue;

        hasAnyScenario = true;
        const label = scenarioData.label || scenarioKey;
        const slider = buildParameterSlider(paramKey, scenarioKey, label, defaultValue, config);
        el.slidersContainer.appendChild(slider);
      }

      if (!hasAnyScenario) {
        const none = document.createElement('div');
        none.style.fontSize = '12px';
        none.style.color = '#666';
        none.textContent = 'No scenarios selected';
        none.style.marginBottom = '4px';
        el.slidersContainer.appendChild(none);
      }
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
          line: { color, dash: 'dot' }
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

    // X-axis set to autorange so all data is displayed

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
    state.scenarioParameters = json.scenario_parameters || {};
    state.userParameters = json.user_parameters || {};

    if (state.selectedScenarios.size === 0) {
      const baseKeys = ['plateau', 'big_ai', 'race', 'take_off'];
      const present = Object.keys(state.scenarios);
      for (const k of baseKeys) if (present.includes(k)) state.selectedScenarios.add(k);
    }

    assignColors();
    rebuildScenarioSelector();
    rebuildSliders();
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
    return json;
  }

  async function runModel(id) {
    const res = await fetch(`${apiBase}/api/run_model`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id })
    });
    if (!res.ok) throw new Error('Run failed');
    const json = await res.json();
    return json;
  }

  el.uploadInput.addEventListener('change', async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    el.runBtn.disabled = true;
    try {
      const up = await uploadModel(file);
      state.pendingUpload = up;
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
      if (res.parameters) state.userParameters[key] = res.parameters;
      assignColors();
      state.selectedScenarios.add(key);
      rebuildScenarioSelector();
      rebuildSliders();
      renderPlots();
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

  fetchOverlay().catch((err) => {
    console.error(err);
    alert('Failed to initialize dashboard. Is the API running?');
  });
})();
