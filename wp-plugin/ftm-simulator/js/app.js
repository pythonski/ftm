(function () {
  const root = document.getElementById('ftm-simulator-root');
  if (!root) return;

  const apiBase = (window.ftmSimulatorSettings && window.ftmSimulatorSettings.apiBase) || root.getAttribute('data-api-base') || 'http://127.0.0.1:5000';

  const el = {
    scenarioSelect: document.getElementById('ftm-scenario-select'),
    uploadInput: document.getElementById('ftm-upload-input'),
    runBtn: document.getElementById('ftm-run-btn'),
    addCustomBtn: document.getElementById('ftm-add-custom-btn'),
    runCustomBtn: document.getElementById('ftm-run-custom-btn'),
    addCustomCard: document.getElementById('ftm-add-custom-card'),
    runCustomCard: document.getElementById('ftm-run-custom-card'),
    gridWrapper: document.getElementById('ftm-grid-wrapper'),
    gridPage1: document.getElementById('ftm-grid-page-1'),
    gridPage2: document.getElementById('ftm-grid-page-2'),
    gridToggle: document.getElementById('ftm-grid-toggle'),
    plots: {
      gwp: document.getElementById('ftm-plot-gwp'),
      automation: document.getElementById('ftm-plot-automation'),
      ltr: document.getElementById('ftm-plot-ltr'),
      unemp: document.getElementById('ftm-plot-unemployment'),
    },
    slidersContainer: document.getElementById('ftm-sliders-container')
  };

  const PLOT_HEIGHT = 460;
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
    ],
    customEdit: null, // { title: string, values: Record<paramKey, sliderPos> }
    currentGridPage: 1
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
    // Fixed colors for base scenarios
    const baseColors = {
      'take_off': '#fedf9e',
      'big_ai': '#f47d5b',
      'plateau': '#b4dba2',
      'race': '#6495ed'
    };

    // Assign fixed base colors first
    Object.keys(baseColors).forEach((k) => {
      state.colorByScenario[k] = baseColors[k];
    });

    // Assign colors to any remaining scenarios deterministically from palette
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
    wrapper.className = 'ftm-sel-btn' + (state.selectedScenarios.has(key) ? ' is-selected' : '');

    const input = document.createElement('input');
    input.type = 'checkbox';
    input.id = id;
    input.value = key;
    input.checked = state.selectedScenarios.has(key);
    input.addEventListener('change', () => {
      if (input.checked) state.selectedScenarios.add(key);
      else state.selectedScenarios.delete(key);
      wrapper.classList.toggle('is-selected', input.checked);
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

  function scientificMaxPos(config) {
    const expCount = (config.range.max - config.range.min + 1);
    return expCount * 9 - 1;
  }

  function valueToSliderPos(value, config) {
    if (config.type === 'scientific') {
      if (!Number.isFinite(value) || value <= 0) return 0;
      let exp = Math.floor(Math.log10(value));
      let coeff = Math.round(value / Math.pow(10, exp));
      if (coeff <= 0) coeff = 1;
      if (coeff >= 10) { exp += 1; coeff = 1; }
      const expIdx = Math.max(0, Math.min(exp - config.range.min, (config.range.max - config.range.min)));
      const coeffIdx = Math.max(0, Math.min(coeff - 1, 8));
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
      const coeff = 1 + (p % 9);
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
    header.style.margin = '12px 0 6px 0';
    header.style.fontWeight = 'bold';
    header.style.justifyContent = 'center';
    header.style.width = '100%';
    const title = document.createElement('span');
    title.textContent = config.label;
    header.appendChild(title);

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

  function buildUnifiedParameterBlock(paramKey, config) {
    const block = document.createElement('div');
    block.style.display = 'flex';
    block.style.flexDirection = 'column';
    block.style.alignItems = 'center';

    const header = buildParameterHeader(config);
    block.appendChild(header);

    const row = document.createElement('div');
    row.style.display = 'flex';
    row.style.alignItems = 'center';
    row.style.gap = '12px';
    row.style.width = '100%';
    
    const sliderWrap = document.createElement('div');
    sliderWrap.style.position = 'relative';
    sliderWrap.style.width = '100%';
    sliderWrap.style.paddingTop = state.customEdit ? '24px' : '0px';
    sliderWrap.style.paddingBottom = '56px';

    const slider = document.createElement('input');
    slider.type = 'range';
    const maxPos = (config.type === 'scientific') ? scientificMaxPos(config) : Math.round((config.range.max - config.range.min) / config.range.step);
    slider.min = '0';
    slider.max = String(maxPos);
    slider.step = '1';
    slider.value = '0';

    // If editing a custom scenario, show a visible thumb and center sliders initially
    const isEditing = !!state.customEdit;
    if (isEditing) {
      const existingPos = state.customEdit.values && state.customEdit.values[paramKey];
      const initialPos = (typeof existingPos === 'number') ? existingPos : Math.round(maxPos / 2);
      slider.value = String(initialPos);
    }

    const TRACK_HEIGHT_PX = 12;
    const TICK_HEIGHT_PX = 18;

    slider.style.width = '100%';
    slider.style.appearance = 'none';
    slider.style.height = TRACK_HEIGHT_PX + 'px';
    slider.style.borderRadius = '6px';
    slider.style.background = '#d9d9d9';
    slider.style.outline = 'none';

    const style = document.createElement('style');
    style.textContent = `
      input[type="range"]::-webkit-slider-runnable-track { height: ${TRACK_HEIGHT_PX}px; background: #d9d9d9; border-radius: 6px; }
      input[type="range"]::-webkit-slider-thumb { -webkit-appearance: none; appearance: none; ${isEditing ? 'width: 16px; height: 16px; background: #555; border-radius: 50%; border: 2px solid #fff; margin-top: -4px;' : 'width: 0; height: 0; background: transparent; border: none; margin-top: 0;'} }
      input[type="range"]::-moz-range-track { height: ${TRACK_HEIGHT_PX}px; background: #d9d9d9; border-radius: 6px; }
      input[type="range"]::-moz-range-thumb { ${isEditing ? 'width: 16px; height: 16px; background: #555; border-radius: 50%; border: 2px solid #fff;' : 'width: 0; height: 0; background: transparent; border: none;'} }
    `;

    const markers = document.createElement('div');
    markers.style.position = 'absolute';
    markers.style.left = '0';
    markers.style.top = '50%';
    markers.style.transform = 'translateY(-50%)';
    markers.style.width = '100%';
    markers.style.height = '0';
    markers.style.pointerEvents = isEditing ? 'none' : 'auto';
    
    const baseKeys = ['plateau','big_ai','race','take_off'];
    const selectedBase = baseKeys.filter((k) => state.selectedScenarios.has(k));
    const selectedUsers = Array.from(state.selectedScenarios).filter((k) => !baseKeys.includes(k));
    const scenarioOrder = selectedBase.concat(selectedUsers);
    const allParams = Object.assign({}, state.scenarioParameters, state.userParameters);
    const allScenarios = Object.assign({}, state.scenarios, state.userScenarios);

    // Build positions and group duplicates to offset overlapping ticks
    const positions = [];
    scenarioOrder.forEach((sKey) => {
      const defaults = allParams[sKey] || {};
      const defVal = defaults[paramKey];
      if (defVal === undefined) return;
      const pos = valueToSliderPos(defVal, config);
      const leftPct = (pos / maxPos) * 100;
      positions.push({ sKey, defVal, pos, leftPct });
    });

    const groupsByPos = {};
    positions.forEach((p) => {
      const key = String(p.pos);
      if (!groupsByPos[key]) groupsByPos[key] = [];
      groupsByPos[key].push(p);
    });

    // Prepare lane assignment to avoid overlapping labels for near positions
    const sortedGroups = Object.keys(groupsByPos)
      .map((k) => ({ pos: Number(k), items: groupsByPos[k] }))
      .sort((a, b) => a.pos - b.pos);

    const MAX_LANES = 3;
    const laneHeightsPx = 14; // vertical separation between lanes
    const baseTopPx = 26;     // base top for first lane (below the slider)
    const separationPos = Math.max(1, Math.round(maxPos * 0.03)); // ~3% of slider length
    const lastPosByLane = new Array(MAX_LANES).fill(-Infinity);

    sortedGroups.forEach((group) => {
      // choose the first lane where this position is sufficiently far from the last placed in that lane
      let baseLane = 0;
      for (let l = 0; l < MAX_LANES; l++) {
        if (group.pos - lastPosByLane[l] >= separationPos) { baseLane = l; break; }
      }

      group.items.forEach((item, idx) => {
        const offsetPx = (idx - (group.items.length - 1) / 2) * 6; // 6px separation when overlapping
        const leftWithOffset = `calc(${item.leftPct}% + ${offsetPx}px)`;
        const lane = (baseLane + idx) % MAX_LANES;
        lastPosByLane[lane] = group.pos;

        const tick = document.createElement('span');
        tick.style.position = 'absolute';
        tick.style.left = leftWithOffset;
        const tickTopPx = -(TICK_HEIGHT_PX + Math.floor(TRACK_HEIGHT_PX / 2));
        tick.style.top = `${tickTopPx}px`; // bottom of tick touches slider track
        tick.style.width = '4px';
        tick.style.height = TICK_HEIGHT_PX + 'px';
        tick.style.background = state.colorByScenario[item.sKey] || '#333';
        tick.style.transform = 'translateX(-50%)';
        const scenarioLabel = (allScenarios[item.sKey] && (allScenarios[item.sKey].label || item.sKey)) || item.sKey;
        tick.title = scenarioLabel;

        const label = document.createElement('div');
        label.style.position = 'absolute';
        label.style.left = leftWithOffset;
        label.style.top = `${baseTopPx + lane * laneHeightsPx}px`;
        label.style.transform = 'translateX(-50%)';
        label.style.fontSize = '12px';
        label.style.color = '#333';
        label.style.whiteSpace = 'nowrap';
        label.textContent = config.format(item.defVal);

        markers.appendChild(tick);
        markers.appendChild(label);
      });
    });

    // If editing, show a dynamic label above the slider thumb reflecting current value
    let editValueLabel = null;
    if (isEditing) {
      editValueLabel = document.createElement('div');
      editValueLabel.style.position = 'absolute';
      editValueLabel.style.left = '0'; // will be positioned in update
      editValueLabel.style.top = `-${TICK_HEIGHT_PX + 24}px`; // above the ticks
      editValueLabel.style.transform = 'translateX(-50%)';
      editValueLabel.style.fontSize = '12px';
      editValueLabel.style.color = '#111';
      editValueLabel.style.fontWeight = 'bold';
      editValueLabel.style.whiteSpace = 'nowrap';
      editValueLabel.style.pointerEvents = 'none';
      markers.appendChild(editValueLabel);
    }

    const updateEditLabel = () => {
      if (!isEditing || !editValueLabel) return;
      const pos = Number(slider.value);
      const leftPct = (pos / maxPos) * 100;
      const val = sliderPosToValue(pos, config);
      editValueLabel.style.left = `${leftPct}%`;
      editValueLabel.textContent = config.format(val);
      if (state.customEdit && state.customEdit.values) state.customEdit.values[paramKey] = pos;
    };
    if (isEditing) {
      updateEditLabel();
      slider.addEventListener('input', updateEditLabel);
    }

    // removed numeric value label to the right (no thumb on slider)
    sliderWrap.appendChild(slider);
    sliderWrap.appendChild(markers);
    sliderWrap.appendChild(style);

    row.appendChild(sliderWrap);
    block.appendChild(row);

    return block;
  }

  function rebuildSliders() {
    el.slidersContainer.innerHTML = '';

    for (const paramKey of Object.keys(PARAMETER_CONFIGS)) {
      const config = PARAMETER_CONFIGS[paramKey];
      const block = buildUnifiedParameterBlock(paramKey, config);
      el.slidersContainer.appendChild(block);
    }
  }

  function tracesForScenario(key, data, opts) {
    const color = state.colorByScenario[key] || '#000';
    const label = data.label || key;
    const years = state.years;

    const traces = {
      gwp: [{ x: years, y: data.GWP || [], name: `GWP - ${label}`, mode: 'lines', line: { color } }],
      automation: [
        { x: years, y: data.Goods_Automation || [], name: `Goods Auto - ${label}`, mode: 'lines', line: { color } },
        { x: years, y: data.RND_Automation || [], name: `R&D Auto - ${label}`, mode: 'lines', line: { color, dash: 'dot' } }
      ],
      ltr: [{ x: years, y: data.Largest_Training_Run || [], name: `Largest Training Run - ${label}`, mode: 'lines', line: { color } }],
      unemp: [{ x: years, y: data.Unemployment_Rate || [], name: `Unemployment - ${label}`, mode: 'lines', line: { color } }]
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

    const commonLayout = {
      height: PLOT_HEIGHT,
      margin: { l: 60, r: 20, t: 40, b: 50 },
      legend: { orientation: 'h' }
    };
    const commonConfig = { responsive: true, displayModeBar: false };

    const layoutGWP = Object.assign({}, commonLayout, { title: 'Global World Product (GWP)', xaxis: { autorange: true }, yaxis: { type: 'log' } });
    const layoutAutomation = Object.assign({}, commonLayout, { title: 'Automation Levels (Goods + R&D)', xaxis: { autorange: true }, yaxis: { type: 'linear', rangemode: 'tozero' } });
    const layoutLTR = Object.assign({}, commonLayout, { title: 'Largest Training Run', xaxis: { autorange: true }, yaxis: { type: 'log' } });
    const layoutUnemp = Object.assign({}, commonLayout, { title: 'Unemployment Rate', xaxis: { autorange: true }, yaxis: { type: 'linear', rangemode: 'tozero' } });

    Plotly.react(el.plots.gwp, traces.gwp, layoutGWP, commonConfig);
    Plotly.react(el.plots.automation, traces.automation, layoutAutomation, commonConfig);
    Plotly.react(el.plots.ltr, traces.ltr, layoutLTR, commonConfig);
    Plotly.react(el.plots.unemp, traces.unemp, layoutUnemp, commonConfig);

    // Initialize/refresh second page placeholders
    const placeholderLayout = Object.assign({}, commonLayout, { title: 'Coming soon', xaxis: { visible: false }, yaxis: { visible: false } });
    const placeholderData = [];
    const p2a = document.getElementById('ftm-plot2-a');
    const p2b = document.getElementById('ftm-plot2-b');
    const p2c = document.getElementById('ftm-plot2-c');
    const p2d = document.getElementById('ftm-plot2-d');
    if (p2a && p2b && p2c && p2d) {
      Plotly.react(p2a, placeholderData, Object.assign({}, placeholderLayout, { title: 'Placeholder A' }), commonConfig);
      Plotly.react(p2b, placeholderData, Object.assign({}, placeholderLayout, { title: 'Placeholder B' }), commonConfig);
      Plotly.react(p2c, placeholderData, Object.assign({}, placeholderLayout, { title: 'Placeholder C' }), commonConfig);
      Plotly.react(p2d, placeholderData, Object.assign({}, placeholderLayout, { title: 'Placeholder D' }), commonConfig);
    }
  }

  // Toggle between grid pages
  if (el.gridToggle && el.gridPage1 && el.gridPage2) {
    const updateGridPage = () => {
      const onFirst = state.currentGridPage === 1;
      el.gridPage1.style.display = onFirst ? '' : 'none';
      el.gridPage2.style.display = onFirst ? 'none' : '';
      el.gridToggle.textContent = onFirst ? '->' : '<-';
      el.gridToggle.setAttribute('aria-label', onFirst ? 'Next page' : 'Previous page');
    };
    el.gridToggle.addEventListener('click', () => {
      state.currentGridPage = state.currentGridPage === 1 ? 2 : 1;
      updateGridPage();
    });
    updateGridPage();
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
    const res = await fetch(`${apiBase}/api/upload_model`, { method: 'POST', body: form });
    if (!res.ok) throw new Error('Upload failed');
    const json = await res.json();
    return json;
  }

  async function runModel(id) {
    const res = await fetch(`${apiBase}/api/run_model`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id }) });
    if (!res.ok) {
      const errorData = await res.json().catch(() => ({ error: 'Unknown error' }));
      throw new Error(errorData.error || 'Run failed');
    }
    const json = await res.json();
    return json;
  }

  // Trigger custom scenario editing
  el.addCustomBtn && el.addCustomBtn.addEventListener('click', () => {
    const name = prompt('Enter a name for the custom scenario:');
    if (!name) return;
    state.customEdit = { title: String(name).trim(), values: {} };
    if (el.runCustomBtn) el.runCustomBtn.disabled = false;
    if (el.runCustomCard) {
      el.runCustomCard.classList.remove('is-disabled');
      el.runCustomCard.setAttribute('aria-disabled', 'false');
    }
    rebuildSliders();
  });

  // Make card wrappers clickable and synced with disabled state
  if (el.addCustomCard && el.addCustomBtn) {
    el.addCustomCard.addEventListener('click', () => { el.addCustomBtn.click(); });
    el.addCustomCard.addEventListener('keydown', (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); el.addCustomBtn.click(); }});
  }
  if (el.runCustomCard && el.runCustomBtn) {
    const updateRunCardDisabled = () => {
      const disabled = el.runCustomBtn.disabled;
      el.runCustomCard.classList.toggle('is-disabled', disabled);
      el.runCustomCard.setAttribute('aria-disabled', disabled ? 'true' : 'false');
    };
    el.runCustomCard.addEventListener('click', () => { if (!el.runCustomBtn.disabled) el.runCustomBtn.click(); });
    el.runCustomCard.addEventListener('keydown', (ev) => { if ((ev.key === 'Enter' || ev.key === ' ') && !el.runCustomBtn.disabled) { ev.preventDefault(); el.runCustomBtn.click(); }});
    const mo = new MutationObserver(updateRunCardDisabled);
    mo.observe(el.runCustomBtn, { attributes: true, attributeFilter: ['disabled'] });
    updateRunCardDisabled();
  }

  // Run custom scenario with current slider values
  el.runCustomBtn && el.runCustomBtn.addEventListener('click', async () => {
    if (!state.customEdit) return;
    const params = { title: state.customEdit.title };
    for (const paramKey of Object.keys(PARAMETER_CONFIGS)) {
      const cfg = PARAMETER_CONFIGS[paramKey];
      const maxPos = (cfg.type === 'scientific') ? scientificMaxPos(cfg) : Math.round((cfg.range.max - cfg.range.min) / cfg.range.step);
      const pos = typeof state.customEdit.values[paramKey] === 'number' ? state.customEdit.values[paramKey] : Math.round(maxPos / 2);
      params[paramKey] = sliderPosToValue(pos, cfg);
    }

    el.runCustomBtn.disabled = true;
    try {
      const res = await fetch(`${apiBase}/api/run_model`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ params }) });
      if (!res.ok) {
        const errorData = await res.json().catch(() => ({ error: 'Unknown error' }));
        throw new Error(errorData.error || 'Run failed');
      }
      const json = await res.json();
      if (json.error) {
        throw new Error(json.error);
      }
      const key = json.title || `Scenario-${Date.now()}`;
      state.userScenarios[key] = Object.assign({}, json.scenario, { label: key });
      state.userParameters[key] = (json.parameters && typeof json.parameters === 'object') ? json.parameters : params;
      assignColors();
      state.selectedScenarios.add(key);
      state.customEdit = null;
      if (el.runCustomCard) {
        el.runCustomCard.classList.add('is-disabled');
        el.runCustomCard.setAttribute('aria-disabled', 'true');
      }
      rebuildScenarioSelector();
      rebuildSliders();
      renderPlots();
    } catch (err) {
      console.error(err);
      alert(`Model run failed: ${err.message}`);
    } finally {
      el.runCustomBtn.disabled = false;
    }
  });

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
      if (res.error) {
        throw new Error(res.error);
      }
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
      alert(`Model run failed: ${err.message}`);
    } finally {
      el.runBtn.disabled = false;
    }
  });

  fetchOverlay().catch((err) => {
    console.error(err);
    alert('Failed to initialize dashboard. Is the API running?');
  });
})();
