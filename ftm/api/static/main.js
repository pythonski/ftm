(function(){
  const API = '';

  // Visible sliders: map parameter ids to display labels
  const VISIBLE_PARAMS = [
    { id: 'full_automation_requirements_training', label: 'AGI training requirements' },
    { id: 'flop_gap_training', label: 'Training FLOP gap' },
    { id: 'full_automation_requirements_runtime', label: 'AGI runtime requirements' },
    { id: 'flop_gap_runtime', label: 'Runtime FLOP gap' },
    { id: 'software_returns', label: 'Software returns' },
    { id: 'hardware_returns', label: 'Hardware returns' },
    { id: 'gamma_data', label: 'Data production cost curve' },
  ];

  async function jget(path){
    const res = await fetch(API + path);
    if(!res.ok) throw new Error('GET ' + path + ' ' + res.status);
    return res.json();
  }
  async function jpost(path, body){
    const res = await fetch(API + path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body||{})
    });
    if(!res.ok) throw new Error('POST ' + path + ' ' + res.status);
    return res.json();
  }
  async function fget(path){
    const res = await fetch(API + path);
    if(!res.ok) throw new Error('GET ' + path + ' ' + res.status);
    return res.text();
  }

  function parseCSV(text){
    const lines = text.trim().split(/\r?\n/);
    const header = lines[0].split(',');
    const rows = lines.slice(1).map(l => l.split(','));
    return { header, rows };
  }
  function colIndex(header, name){
    const idx = header.indexOf(name);
    if(idx === -1) throw new Error('Missing column: ' + name);
    return idx;
  }
  function toNumber(x){
    const n = Number(x);
    return Number.isFinite(n) ? n : null;
  }

  //------------------------------------------------------------------------------
  // Scenarios management
  //------------------------------------------------------------------------------
  let SCENARIOS = []; // {name, title, color, file}
  let overlayMode = false;
  let currentScenario = null; // object from SCENARIOS or {name:'New'}

  async function loadScenarios(){
    const payload = await jget('/scenarios');
    SCENARIOS = payload.scenarios || [];
    const select = document.getElementById('scenario-select');
    select.innerHTML = '';

    // Prepend built-ins: Overview overlay and New custom
    const items = [
      { name: 'Overview', title: 'Overview', file: null },
      ...SCENARIOS,
      { name: 'New', title: 'New', file: null },
    ];

    items.forEach(s => {
      const opt = document.createElement('option');
      opt.value = s.name;
      opt.textContent = s.title || s.name;
      select.appendChild(opt);
    });

    currentScenario = items[0];
    select.value = currentScenario.name;
  }

  async function fetchScenarioParamsByName(name){
    // built-ins
    if(name === 'Overview' || name === 'New') return {};
    const data = await jget('/scenarios/' + name);
    return data || {};
  }

  //------------------------------------------------------------------------------
  // Parameters UI (chosen subset only)
  //------------------------------------------------------------------------------
  let PARAM_SPEC = null; // from /spec
  let stateAllParams = {}; // hidden + visible consolidated
  let visibleSliderElems = {}; // id -> {input, valueSpan}

  function renderVisibleParams(spec, initialValues){
    const grid = document.getElementById('param-grid');
    grid.innerHTML = '';

    const byId = {};
    (spec.parameters || []).forEach(p => { byId[p.name] = p; });

    visibleSliderElems = {};

    VISIBLE_PARAMS.forEach(p => {
      const s = byId[p.id] || { min: 0, max: 1, default: 0, label: p.label };
      const min = s.min ?? 0;
      const max = s.max ?? 1;
      const def = initialValues[p.id] ?? s.default ?? min;
      const step = (max > min) ? (max - min) / 100 : 0.01;

      const div = document.createElement('div');
      div.className = 'param';

      const lab = document.createElement('label');
      const labelText = document.createElement('span');
      labelText.textContent = p.label || s.label || p.id;
      const valSpan = document.createElement('span');
      valSpan.className = 'value';
      valSpan.textContent = String(def);
      lab.appendChild(labelText);
      lab.appendChild(valSpan);

      const input = document.createElement('input');
      input.type = 'range';
      input.min = String(min);
      input.max = String(max);
      input.step = String(step);
      input.value = String(def);

      const meta = document.createElement('div');
      meta.className = 'range-meta';
      meta.innerHTML = '<span>'+min+'</span><span>'+max+'</span>';

      input.addEventListener('input', () => {
        valSpan.textContent = String(input.value);
        stateAllParams[p.id] = toNumber(input.value);
      });

      stateAllParams[p.id] = toNumber(def);
      visibleSliderElems[p.id] = { input, valSpan };

      div.appendChild(lab);
      div.appendChild(input);
      div.appendChild(meta);
      grid.appendChild(div);
    });
  }

  function applyParamsToSliders(params){
    VISIBLE_PARAMS.forEach(p => {
      if(params[p.id] !== undefined && visibleSliderElems[p.id]){
        const v = params[p.id];
        const { input, valSpan } = visibleSliderElems[p.id];
        input.value = String(v);
        valSpan.textContent = String(v);
        stateAllParams[p.id] = toNumber(v);
      }
    });
  }

  // Merge overrides into current all-params (visible + hidden)
  function buildRunParams(){
    return { ...stateAllParams };
  }

  // Upload JSON handler
  function hookUpload(){
    const inp = document.getElementById('json-upload');
    inp.addEventListener('change', async (e) => {
      const f = e.target.files && e.target.files[0];
      if(!f) return;
      try{
        const text = await f.text();
        const data = JSON.parse(text);
        // Apply to state; visible sliders update too
        Object.assign(stateAllParams, data);
        applyParamsToSliders(data);
        // Show JSON title in heading if present
        const vt = document.getElementById('view-title');
        vt.textContent = data.title || 'Custom scenario';
      } catch(err){
        alert('Invalid JSON: ' + err.message);
      }
      inp.value = '';
    });
  }

  //------------------------------------------------------------------------------
  // Plotting – single scenario and overlay
  //------------------------------------------------------------------------------
  async function fetchCsvMap(jobId){
    const list = await jget('/results/' + jobId + '/list');
    const files = new Set(list.files || []);
    const out = {};
    async function maybe(name, file){
      if(files.has(file)) out[name] = parseCSV(await fget('/results/' + jobId + '/' + file));
    }
    await maybe('gwp', 'gwp_data.csv');
    await maybe('train', 'largest_training_run_data.csv');
    await maybe('auto', 'automation_levels_data.csv');
    await maybe('unemp', 'unemployment_data.csv');
    return out;
  }

  function plotSingle(csvs, title){
    const layoutCommon = { xaxis: { title: 'Year' }, margin: { t: 30, r: 10, l: 50, b: 40 }, showlegend: true };

    // Automation
    if(csvs.auto){
      const { header, rows } = csvs.auto;
      const xi = colIndex(header, 'Year');
      const gi = colIndex(header, 'Goods_Automation_Percent');
      const ri = colIndex(header, 'RND_Automation_Percent');
      const x = rows.map(r => Number(r[xi]));
      const g = rows.map(r => Number(r[gi]));
      const y = rows.map(r => Number(r[ri]));
      Plotly.newPlot('chart-auto', [
        { x, y: g, type: 'scatter', mode: 'lines', name: 'Goods %' },
        { x, y, type: 'scatter', mode: 'lines', name: 'R&D %' }
      ], Object.assign({ title: 'Automation %' }, layoutCommon), {displayModeBar:false});
    } else {
      Plotly.purge('chart-auto');
    }

    // Training
    if(csvs.train){
      const { header, rows } = csvs.train;
      const xi = colIndex(header, 'Year');
      const yi = colIndex(header, 'Largest_Training_Run');
      const x = rows.map(r => Number(r[xi]));
      const y = rows.map(r => Number(r[yi]));
      Plotly.newPlot('chart-train', [ { x, y, type: 'scatter', mode: 'lines', name: 'Largest Run' } ], Object.assign({ title: 'Largest run (FLOP)' }, layoutCommon), {displayModeBar:false});
    } else {
      Plotly.purge('chart-train');
    }

    // GWP
    if(csvs.gwp){
      const { header, rows } = csvs.gwp;
      const xi = colIndex(header, 'Year');
      const yi = colIndex(header, 'GWP');
      const x = rows.map(r => Number(r[xi]));
      const y = rows.map(r => Number(r[yi]));
      Plotly.newPlot('chart-gwp', [ { x, y, type: 'scatter', mode: 'lines', name: 'GWP' } ], Object.assign({ title: 'GDP (proxy)' }, layoutCommon), {displayModeBar:false});
    } else {
      Plotly.purge('chart-gwp');
    }

    // Unemployment
    if(csvs.unemp){
      const { header, rows } = csvs.unemp;
      const xi = colIndex(header, 'Year');
      const ui = colIndex(header, 'Unemployment_Rate_Percent');
      const x = rows.map(r => Number(r[xi]));
      const y = rows.map(r => Number(r[ui]));
      Plotly.newPlot('chart-unemp', [ { x, y, type: 'scatter', mode: 'lines', name: 'Unemployment %' } ], Object.assign({ title: 'Unemployment %' }, layoutCommon), {displayModeBar:false});
    } else {
      Plotly.purge('chart-unemp');
    }

    document.getElementById('view-title').textContent = title || 'Overview';
  }

  function colorFor(name){
    const s = SCENARIOS.find(x => x.name === name);
    return s && s.color || undefined;
  }

  function addOverlayTrace(traces, name, x, y){
    traces.push({ x, y, type: 'scatter', mode: 'lines', name, line: { width: 2, color: colorFor(name) } });
  }

  function plotOverlay(seriesMap){
    const layoutCommon = { xaxis: { title: 'Year' }, margin: { t: 30, r: 10, l: 50, b: 40 }, showlegend: true };

    // Automation
    const autoTraces = [];
    Object.entries(seriesMap).forEach(([name, csvs]) => {
      if(!csvs.auto) return;
      const { header, rows } = csvs.auto;
      const xi = colIndex(header, 'Year');
      const gi = colIndex(header, 'Goods_Automation_Percent');
      const x = rows.map(r => Number(r[xi]));
      const g = rows.map(r => Number(r[gi]));
      addOverlayTrace(autoTraces, name + ' Goods', x, g);
    });
    Plotly.newPlot('chart-auto', autoTraces, Object.assign({ title: 'Automation % (goods only)' }, layoutCommon), {displayModeBar:false});

    // Training
    const trainTraces = [];
    Object.entries(seriesMap).forEach(([name, csvs]) => {
      if(!csvs.train) return;
      const { header, rows } = csvs.train;
      const xi = colIndex(header, 'Year');
      const yi = colIndex(header, 'Largest_Training_Run');
      const x = rows.map(r => Number(r[xi]));
      const y = rows.map(r => Number(r[yi]));
      addOverlayTrace(trainTraces, name, x, y);
    });
    Plotly.newPlot('chart-train', trainTraces, Object.assign({ title: 'Largest run (FLOP)' }, layoutCommon), {displayModeBar:false});

    // GWP
    const gwpTraces = [];
    Object.entries(seriesMap).forEach(([name, csvs]) => {
      if(!csvs.gwp) return;
      const { header, rows } = csvs.gwp;
      const xi = colIndex(header, 'Year');
      const yi = colIndex(header, 'GWP');
      const x = rows.map(r => Number(r[xi]));
      const y = rows.map(r => Number(r[yi]));
      addOverlayTrace(gwpTraces, name, x, y);
    });
    Plotly.newPlot('chart-gwp', gwpTraces, Object.assign({ title: 'GDP (proxy)' }, layoutCommon), {displayModeBar:false});

    // Unemployment
    const unempTraces = [];
    Object.entries(seriesMap).forEach(([name, csvs]) => {
      if(!csvs.unemp) return;
      const { header, rows } = csvs.unemp;
      const xi = colIndex(header, 'Year');
      const ui = colIndex(header, 'Unemployment_Rate_Percent');
      const x = rows.map(r => Number(r[xi]));
      const y = rows.map(r => Number(r[ui]));
      addOverlayTrace(unempTraces, name, x, y);
    });
    Plotly.newPlot('chart-unemp', unempTraces, Object.assign({ title: 'Unemployment %' }, layoutCommon), {displayModeBar:false});

    document.getElementById('view-title').textContent = 'Overview';
  }

  //------------------------------------------------------------------------------
  // Running: single or overlay
  //------------------------------------------------------------------------------
  async function runSingle(params, title){
    const statusPre = document.getElementById('status-pre');
    statusPre.textContent = 'Submitting job...';
    const job = await jpost('/run', { params });
    const jobId = job.job_id;
    statusPre.textContent = 'Started job ' + jobId + '...';

    return new Promise((resolve, reject) => {
      const timer = setInterval(async () => {
        try{
          const st = await jget('/status/' + jobId);
          statusPre.textContent = JSON.stringify(st, null, 2);
          if(st.status === 'done'){
            clearInterval(timer);
            const csvs = await fetchCsvMap(jobId);
            plotSingle(csvs, title);
            resolve(csvs);
          } else if(st.status === 'error'){
            clearInterval(timer);
            reject(new Error('Job failed'));
          }
        } catch(e){
          clearInterval(timer);
          reject(e);
        }
      }, 1200);
    });
  }

  async function runOverlay(selectedNames){
    const statusPre = document.getElementById('status-pre');
    statusPre.textContent = 'Running overlay: ' + selectedNames.join(', ');

    const results = {};
    for(const name of selectedNames){
      // Build params per scenario
      const overrides = await fetchScenarioParamsByName(name);
      const merged = { ...stateAllParams, ...overrides };
      const csvs = await runSingle(merged, name); // Will also render single each time; overwritten later
      results[name] = csvs;
    }

    plotOverlay(results);
    document.getElementById('view-title').textContent = 'Overview';
  }

  //------------------------------------------------------------------------------
  // Main init
  //------------------------------------------------------------------------------
  async function main(){
    await loadScenarios();
    PARAM_SPEC = await jget('/spec');

    // Build initial defaults map for all params
    stateAllParams = {};
    (PARAM_SPEC.parameters || []).forEach(p => {
      if(p.default !== undefined && p.default === p.default) stateAllParams[p.name] = p.default;
    });

    renderVisibleParams(PARAM_SPEC, stateAllParams);
    hookUpload();

    // Scenario switching
    const select = document.getElementById('scenario-select');
    select.addEventListener('change', async () => {
      const name = select.value;
      if(name === 'New'){
        currentScenario = { name: 'New' };
        document.getElementById('view-title').textContent = 'Custom scenario';
        return;
      }
      currentScenario = SCENARIOS.find(s => s.name === name) || { name };
      // Load params and apply to sliders
      const overrides = await fetchScenarioParamsByName(name);
      Object.assign(stateAllParams, overrides);
      applyParamsToSliders(overrides);
      document.getElementById('view-title').textContent = currentScenario.title || name;
    });

    // Overlay toggle
    const overlayBtn = document.getElementById('toggle-overlay');
    overlayBtn.addEventListener('click', () => {
      overlayMode = !overlayMode;
      overlayBtn.textContent = overlayMode ? 'Scenario view' : 'Overlay';
      document.getElementById('view-title').textContent = overlayMode ? 'Overview' : (currentScenario && currentScenario.title || 'Scenario');
    });

    // Run
    const runBtn = document.getElementById('run');
    runBtn.addEventListener('click', async () => {
      if(overlayMode){
        // choose a few defaults for overlay: Conservative, baseline, aggro if present
        const names = ['conservative', 'baseline', 'aggro'].filter(n => SCENARIOS.find(s => s.name === n));
        if(names.length === 0){
          alert('No predefined scenarios found for overlay.');
          return;
        }
        await runOverlay(names);
      } else {
        const name = (currentScenario && currentScenario.name) || 'New';
        const overrides = await fetchScenarioParamsByName(name);
        const merged = { ...stateAllParams, ...overrides };
        await runSingle(merged, currentScenario && currentScenario.title || name);
      }
    });
  }

  if(document.readyState === 'loading'){
    document.addEventListener('DOMContentLoaded', main);
  } else {
    main();
  }
})(); 