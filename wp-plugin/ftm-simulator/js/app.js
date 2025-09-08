(function(){
  function $(sel){ return document.querySelector(sel); }

  document.addEventListener('DOMContentLoaded', function(){
    const status = $('#ftm-sim-status');
    const optionsContainer = document.getElementById('ftm-scenario-options');
    const summaryEl = document.getElementById('ftm-scenario-summary');
    const slidersContainer = document.getElementById('ftm-sliders');
    const uploadInput = document.getElementById('ftm-upload-json');
    const uploadBtn = document.getElementById('ftm-upload-btn');

    function setStatus(text, isError){
      if (!status) return;
      status.textContent = text || '';
      status.style.color = isError ? 'crimson' : '#222';
    }

    // Scenario registry: defs, defaults, base JSONs (for simulation), and data source (CSV columns) mapping
    const scenarioDefs = (window.FTMSim && FTMSim.scenarios) ? FTMSim.scenarios.map(s=>({ ...s })) : [];
    const scenarioDefaults = (window.FTMSim && FTMSim.scenarioDefaults) ? { ...FTMSim.scenarioDefaults } : {};
    const scenarioJsons = (window.FTMSim && FTMSim.scenarioJsons) ? { ...FTMSim.scenarioJsons } : {};

    // Start selected with all known scenarios
    const selected = new Set(scenarioDefs.map(s => s.value));

    // CSV parsing
    function parseCSV(text){
      const lines = text.split(/\r?\n/).filter(Boolean);
      if (lines.length === 0) return { headers: [], cols: {} };
      const headers = lines[0].split(',');
      const cols = {}; for (const h of headers) cols[h] = [];
      for (let i = 1; i < lines.length; i++){
        const parts = lines[i].split(',');
        for (let j = 0; j < headers.length; j++){
          const key = headers[j];
          const val = parts[j];
          const num = (val === undefined || val === '') ? null : Number(val);
          cols[key].push(isNaN(num) ? null : num);
        }
      }
      return { headers, cols };
    }

    // Master CSV from repo
    const baseData = (window.FTMSim && FTMSim.csvText) ? parseCSV(FTMSim.csvText) : { headers: [], cols: {} };
    if (!baseData.headers.length){ setStatus('CSV failed to load.', true); }

    // Per-scenario data: maps scenario key to a data object with Year and series columns suffixed by that key
    const dataByScenario = {};
    function seedDataFromCombined(key){
      const m = {
        gwp: `GWP_${key}`,
        ltr: `Largest_Training_Run_${key}`,
        unemp: `Unemployment_Rate_${key}`,
        autoGoods: `Goods_Automation_${key}`,
        autoRnd: `RND_Automation_${key}`
      };
      const found = Object.values(m).every(h => baseData.cols[h]);
      if (found){ dataByScenario[key] = { type: 'combined' }; }
    }
    ['plateau','big_ai','race','take_off'].forEach(seedDataFromCombined);

    function labelForScenario(s){
      const existing = scenarioDefs.find(x => x.value === s);
      return existing ? existing.label : s;
    }

    function colorForScenario(s){
      const map = { plateau: '#1f77b4', take_off: '#2ca02c', race: '#ff7f0e', big_ai: '#d62728' };
      if (!map[s]){
        const palette = ['#9467bd','#8c564b','#e377c2','#7f7f7f','#bcbd22','#17becf'];
        const idx = Math.abs(Array.from(s).reduce((a,c)=>((a<<5)-a)+c.charCodeAt(0),0)) % palette.length;
        return palette[idx];
      }
      return map[s];
    }

    function renderScenarioMenu(){
      if (!optionsContainer) return;
      optionsContainer.innerHTML = '';
      for (const s of scenarioDefs){
        const id = `sc-${s.value}`;
        const wrapper = document.createElement('label');
        wrapper.style.display = 'flex';
        wrapper.style.alignItems = 'center';
        wrapper.style.gap = '8px';

        const cb = document.createElement('input');
        cb.type = 'checkbox'; cb.id = id; cb.value = s.value; cb.checked = selected.has(s.value);
        cb.addEventListener('change', function(){
          if (cb.checked) selected.add(s.value); else selected.delete(s.value);
          // Auto-select all if user deselects everything
          if (selected.size === 0){ scenarioDefs.forEach(sd => selected.add(sd.value)); }
          updateSummary(); onSelectionChanged();
        });

        const lab = document.createElement('span'); lab.textContent = s.label;
        wrapper.appendChild(cb); wrapper.appendChild(lab);
        optionsContainer.appendChild(wrapper);
      }
      updateSummary();
    }

    function updateSummary(){
      if (!summaryEl) return;
      const labs = scenarioDefs.filter(s => selected.has(s.value)).map(s => s.label);
      summaryEl.textContent = labs.length ? `Selected: ${labs.join(', ')}` : 'Select scenarios';
    }

    // Slider values (81 discrete)
    const sliderValues = (function(){ const values = []; for (let exp=34; exp<=42; exp++){ for (let mant=1; mant<=9; mant++){ values.push(mant*Math.pow(10,exp)); } } return values; })();
    function clampIndex(i){ return Math.max(0, Math.min(sliderValues.length - 1, Number(i) || 0)); }
    function valueToIndex(val){ if (!val || !isFinite(val)) return 0; let bestIdx=0,bestDiff=Infinity; for (let i=0;i<sliderValues.length;i++){ const d=Math.abs(sliderValues[i]-val); if (d<bestDiff){bestDiff=d;bestIdx=i;} } return bestIdx; }
    function indexToLabel(i){ const v = sliderValues[clampIndex(i)]; const exp = Math.floor(Math.log10(v)); const mant = Math.round(v/Math.pow(10,exp)); return `${mant}e${exp}`; }
    function indexToValue(i){ return sliderValues[clampIndex(i)]; }

    function renderSliders(){
      if (!slidersContainer) return;
      slidersContainer.innerHTML = '';
      const ordered = scenarioDefs.map(s => s.value).filter(v => selected.has(v));
      for (const scenarioKey of ordered){
        const row = document.createElement('div'); row.className = 'ftm-slider-row';
        const lab = document.createElement('label'); lab.textContent = `AGI training requirements — ${labelForScenario(scenarioKey)}`; lab.htmlFor = `slider-${scenarioKey}`;
        const input = document.createElement('input'); input.type = 'range'; input.min = 0; input.max = sliderValues.length-1; input.step = 1; input.className = 'ftm-range'; input.id = `slider-${scenarioKey}`;
        const defVal = scenarioDefaults[scenarioKey]; const idx = valueToIndex(defVal); input.value = String(idx);
        const valueText = document.createElement('div'); valueText.textContent = indexToLabel(idx); valueText.style.textAlign = 'right'; valueText.style.fontFamily = 'monospace';
        input.addEventListener('input', function(){ valueText.textContent = indexToLabel(Number(input.value)); });
        const listId = `ticks-${scenarioKey}`; const dl = document.createElement('datalist'); dl.id = listId; for (let t=0;t<sliderValues.length;t++){ const opt=document.createElement('option'); opt.value=String(t); dl.appendChild(opt);} input.setAttribute('list', listId);
        const nameInput = document.createElement('input'); nameInput.type = 'text'; nameInput.placeholder = 'New scenario name'; nameInput.className = 'ftm-name';
        const runBtn = document.createElement('button'); runBtn.type = 'button'; runBtn.textContent = 'Run simulation'; runBtn.className = 'ftm-run';
        runBtn.addEventListener('click', function(){
          const newName = (nameInput.value || '').trim(); if (!newName){ setStatus('Enter a scenario name.', true); return; }
          const baseJson = scenarioJsons[scenarioKey]; if (!baseJson){ setStatus('Base scenario JSON not available.', true); return; }
          const trainingReq = indexToValue(input.value); runSimulationAndAddScenario(baseJson, newName, trainingReq);
        });
        row.appendChild(lab); row.appendChild(input); row.appendChild(valueText); row.appendChild(nameInput); row.appendChild(runBtn); row.appendChild(dl);
        slidersContainer.appendChild(row);
      }
    }

    function buildTracesForData(data, key, type){
      const year = (data.cols && data.cols['Year']) ? data.cols['Year'] : (baseData.cols ? baseData.cols['Year'] : undefined);
      const traces = [];
      function push(yKey, name, color, dash){
        const y = data.cols ? data.cols[yKey] : undefined;
        const ySrc = y && y.length ? y : (baseData.cols ? baseData.cols[yKey] : undefined);
        if (!ySrc || !ySrc.length) return;
        traces.push({ x: year, y: ySrc, name, type: 'scatter', mode: 'lines', line: { color, dash: dash||'solid', width: 2 } });
      }
      const color = colorForScenario(key); const label = labelForScenario(key);
      if (type === 'gwp') push(`GWP_${key}`, `GWP — ${label}`, color);
      else if (type === 'ltr') push(`Largest_Training_Run_${key}`, `Largest training run — ${label}`, color);
      else if (type === 'unemp') push(`Unemployment_Rate_${key}`, `Unemployment — ${label}`, color);
      else if (type === 'auto'){ push(`Goods_Automation_${key}`, `Goods automation — ${label}`, color, 'solid'); push(`RND_Automation_${key}`, `R&D automation — ${label}`, color, 'dash'); }
      return traces;
    }

    function buildTraces(type){
      const traces = [];
      let ordered = scenarioDefs.map(s => s.value).filter(v => selected.has(v));
      if (ordered.length === 0){ ordered = scenarioDefs.map(s => s.value); ordered.forEach(v => selected.add(v)); renderScenarioMenu(); }
      for (const key of ordered){
        const dataRef = dataByScenario[key] ? (dataByScenario[key].data || baseData) : baseData;
        traces.push(...buildTracesForData(dataRef, key, type));
      }
      return traces;
    }

    function layoutFor(type){
      const common = { margin: { t: 10, r: 10, b: 35, l: 45 }, legend: { orientation: 'h' }, hovermode: 'x unified' };
      if (type === 'gwp') return Object.assign({}, common, { yaxis: { title: 'USD (log)', type: 'log' }, xaxis: { title: 'Year' } });
      if (type === 'ltr') return Object.assign({}, common, { yaxis: { title: 'Compute (log)', type: 'log' }, xaxis: { title: 'Year' } });
      if (type === 'unemp') return Object.assign({}, common, { yaxis: { title: '%', rangemode: 'tozero' }, xaxis: { title: 'Year' } });
      if (type === 'auto') return Object.assign({}, common, { yaxis: { title: 'Automation level', rangemode: 'tozero' }, xaxis: { title: 'Year' } });
      return common;
    }

    function renderAll(isInitial){
      const containers = { gwp: document.getElementById('plot-gwp'), unemp: document.getElementById('plot-unemp'), ltr: document.getElementById('plot-ltr'), auto: document.getElementById('plot-auto') };
      const plots = [ {key:'gwp',type:'gwp'},{key:'unemp',type:'unemp'},{key:'ltr',type:'ltr'},{key:'auto',type:'auto'} ];
      for (const p of plots){
        const traces = buildTraces(p.type);
        const layout = layoutFor(p.type);
        if (isInitial) Plotly.newPlot(containers[p.key], traces, layout, { displayModeBar:false, responsive:true });
        else Plotly.react(containers[p.key], traces, layout, { displayModeBar:false, responsive:true });
      }
      renderSliders();
    }

    function onSelectionChanged(){ renderAll(false); }

    function addScenarioFromJsonObject(json, title, key){
      scenarioDefs.push({ value: key, label: title });
      selected.add(key);
      scenarioDefaults[key] = typeof json.full_automation_requirements_training === 'number' ? json.full_automation_requirements_training : sliderValues[0];
      scenarioJsons[key] = json;
      renderScenarioMenu(); onSelectionChanged(); setStatus(`Added scenario: ${title}`);
    }

    function handleUpload(){
      if (!uploadInput || !uploadInput.files || !uploadInput.files[0]){ setStatus('Choose a JSON first.', true); return; }
      const file = uploadInput.files[0];
      const reader = new FileReader();
      reader.onload = function(e){
        try {
          const json = JSON.parse(String(e.target.result || '{}'));
          const title = String(json.title || file.name.replace(/\.[^.]+$/, ''));
          const keyBase = title.trim().toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '');
          let key = keyBase || `scenario_${Date.now()}`; let i=1; while (scenarioDefs.some(s => s.value === key)) key = `${keyBase}_${i++}`;
          addScenarioFromJsonObject(json, title, key);
          uploadInput.value = '';
        } catch(err){ console.error(err); setStatus('Invalid JSON file.', true); }
      }; reader.readAsText(file);
    }
    if (uploadBtn) uploadBtn.addEventListener('click', handleUpload);

    async function runSimulationAndAddScenario(baseJson, newName, trainingRequirement){
      try{
        setStatus('Running simulation…');
        const payload = { ...baseJson, full_automation_requirements_training: trainingRequirement };
        const blob = new Blob([JSON.stringify(payload)], { type: 'application/json' });
        const form = new FormData(); form.append('file', blob, 'scenario.json');
        const endpoint = (window.FTMSim && FTMSim.apiEndpoint) ? FTMSim.apiEndpoint : 'http://localhost:8000';
        const url = endpoint.replace(/\/$/, '') + '/run-csv';
        const res = await fetch(url, { method: 'POST', body: form });
        if (!res.ok){ throw new Error('API request failed'); }
        const csvText = await res.text();
        const data = parseCSV(csvText);
        const title = newName; const keyBase = title.trim().toLowerCase().replace(/[^a-z0-9]+/g,'_').replace(/^_+|_+$/g,'');
        let key = keyBase || `scenario_${Date.now()}`; let i=1; while (scenarioDefs.some(s => s.value === key)) key = `${keyBase}_${i++}`;
        function remapToSuffixed(data){
          const cols = {}; for (const k of Object.keys(data.cols)) cols[k] = data.cols[k].slice();
          const mapping = [ ['GWP', `GWP_${key}`], ['Largest_Training_Run', `Largest_Training_Run_${key}`], ['Unemployment_Rate', `Unemployment_Rate_${key}`], ['Goods_Automation', `Goods_Automation_${key}`], ['RND_Automation', `RND_Automation_${key}`] ];
          for (const [from,to] of mapping){ if (cols[from]) cols[to] = cols[from]; }
          return { headers: Object.keys(cols), cols: cols };
        }
        const remapped = remapToSuffixed(data);
        dataByScenario[key] = { type: 'custom', data: remapped };
        addScenarioFromJsonObject(payload, title, key);
        setStatus('Simulation done.');
      } catch(err){ console.error(err); setStatus('Simulation failed.', true); }
    }

    try {
      renderScenarioMenu();
      renderAll(true);
      if (baseData.headers.length){ setStatus(''); }
    } catch (err){ console.error(err); setStatus('Failed: ' + (err && err.message ? err.message : 'unknown error'), true); }
  });
})(); 