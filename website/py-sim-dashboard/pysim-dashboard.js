(function(){
  async function apiGet(base, path){
    const res = await fetch(base + path);
    if(!res.ok) throw new Error('GET ' + path + ' failed');
    return res.json();
  }
  async function apiPost(base, path, body){
    const res = await fetch(base + path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body || {})
    });
    if(!res.ok) throw new Error('POST ' + path + ' failed');
    return res.json();
  }

  function el(id){ return document.getElementById(id); }

  async function fetchCsvText(url){
    const res = await fetch(url);
    if(!res.ok) throw new Error('GET ' + url + ' failed');
    return res.text();
  }
  function parseCsv(text){
    const lines = text.trim().split(/\r?\n/);
    const headers = lines[0].split(',');
    const rows = lines.slice(1).map(line => {
      const parts = line.split(',');
      const obj = {};
      headers.forEach((h, i) => obj[h.trim()] = (parts[i] || '').trim());
      return obj;
    });
    return { headers, rows };
  }

  // Helper utilities for tolerant CSV field access
  function valueFromKeys(obj, keys){
    for(const k of keys){
      if(obj[k] !== undefined && obj[k] !== '') return obj[k];
      // Try common normalized variants
      const alt = (k || '').toString();
      const alts = [alt, alt.toLowerCase(), alt.toUpperCase()];
      for(const a of alts){ if(obj[a] !== undefined && obj[a] !== '') return obj[a]; }
    }
    return undefined;
  }
  function numberFromKeys(obj, keys){
    const v = valueFromKeys(obj, keys);
    if(v === undefined) return NaN;
    let s = String(v).trim();
    s = s.replace(/,/g, '');
    s = s.replace(/%/g, '');
    s = s.replace(/e\+/i,'e+').replace(/e\-/i,'e-');
    if(s === '' || s.toLowerCase() === 'nan' || s.toLowerCase() === 'null') return NaN;
    const n = Number(s);
    return Number.isFinite(n) ? n : NaN;
  }
  function extractSeries(rows, xKeys, yKeys){
    const x = [], y = [];
    rows.forEach(r => {
      const xv = numberFromKeys(r, xKeys);
      const yv = numberFromKeys(r, yKeys);
      if(Number.isFinite(xv) && Number.isFinite(yv)){
        x.push(xv);
        y.push(yv);
      }
    });
    return { x, y };
  }
  function fractionToPercentIfLikely(values){
    const nums = values.filter(v => Number.isFinite(v));
    if(!nums.length) return values;
    const max = Math.max(...nums);
    const min = Math.min(...nums);
    if(min >= 0 && max <= 1.5) return values.map(v => Number.isFinite(v) ? v * 100 : v);
    return values;
  }

  // Scenario color support (match model overlay behavior)
  let SCENARIO_COLORS = {}; // name -> color
  async function loadScenarioColors(apiBase){
    try{
      const payload = await apiGet(apiBase, '/scenarios');
      (payload.scenarios || []).forEach(s => {
        if(s && typeof s.name === 'string' && s.color){
          SCENARIO_COLORS[s.name] = s.color;
        }
      });
    } catch(e){ /* ignore; colors will fallback */ }
  }
  function colorFor(name){
    return SCENARIO_COLORS[name]; // may be undefined; Plotly will choose default
  }

  let resizeBound = false;
  function ensureLayout(){
    // Create a 2x2 grid for plots if not present
    const grid = el('pysim-plots');
    if(grid) return grid;
    const root = el('pysim-dashboard');
    const container = document.createElement('div');
    container.id = 'pysim-plots';
    container.style.display = 'grid';
    container.style.width = '100%';
    container.style.maxWidth = '900px';
    container.style.margin = '0 auto';
    container.style.boxSizing = 'border-box';
    container.style.gridTemplateColumns = 'minmax(0, 1fr) minmax(0, 1fr)';
    container.style.gridTemplateRows = '1fr 1fr';
    container.style.gap = '10px';
    container.style.justifyItems = 'center';

    const plots = [
      { id: 'plot-gdp', title: 'GDP (proxy)' },
      { id: 'plot-automation', title: 'Automation % (goods only)' },
      { id: 'plot-training', title: 'Largest run (FLOP)' },
      { id: 'plot-unemployment', title: 'Unemployment %' }
    ];
    plots.forEach(p => {
      const div = document.createElement('div');
      div.id = p.id;
      div.style.minHeight = '260px';
      div.style.width = '100%';
      div.style.maxWidth = '440px';
      div.style.margin = '0 auto';
      div.style.border = '1px solid #eee';
      container.appendChild(div);
    });
    root.appendChild(container);

    applyResponsiveGrid(container);
    if(!resizeBound){
      window.addEventListener('resize', () => {
        const g = el('pysim-plots');
        if(g){
          applyResponsiveGrid(g);
          try{
            ['plot-gdp','plot-gwp','plot-automation','plot-training','plot-unemployment'].forEach(id => {
              const node = el(id);
              if(node && window.Plotly && Plotly.Plots && Plotly.Plots.resize){
                Plotly.Plots.resize(node);
              }
            });
          } catch(e){}
        }
      });
      resizeBound = true;
    }
    return container;
  }

  function applyResponsiveGrid(container){
    const twoCols = container.clientWidth >= 900;
    container.style.gridTemplateColumns = twoCols ? 'minmax(0, 1fr) minmax(0, 1fr)' : 'minmax(0, 1fr)';
  }

  function resolveGdpPlotId(){
    // Support either plot-gdp (new) or plot-gwp (legacy PHP)
    if(el('plot-gdp')) return 'plot-gdp';
    if(el('plot-gwp')) return 'plot-gwp';
    return 'plot-gdp';
  }

  const layoutCommon = { xaxis: { title: 'Year' }, margin: { t: 30, r: 10, l: 50, b: 40 }, showlegend: true };

  async function drawPlotsForJobs(apiBase, jobResults){
    ensureLayout();
    const gdpId = resolveGdpPlotId();

    // Fetch four CSVs per job, overlay traces across jobs
    const byJob = await Promise.all(jobResults.map(async jr => {
      const base = apiBase + '/results/' + jr.job_id;
      const urls = {
        gwp: base + '/gwp_data.csv',
        training: base + '/largest_training_run_data.csv',
        automation: base + '/automation_levels_data.csv',
        unemployment: base + '/unemployment_data.csv'
      };
      const [gwp, training, automation, unemployment] = await Promise.all([
        fetchCsvText(urls.gwp).then(parseCsv).catch(() => null),
        fetchCsvText(urls.training).then(parseCsv).catch(() => null),
        fetchCsvText(urls.automation).then(parseCsv).catch(() => null),
        fetchCsvText(urls.unemployment).then(parseCsv).catch(() => null)
      ]);
      return { label: jr.label || jr.filename || jr.job_id, gwp, training, automation, unemployment };
    }));

    // Build traces (match model overlay: line width 2; colors by scenario if known)
    const tracesGDP = [];
    const tracesAutomationGoods = [];
    const tracesTraining = [];
    const tracesUnemployment = [];

    byJob.forEach(({label, gwp, training, automation, unemployment}) => {
      if(gwp){
        const series = extractSeries(gwp.rows, ['Year','year','YEAR','Time','time','t'], ['GWP','GDP','gwp','gdp']);
        if(series.x.length) tracesGDP.push({ x: series.x, y: series.y, type: 'scatter', mode: 'lines', name: label, line: { width: 2, color: colorFor(label) } });
      }
      if(automation){
        const series = extractSeries(automation.rows, ['Year','year','YEAR','Time','time','t'], [
          'Goods_Automation_Percent','goods_automation_percent','GoodsAutomationPercent','Automation_Goods_Percent','Goods_Automation','automation_goods_percent','Goods Automation','GoodsAutomation',
          'Total_Automation_Percent','Overall_Automation_Percent','All_Automation_Percent','Weighted_Automation_Percent','Automation_Percent','Automation','Automation_Level','Automation Total Percent'
        ]);
        if(series.x.length){
          const y = fractionToPercentIfLikely(series.y);
          tracesAutomationGoods.push({ x: series.x, y, type: 'scatter', mode: 'lines', name: label + ' Goods', line: { width: 2, color: colorFor(label) } });
        }
      }
      if(training){
        const series = extractSeries(training.rows, ['Year','year','YEAR','Time','time','t'], [
          'Largest_Training_Run','Largest_Training_Run_FLOP','Largest_Training_Run_FLOPs','largest_training_run','Largest_Training_Run_(FLOPs)','Largest_Training_Run_Flops'
        ]);
        if(series.x.length) tracesTraining.push({ x: series.x, y: series.y, type: 'scatter', mode: 'lines', name: label, line: { width: 2, color: colorFor(label) } });
      }
      if(unemployment){
        const series = extractSeries(unemployment.rows, ['Year','year','YEAR','Time','time','t'], [
          'Unemployment_Rate_Percent','unemployment_rate_percent','Unemployment_Rate','Unemployment','unemployment_percent','Unemployment_%','UnemploymentPercent','UnemploymentRatePercent'
        ]);
        if(series.x.length){
          const y = fractionToPercentIfLikely(series.y);
          tracesUnemployment.push({ x: series.x, y, type: 'scatter', mode: 'lines', name: label, line: { width: 2, color: colorFor(label) } });
        }
      }
    });

    Plotly.newPlot(gdpId, tracesGDP, Object.assign({ title: 'GDP (proxy)' }, layoutCommon), {displayModeBar:false, responsive:true});
    Plotly.newPlot('plot-automation', tracesAutomationGoods, Object.assign({ title: 'Automation % (goods only)' }, layoutCommon), {displayModeBar:false, responsive:true});
    Plotly.newPlot('plot-training', tracesTraining, Object.assign({ title: 'Largest run (FLOP)' }, layoutCommon), {displayModeBar:false, responsive:true});
    Plotly.newPlot('plot-unemployment', tracesUnemployment, Object.assign({ title: 'Unemployment %' }, layoutCommon), {displayModeBar:false, responsive:true});

    const container = el('pysim-plots');
    if(container) applyResponsiveGrid(container);
  }

  async function init(){
    const root = document.getElementById('pysim-dashboard');
    if(!root) return;
    const apiBase = root.getAttribute('data-api').replace(/\/$/, '');

    // Ensure controls and status containers exist
    let controls = document.getElementById('pysim-controls');
    if(!controls){
      controls = document.createElement('div');
      controls.id = 'pysim-controls';
      root.appendChild(controls);
    }
    let statusPre = document.getElementById('pysim-status');
    if(!statusPre){
      statusPre = document.createElement('pre');
      statusPre.id = 'pysim-status';
      statusPre.style.whiteSpace = 'pre-wrap';
      root.appendChild(statusPre);
    }

    controls.innerHTML = '';

    // Build upload form
    const form = document.createElement('div');
    form.style.margin = '12px 0 0 0';
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = '.json,application/json';
    input.multiple = true;
    input.style.marginRight = '10px';
    input.style.padding = '6px 8px';
    input.style.border = '1px solid #d1d5db';
    input.style.borderRadius = '6px';
    input.style.background = '#fff';
    const uploadBtn = document.createElement('button');
    uploadBtn.textContent = 'Upload & Run';
    uploadBtn.style.marginLeft = '0';
    uploadBtn.style.background = 'linear-gradient(90deg, #6366f1, #4f46e5)';
    uploadBtn.style.color = '#fff';
    uploadBtn.style.padding = '10px 14px';
    uploadBtn.style.border = 'none';
    uploadBtn.style.borderRadius = '8px';
    uploadBtn.style.cursor = 'pointer';
    uploadBtn.style.fontWeight = '600';
    uploadBtn.style.boxShadow = '0 4px 10px rgba(79,70,229,0.25)';
    uploadBtn.addEventListener('mouseenter', () => {
      uploadBtn.style.transform = 'translateY(-1px)';
      uploadBtn.style.boxShadow = '0 6px 14px rgba(79,70,229,0.3)';
    });
    uploadBtn.addEventListener('mouseleave', () => {
      uploadBtn.style.transform = 'translateY(0)';
      uploadBtn.style.boxShadow = '0 4px 10px rgba(79,70,229,0.25)';
    });
    form.appendChild(input);
    form.appendChild(uploadBtn);
    controls.appendChild(form);

    ensureLayout();

    // Place controls directly below the grid, aligned left
    const grid = el('pysim-plots');
    controls.style.width = '100%';
    controls.style.maxWidth = '900px';
    controls.style.margin = '10px auto 0 auto';
    controls.style.boxSizing = 'border-box';
    controls.style.display = 'flex';
    controls.style.justifyContent = 'flex-start';
    controls.style.alignItems = 'center';
    if(grid){
      try{
        root.insertBefore(controls, statusPre);
      } catch(e) {
        root.appendChild(controls);
      }
    }

    // Load scenario colors (if any) so overlays match model palette
    await loadScenarioColors(apiBase);

    // Optional: precomputed plots if available (no-op for new UI)
    try{ await apiGet(apiBase, '/race/precomputed/list'); } catch(e){ }

    uploadBtn.addEventListener('click', async () => {
      statusPre.textContent = 'Uploading...';
      const files = Array.from(input.files || []);
      if(!files.length){
        statusPre.textContent = 'Please select one or more JSON files.';
        return;
      }
      const fd = new FormData();
      files.forEach(f => fd.append('files', f, f.name));
      let resp;
      try{
        const res = await fetch(apiBase + '/upload', { method: 'POST', body: fd });
        if(!res.ok) throw new Error('Upload failed');
        resp = await res.json();
      } catch(e){
        statusPre.textContent = 'Upload error: ' + e.message;
        return;
      }

      const jobs = (resp.jobs || []);
      if(!jobs.length){
        statusPre.textContent = 'No jobs started.';
        return;
      }
      statusPre.textContent = 'Started ' + jobs.length + ' job(s). Polling...';

      // Poll until all done or any error
      const jobMap = Object.fromEntries(jobs.map(j => [j.job_id, j]));
      const pending = new Set(jobs.map(j => j.job_id));

      const poll = setInterval(async () => {
        try{
          for(const id of Array.from(pending)){
            const st = await apiGet(apiBase, '/status/' + id);
            jobMap[id].status = st.status;
            if(st.status === 'done' || st.status === 'error'){
              pending.delete(id);
            }
          }
          statusPre.textContent = 'Remaining: ' + pending.size + ' / ' + jobs.length;
          if(pending.size === 0){
            clearInterval(poll);
            await drawPlotsForJobs(apiBase, jobs);
            statusPre.textContent = 'All jobs completed.';
          }
        } catch(e){
          statusPre.textContent = 'Polling error: ' + e.message;
          clearInterval(poll);
        }
      }, 1500);
    });
  }

  if(document.readyState === 'loading'){
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})(); 