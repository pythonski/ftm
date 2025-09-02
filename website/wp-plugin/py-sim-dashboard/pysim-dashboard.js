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
      headers.forEach((h, i) => obj[h] = parts[i]);
      return obj;
    });
    return { headers, rows };
  }

  function drawPlotsFromCsvs(baseUrl){
    // baseUrl must serve CSV files: gwp_data.csv, largest_training_run_data.csv, automation_levels_data.csv, unemployment_data.csv
    const urls = {
      gwp: baseUrl + '/gwp_data.csv',
      training: baseUrl + '/largest_training_run_data.csv',
      automation: baseUrl + '/automation_levels_data.csv',
      unemployment: baseUrl + '/unemployment_data.csv'
    };
    Promise.all([
      fetchCsvText(urls.gwp).then(parseCsv).catch(() => null),
      fetchCsvText(urls.training).then(parseCsv).catch(() => null),
      fetchCsvText(urls.automation).then(parseCsv).catch(() => null),
      fetchCsvText(urls.unemployment).then(parseCsv).catch(() => null)
    ]).then(([gwp, training, automation, unemployment]) => {
      if(gwp){
        const x = gwp.rows.map(r => Number(r.Year));
        const y = gwp.rows.map(r => Number(r.GWP));
        Plotly.newPlot('plot-gwp', [{ x, y, mode: 'lines', name: 'GWP' }], { title: 'GWP' }, {displayModeBar:false});
      }
      if(training){
        const x = training.rows.map(r => Number(r.Year));
        const y = training.rows.map(r => Number((r.Largest_Training_Run||'0').replace(/e\+/i,'e+').replace(/e\-/i,'e-')));
        Plotly.newPlot('plot-training', [{ x, y, mode: 'lines', name: 'Largest Training Run' }], { title: 'Largest Training Run (FLOPs)' }, {displayModeBar:false});
      }
      if(automation){
        const x = automation.rows.map(r => Number(r.Year));
        const goods = automation.rows.map(r => Number(r.Goods_Automation_Percent));
        const rnd = automation.rows.map(r => Number(r.RND_Automation_Percent));
        Plotly.newPlot('plot-automation', [
          { x, y: goods, mode: 'lines', name: 'Goods %' },
          { x, y: rnd, mode: 'lines', name: 'R&D %' }
        ], { title: 'Automation Levels (%)' }, {displayModeBar:false});
      }
      if(unemployment){
        const x = unemployment.rows.map(r => Number(r.Year));
        const y = unemployment.rows.map(r => Number(r.Unemployment_Rate_Percent));
        Plotly.newPlot('plot-unemployment', [{ x, y, mode: 'lines', name: 'Unemployment %' }], { title: 'Unemployment (%)' }, {displayModeBar:false});
      }
    }).catch(() => {});
  }

  async function init(){
    const root = document.getElementById('pysim-dashboard');
    if(!root) return;
    const apiBase = root.getAttribute('data-api').replace(/\/$/, '');
    const controls = document.getElementById('pysim-controls');
    const statusPre = document.getElementById('pysim-status');
    const runBtn = document.getElementById('pysim-run');

    // Pre-run: load Race scenario CSVs if available
    try{
      const pre = await apiGet(apiBase, '/race/precomputed/list');
      if(Array.isArray(pre.files) && pre.files.length){
        drawPlotsFromCsvs(apiBase + '/race/precomputed');
      }
    } catch(e){ /* ignore */ }

    // Load spec
    let spec;
    try{
      spec = await apiGet(apiBase, '/spec');
    } catch(e){
      statusPre.textContent = 'Failed to load spec: ' + e.message;
      return;
    }

    // Render a few example sliders (cap at 8 for brevity)
    const params = (spec.parameters || []).slice(0, 8);
    const inputs = {};
    params.forEach(p => {
      const wrapper = document.createElement('div');
      wrapper.style.margin = '8px 0';
      const label = document.createElement('label');
      label.textContent = p.label || p.name;
      label.style.display = 'block';
      const input = document.createElement('input');
      input.type = 'range';
      input.min = (p.min ?? 0);
      input.max = (p.max ?? 1);
      input.step = (p.step ?? (input.max - input.min) / 100) || 0.01;
      input.value = (p.default ?? input.min);
      const valueSpan = document.createElement('span');
      valueSpan.style.marginLeft = '8px';
      valueSpan.textContent = String(input.value);
      input.addEventListener('input', () => {
        valueSpan.textContent = String(input.value);
        inputs[p.name] = Number(input.value);
      });
      inputs[p.name] = Number(input.value);
      wrapper.appendChild(label);
      wrapper.appendChild(input);
      wrapper.appendChild(valueSpan);
      controls.appendChild(wrapper);
    });

    // Run
    runBtn.addEventListener('click', async () => {
      statusPre.textContent = 'Submitting job...';
      let job;
      try{
        job = await apiPost(apiBase, '/run', { params: inputs });
      } catch(e){
        statusPre.textContent = 'Failed to start job: ' + e.message;
        return;
      }
      const jobId = job.job_id;
      statusPre.textContent = 'Job ' + jobId + ' started. Polling status...';

      // poll
      const poll = setInterval(async () => {
        try{
          const st = await apiGet(apiBase, '/status/' + jobId);
          statusPre.textContent = JSON.stringify(st, null, 2);
          if(st.status === 'done'){
            clearInterval(poll);
            const listing = await apiGet(apiBase, '/results/' + jobId + '/list');
            statusPre.textContent += '\nFiles: ' + (listing.files || []).join(', ');
            // draw from job results
            const base = apiBase + '/results/' + jobId;
            drawPlotsFromCsvs(base);
          }
          if(st.status === 'error'){
            clearInterval(poll);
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