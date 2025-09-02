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

  async function init(){
    const root = document.getElementById('pysim-dashboard');
    if(!root) return;
    const apiBase = root.getAttribute('data-api').replace(/\/$/, '');
    const controls = document.getElementById('pysim-controls');
    const statusPre = document.getElementById('pysim-status');
    const runBtn = document.getElementById('pysim-run');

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
            // TODO: Fetch CSVs and draw with Plotly here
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