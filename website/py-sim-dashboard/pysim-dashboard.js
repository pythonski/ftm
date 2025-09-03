(function(){
  async function apiGet(base, path){
    const res = await fetch(base + path);
    if(!res.ok) throw new Error('GET ' + path + ' failed');
    return res.json();
  }

  function el(id){ return document.getElementById(id); }

  async function fetchText(url){
    const res = await fetch(url);
    if(!res.ok) throw new Error('GET ' + url + ' failed');
    return res.text();
  }

  function ensureLayout(){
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
      div.style.display = 'flex';
      div.style.flexDirection = 'column';
      div.style.alignItems = 'center';
      div.style.justifyContent = 'flex-start';

      const h = document.createElement('div');
      h.textContent = p.title;
      h.style.fontWeight = '600';
      h.style.fontSize = '14px';
      h.style.padding = '6px 8px';
      h.style.alignSelf = 'flex-start';
      div.appendChild(h);

      const img = document.createElement('img');
      img.style.maxWidth = '100%';
      img.style.height = 'auto';
      img.style.display = 'block';
      img.alt = p.title;
      div.appendChild(img);

      const caption = document.createElement('div');
      caption.className = 'pysim-caption';
      caption.style.fontSize = '12px';
      caption.style.color = '#555';
      caption.style.marginTop = '6px';
      caption.style.alignSelf = 'flex-start';
      div.appendChild(caption);

      container.appendChild(div);
    });
    root.appendChild(container);

    applyResponsiveGrid(container);
    window.addEventListener('resize', () => {
      const g = el('pysim-plots');
      if(g) applyResponsiveGrid(g);
    });
    return container;
  }

  function applyResponsiveGrid(container){
    const twoCols = container.clientWidth >= 900;
    container.style.gridTemplateColumns = twoCols ? 'minmax(0, 1fr) minmax(0, 1fr)' : 'minmax(0, 1fr)';
  }

  function setImage(divId, src, captionText){
    const div = el(divId);
    if(!div) return;
    const img = div.querySelector('img');
    const caption = div.querySelector('.pysim-caption');
    if(img){
      img.src = src;
      img.style.visibility = 'visible';
    }
    if(caption){
      caption.textContent = captionText || '';
      caption.style.display = captionText ? 'block' : 'none';
    }
  }

  async function drawPngsForJobs(apiBase, jobs){
    ensureLayout();

    // Attempt to fetch pre-rendered PNGs saved by the backend. We try multiple
    // canonical filenames per panel to match server outputs.
    const candidates = (jobId) => ({
      gdp: [
        `/results/${jobId}/gwp.png`,
        `/results/${jobId}/gdp.png`
      ],
      automation: [
        `/results/${jobId}/automation_levels.png`,
        `/results/${jobId}/automation.png`
      ],
      training: [
        `/results/${jobId}/largest_training_run.png`,
        `/results/${jobId}/training.png`
      ],
      unemployment: [
        `/results/${jobId}/unemployment.png`,
        `/results/${jobId}/unemployment_rate.png`
      ]
    });

    async function pickFirstAvailable(urls){
      for(const u of urls){
        try{
          const res = await fetch(apiBase + u, { method: 'HEAD' });
          if(res.ok) return apiBase + u + `?t=${Date.now()}`; // cache-bust
        } catch(e){}
      }
      return '';
    }

    // For multi-job uploads, we will show the first job's PNG in each panel
    // and include a caption listing all scenario labels.
    const labels = jobs.map(j => j.label || j.filename || j.job_id);
    const captionText = labels.length > 1 ? ('Scenarios: ' + labels.join(', ')) : '';

    // Use the first job that has images available for each panel
    const chosen = { gdp: '', automation: '', training: '', unemployment: '' };
    for(const job of jobs){
      const cand = candidates(job.job_id);
      if(!chosen.gdp) chosen.gdp = await pickFirstAvailable(cand.gdp);
      if(!chosen.automation) chosen.automation = await pickFirstAvailable(cand.automation);
      if(!chosen.training) chosen.training = await pickFirstAvailable(cand.training);
      if(!chosen.unemployment) chosen.unemployment = await pickFirstAvailable(cand.unemployment);
      if(chosen.gdp && chosen.automation && chosen.training && chosen.unemployment) break;
    }

    setImage('plot-gdp', chosen.gdp, captionText);
    setImage('plot-automation', chosen.automation, captionText);
    setImage('plot-training', chosen.training, captionText);
    setImage('plot-unemployment', chosen.unemployment, captionText);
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
            await drawPngsForJobs(apiBase, jobs);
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