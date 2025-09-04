(function(){
  function $(sel){ return document.querySelector(sel); }

  document.addEventListener('DOMContentLoaded', function(){
    const form = $('#ftm-sim-form');
    if (!form) return;
    const fileInput = $('#ftm-sim-file');
    const status = $('#ftm-sim-status');
    const imgGWP = $('#img-gwp');
    const imgUnemp = $('#img-unemp');
    const imgLTR = $('#img-ltr');
    const imgAuto = $('#img-auto');

    function setStatus(text, isError){
      status.textContent = text || '';
      status.style.color = isError ? 'crimson' : '#222';
    }

    function hideAll(){
      imgGWP.style.display = 'none';
      imgUnemp.style.display = 'none';
      imgLTR.style.display = 'none';
      imgAuto.style.display = 'none';
      imgGWP.removeAttribute('src');
      imgUnemp.removeAttribute('src');
      imgLTR.removeAttribute('src');
      imgAuto.removeAttribute('src');
    }

    form.addEventListener('submit', async function(e){
      e.preventDefault();
      setStatus('Uploading and running simulation…');
      hideAll();

      try {
        if (!fileInput.files || !fileInput.files[0]){
          setStatus('Please choose a JSON file first.', true);
          return;
        }
        const formData = new FormData();
        formData.append('file', fileInput.files[0]);

        const endpoint = (window.FTMSim && FTMSim.apiEndpoint) ? FTMSim.apiEndpoint : 'http://localhost:8000';
        const url = endpoint.replace(/\/$/, '') + '/run';

        const res = await fetch(url, { method: 'POST', body: formData });
        const data = await res.json();
        if (!res.ok || !data || data.status !== 'ok'){
          throw new Error((data && data.message) || 'API error');
        }

        const images = data.images || {};
        if (images['gwp.png']){ imgGWP.src = images['gwp.png']; imgGWP.style.display = 'block'; }
        if (images['unemployment_rate.png']){ imgUnemp.src = images['unemployment_rate.png']; imgUnemp.style.display = 'block'; }
        if (images['largest_training_run.png']){ imgLTR.src = images['largest_training_run.png']; imgLTR.style.display = 'block'; }
        if (images['automation_percent.png']){ imgAuto.src = images['automation_percent.png']; imgAuto.style.display = 'block'; }

        setStatus('Done.');
      } catch (err){
        console.error(err);
        setStatus('Failed: ' + (err && err.message ? err.message : 'unknown error'), true);
      }
    });
  });
})(); 