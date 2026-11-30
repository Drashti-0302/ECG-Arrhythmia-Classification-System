'use strict';
const $ = id => document.getElementById(id);
let ecgChart = null, trainingChart = null, lastResult = null, imagePreviewUrl = null;

const COLORS = {N:'#34d399',S:'#fbbf24',V:'#fb7185',F:'#a78bfa',Q:'#94a3b8'};
const LABELS = {N:'Normal',S:'Supraventricular',V:'Ventricular',F:'Fusion',Q:'Unknown / paced'};

function showError(message) {
  $('error-container').textContent = message;
  $('error-container').classList.remove('hidden');
}
function clearError() { $('error-container').classList.add('hidden'); }

async function api(url, options={}) {
  const response = await fetch(url, {
    headers: {'Content-Type':'application/json', ...(options.headers||{})},
    ...options
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || data.message || `Server error ${response.status}`);
  return data;
}

async function refreshModelStatus() {
  try {
    const s = await api('/api/status');
    if (!s.trained) {
      $('training-status').textContent = 'Model not trained yet — follow README steps.';
      $('training-metrics').textContent = s.message;
      $('btn-analyze').disabled = true;
      $('btn-load-record').disabled = true;
      return;
    }
    $('training-status').textContent = 'Real MIT-BIH CNN loaded · ready for inference';
    $('training-metrics').textContent =
      `1D CNN held-out subject-wise test accuracy: ${(s.accuracy*100).toFixed(2)}% · test beats: ${s.test_beats.toLocaleString()} · classes: N, S, V, F, Q.`;
    const imageStatus = document.getElementById('image-model-status');
    if (imageStatus) imageStatus.textContent = s.image_trained ? `2D image CNN ready · held-out accuracy ${(s.image_accuracy*100).toFixed(2)}%` : '2D image CNN not trained yet — run python train_image_model.py';
    $('btn-analyze').disabled = false;
    const select = $('mit-record-select');
    select.innerHTML = '';
    s.test_records.forEach(id => {
      const option = document.createElement('option');
      option.value = id; option.textContent = `Record ${id} (held-out test)`;
      select.appendChild(option);
    });
    $('btn-load-record').disabled = s.test_records.length === 0;
  } catch (e) {
    $('training-status').textContent = 'Cannot connect to local Python server.';
    $('training-metrics').textContent = 'Start the app with: python app.py';
    $('btn-analyze').disabled = true;
    $('btn-load-record').disabled = true;
  }
}

function renderResult(result) {
  lastResult = result;
  const values = result.values;
  const stride = result.display_stride || 1;
  const fs = result.sample_rate || 360;
  const beats = result.beats || [];
  const counts = {N:0,S:0,V:0,F:0,Q:0};
  beats.forEach(b => counts[b.predicted_class]++);
  const abnormal = beats.filter(b => b.predicted_class !== 'N').length;
  const normalPercent = beats.length ? counts.N / beats.length * 100 : 0;
  const meanConfidence = beats.length ? beats.reduce((a,b)=>a+b.confidence,0)/beats.length : 0;
  const avg = values.reduce((a,b)=>a+b,0)/Math.max(values.length,1);
  const peak = Math.max(...values);
  const points = values.map((v,i)=>({x:i*stride/fs,y:v}));
  const classData = Object.keys(COLORS).map(cls => ({
    type:'scatter', label:`${cls} · ${LABELS[cls]}`,
    data:beats.filter(b=>b.predicted_class===cls).map(b=>({x:b.time,y:values[Math.min(Math.floor(b.sample/stride),values.length-1)]})),
    backgroundColor:COLORS[cls], borderColor:COLORS[cls], pointRadius:5, pointHoverRadius:7
  }));
  if (ecgChart) ecgChart.destroy();
  ecgChart = new Chart($('ecg-chart'), {
    type:'line',
    data:{datasets:[
      {label:'Filtered ECG',data:points,borderColor:'#38bdf8',borderWidth:1.5,pointRadius:0,fill:false,tension:0},
      ...classData
    ]},
    options:{responsive:true,maintainAspectRatio:false,animation:false,parsing:false,
      interaction:{mode:'nearest',intersect:false},
      scales:{x:{type:'linear',title:{display:true,text:'Time (seconds)',color:'#94a3b8'},ticks:{color:'#94a3b8'}},
              y:{title:{display:true,text:'Amplitude (normalized / mV)',color:'#94a3b8'},ticks:{color:'#94a3b8'}}},
      plugins:{legend:{labels:{color:'#cbd5e1'}},tooltip:{callbacks:{label:ctx=>{
        const b=beats.find(x=>Math.abs(x.time-ctx.parsed.x)<0.0001);
        return b ? `${b.predicted_class} (${LABELS[b.predicted_class]}) · ${(b.confidence*100).toFixed(1)}% confidence` : `ECG: ${ctx.parsed.y.toFixed(3)}`;
      }}}}}
  });

  $('results-container').classList.remove('hidden');
  $('metric-total-points').textContent = result.original_points.toLocaleString();
  $('metric-anomalies').textContent = `${abnormal} / ${beats.length}`;
  $('metric-health-score').textContent = `${normalPercent.toFixed(1)}%`;
  $('metric-health-label').textContent = 'Fraction classified as N (normal beat)';
  $('metric-confidence').textContent = `${(meanConfidence*100).toFixed(1)}%`;
  $('metric-status-text').textContent = abnormal ? `${abnormal} non-N beats predicted` : 'All beats predicted N';
  $('metric-status-dot').className = 'status-indicator ' + (abnormal?'abnormal':'normal');
  $('summary-avg').textContent = avg.toFixed(3);
  $('summary-peak').textContent = peak.toFixed(3);
  $('summary-ratio').textContent = `${(beats.length?abnormal/beats.length*100:0).toFixed(1)}%`;
  const actualAvailable = beats.some(b=>b.actual_class);
  let comparison = '';
  if (actualAvailable) {
    const matched = beats.filter(b=>b.actual_class===b.predicted_class).length;
    comparison = ` Reference annotation agreement in this preview: ${(matched/beats.length*100).toFixed(1)}% (${matched}/${beats.length}).`;
  }
  $('summary-text').textContent =
    `${result.source}. ${beats.length} beats classified using the real MIT-BIH-trained five-class CNN. Predicted classes: `+
    Object.entries(counts).map(([k,v])=>`${k}: ${v}`).join(' · ')+`.${comparison} These are research-model outputs, not medical diagnoses.`;
  const detail = document.getElementById('beat-breakdown');
  if (detail) {
    detail.innerHTML = '';
    Object.entries(counts).forEach(([cls,count])=>{
      const div=document.createElement('div');div.className='card';
      div.innerHTML=`<div class="small-label">${cls} · ${LABELS[cls]}</div><div class="card-title">${count}</div>`;
      detail.appendChild(div);
    });
  }
  const actualAccuracy = actualAvailable ? beats.filter(b=>b.actual_class===b.predicted_class).length/beats.length : null;
  const payload = {
    points:result.original_points, beats:beats.length, anomalies:abnormal,
    normalPercent, meanConfidence, source:result.source, record:result.record||null,
    actualAccuracy, counts, note:'Real MIT-BIH trained model; educational research prototype, not a diagnostic device.'
  };
  try { sessionStorage.setItem('ecgDLResults',JSON.stringify(payload)); } catch (_) {}
  $('results-container').scrollIntoView({behavior:'smooth',block:'start'});
}

function parseCSV(rows) {
  const values=[];
  for (const row of rows) {
    if (!row || !row.length) continue;
    const cells=row.map(v=>String(v).trim());
    let value=null;
    if (cells.length>=2 && cells[1]!=='' && Number.isFinite(Number(cells[1]))) value=Number(cells[1]);
    else if (cells.length===1 && cells[0]!=='' && Number.isFinite(Number(cells[0]))) value=Number(cells[0]);
    if (value!==null) values.push(value);
  }
  if (values.length<300) throw new Error('Please upload at least 300 numeric ECG samples. Header rows are okay.');
  if (values.length>200000) throw new Error('Maximum 200,000 samples per CSV upload.');
  return values;
}

async function withLoading(fn) {
  clearError(); $('loading-overlay').classList.remove('hidden');
  try { await fn(); } catch(e) { showError(e.message); }
  finally { $('loading-overlay').classList.add('hidden'); }
}

$('btn-refresh-model').addEventListener('click',refreshModelStatus);
$('btn-load-record').addEventListener('click',()=>withLoading(async()=>{
  const id=$('mit-record-select').value;
  if(!id) throw new Error('Choose a held-out MIT-BIH record.');
  const result=await api(`/api/record/${encodeURIComponent(id)}`);
  $('file-name-display').textContent=`MIT-BIH record ${id} · ${result.lead}`;
  renderResult(result);
}));
$('btn-analyze').addEventListener('click',()=>withLoading(async()=>{
  const file=$('csv-file-input').files[0];
  if(!file) throw new Error('Choose a CSV file first.');
  const sampleRate=Number($('sample-rate').value);
  if(!Number.isFinite(sampleRate)||sampleRate<100||sampleRate>2000) throw new Error('Enter a sampling frequency between 100 and 2000 Hz.');
  const text=await file.text();
  const parsed=Papa.parse(text,{skipEmptyLines:true});
  const values=parseCSV(parsed.data);
  const result=await api('/api/predict',{method:'POST',body:JSON.stringify({values,sample_rate:sampleRate})});
  result.source=`Uploaded CSV: ${file.name}`;
  $('file-name-display').textContent=file.name;
  renderResult(result);
}));
$('csv-file-input').addEventListener('change',e=>{
  $('file-name-display').textContent=e.target.files[0]?.name||'No file selected.';
  clearError();
});
function reset(){
  if(ecgChart){ecgChart.destroy();ecgChart=null;}
  lastResult=null;$('csv-file-input').value='';$('file-name-display').textContent='No file selected.';
  $('results-container').classList.add('hidden');clearError();
}
$('btn-reset').addEventListener('click',reset);
$('btn-summary-reset').addEventListener('click',reset);
$('btn-go-results').addEventListener('click',()=>location.href='results.html');
$('btn-export').addEventListener('click',()=>{
  if(!lastResult){showError('Analyze a recording before exporting.');return;}
  const beats=lastResult.beats||[];
  const rows=[['Sample','Time (s)','Predicted class','Description','Confidence','Reference class']];
  beats.forEach(b=>rows.push([b.sample,b.time,b.predicted_class,b.description,b.confidence,b.actual_class||'']));
  const csv=rows.map(row=>row.map(v=>`"${String(v??'').replace(/"/g,'""')}"`).join(',')).join('\r\n');
  const blob=new Blob([csv],{type:'text/csv;charset=utf-8'});
  const url=URL.createObjectURL(blob),a=document.createElement('a');
  a.href=url;a.download='mitbih-ecg-beat-predictions.csv';a.click();URL.revokeObjectURL(url);
});
// ECG image upload is handled by the separate 2D CNN endpoint.
const imageInput = document.getElementById('ecg-image-input');
if (imageInput) {
  imageInput.addEventListener('change', () => {
    const file = imageInput.files[0];
    $('image-file-name').textContent = file ? file.name : 'No ECG image selected.';
    $('btn-analyze-image').disabled = !file;
    $('image-error').classList.add('hidden');
    $('image-result').classList.add('hidden');
    const preview = $('ecg-image-preview');
    if (imagePreviewUrl) URL.revokeObjectURL(imagePreviewUrl);
    if (file) {
      imagePreviewUrl = URL.createObjectURL(file);
      preview.src = imagePreviewUrl;
      preview.classList.remove('hidden');
    } else {
      preview.removeAttribute('src');
      preview.classList.add('hidden');
    }
  });
  $('btn-analyze-image').addEventListener('click', async () => {
    $('image-error').classList.add('hidden');
    $('loading-overlay').classList.remove('hidden');
    try {
      const file = imageInput.files[0];
      if (!file) throw new Error('Choose an ECG image first.');
      const form = new FormData();
      form.append('image', file);
      const response = await fetch('/api/predict-image', {method:'POST', body:form});
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || `Server error ${response.status}`);
      $('image-predicted-class').textContent = `${result.predicted_class} · ${result.description}`;
      $('image-confidence').textContent = `${(result.confidence*100).toFixed(1)}%`;
      $('image-description').textContent = `The 2D CNN assigned the highest probability to ${result.predicted_class}.`;
      const probs = $('image-probabilities');
      probs.innerHTML = '<div class="small-label mb-2">Class probabilities</div>';
      Object.entries(result.probabilities).forEach(([cls, value]) => {
        const row = document.createElement('div');
        row.className = 'flex justify-between small-label mb-1';
        const label = document.createElement('span'); label.textContent = cls;
        const score = document.createElement('span'); score.textContent = `${(value*100).toFixed(1)}%`;
        row.append(label, score); probs.appendChild(row);
      });
      $('image-result').classList.remove('hidden');
      $('image-result').scrollIntoView({behavior:'smooth', block:'nearest'});
    } catch (e) {
      $('image-error').textContent = e.message;
      $('image-error').classList.remove('hidden');
    } finally {
      $('loading-overlay').classList.add('hidden');
    }
  });
}

refreshModelStatus();
