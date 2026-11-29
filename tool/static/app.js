const state = { files: [], results: [], selectedIndex: 0, busy: false };

const elements = {
  imagePicker: document.querySelector('#image-picker'),
  folderPicker: document.querySelector('#folder-picker'),
  imageList: document.querySelector('#image-list'),
  imageCount: document.querySelector('#image-count'),
  image: document.querySelector('#preview-image'),
  imageStage: document.querySelector('#image-stage'),
  welcome: document.querySelector('#welcome-state'),
  imageBadge: document.querySelector('#image-badge'),
  imageName: document.querySelector('#current-filename'),
  sequence: document.querySelector('#sequence'),
  dimensions: document.querySelector('#image-dimensions'),
  predict: document.querySelector('#predict-button'),
  progress: document.querySelector('#progress-wrap'),
  progressLabel: document.querySelector('#progress-label'),
  resultState: document.querySelector('#result-state'),
  diagnosis: document.querySelector('#diagnosis-text'),
  modelStatus: document.querySelector('#model-status'),
  modelLight: document.querySelector('#model-light'),
  toast: document.querySelector('#toast'),
};

const measureNames = ['FMF', 'FMA', 'IFA', 'PL_Dist'];
const normalRanges = {
  FMF: '78.8~87.0 deg',
  FMA: '68.01~78.03 deg',
  IFA: '74.75~82.98 deg',
};
const exportPaths = { excel: '/api/export/excel', labelme: '/api/export/labelme', 'info-images': '/api/export/info-images' };
let toastTimer;

function showToast(message) {
  elements.toast.textContent = message;
  elements.toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => elements.toast.classList.remove('show'), 3600);
}

function setBusy(busy, message = 'Running model inference...') {
  state.busy = busy;
  elements.predict.disabled = busy || state.files.length === 0;
  elements.progress.hidden = !busy;
  elements.progressLabel.textContent = message;
  document.querySelectorAll('.export-button').forEach(button => {
    button.disabled = busy || state.results.length === 0;
  });
}

async function checkStatus() {
  try {
    const response = await fetch('/api/status');
    const status = await response.json();
    elements.modelStatus.textContent = status.ready ? 'Models ready' : 'Model weights missing';
    elements.modelLight.classList.toggle('offline', !status.ready);
    if (!status.ready) showToast('Model weights are missing. See web/README.md.');
  } catch {
    elements.modelStatus.textContent = 'Local service disconnected';
    elements.modelLight.classList.add('offline');
  }
}

function addFiles(fileList) {
  const allowed = /\.(png|jpe?g|bmp|tiff?)$/i;
  const incoming = [...fileList].filter(file => allowed.test(file.name));
  if (!incoming.length) {
    showToast('Choose PNG, JPG, BMP, or TIFF images.');
    return;
  }
  const seen = new Set(state.files.map(file => `${file.name}:${file.size}:${file.lastModified}`));
  incoming.forEach(file => {
    const key = `${file.name}:${file.size}:${file.lastModified}`;
    if (!seen.has(key)) state.files.push(file);
    seen.add(key);
  });
  state.results = [];
  state.selectedIndex = 0;
  renderList();
  showSelectedImage();
  setBusy(false);
  elements.resultState.textContent = 'Ready';
  elements.resultState.className = 'result-state';
  renderMeasurements(null);
}

function renderList() {
  elements.imageCount.textContent = String(state.files.length);
  if (!state.files.length) {
    elements.imageList.innerHTML = '<div class="empty-list"><span class="empty-glyph" aria-hidden="true">＋</span><p>Add ultrasound images<br />to start a sequence</p></div>';
    return;
  }
  elements.imageList.replaceChildren(...state.files.map((file, index) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = `image-item${index === state.selectedIndex ? ' active' : ''}`;
    button.setAttribute('aria-label', `Show ${file.name}`);
    const thumbnail = document.createElement('img');
    thumbnail.className = 'thumb';
    thumbnail.alt = '';
    thumbnail.src = URL.createObjectURL(file);
    const copy = document.createElement('span');
    copy.className = 'item-copy';
    const name = document.createElement('span');
    name.className = 'item-name';
    name.textContent = file.name;
    const label = document.createElement('span');
    label.className = 'item-status';
    label.textContent = state.results[index] ? 'Complete' : `Image ${String(index + 1).padStart(2, '0')}`;
    const dot = document.createElement('span');
    dot.className = `item-dot${state.results[index] ? ' done' : ''}`;
    copy.append(name, label);
    button.append(thumbnail, copy, dot);
    button.addEventListener('click', () => selectImage(index));
    return button;
  }));
}

function selectImage(index) {
  if (index < 0 || index >= state.files.length) return;
  state.selectedIndex = index;
  renderList();
  showSelectedImage();
  renderMeasurements(state.results[index] || null);
}

function showSelectedImage() {
  const file = state.files[state.selectedIndex];
  if (!file) {
    elements.image.hidden = true;
    elements.imageBadge.hidden = true;
    elements.welcome.hidden = false;
    elements.imageName.textContent = 'No image selected';
    elements.sequence.textContent = '— / —';
    elements.dimensions.textContent = 'Waiting for image';
    return;
  }
  const result = state.results[state.selectedIndex];
  elements.image.src = result?.annotated_image
    ? `data:image/jpeg;base64,${result.annotated_image}`
    : URL.createObjectURL(file);
  elements.image.alt = `${file.name}${result ? ' analysis result' : ' original ultrasound image'}`;
  elements.image.hidden = false;
  elements.welcome.hidden = true;
  elements.imageName.textContent = file.name;
  elements.sequence.textContent = `${state.selectedIndex + 1} / ${state.files.length}`;
  elements.imageBadge.hidden = !result;
  elements.imageBadge.textContent = result?.det_success ? 'ROI detected' : 'ROI not detected';
  elements.image.onload = () => {
    elements.dimensions.textContent = `${elements.image.naturalWidth} × ${elements.image.naturalHeight} px`;
  };
}

function renderDiagnosis(text) {
  const lines = text.split(/\r?\n/);
  elements.diagnosis.replaceChildren();
  lines.forEach((line, index) => {
    const normalizedLine = line.trimStart();
    const lineElement = document.createElement('span');
    lineElement.className = 'diagnosis-line';
    if (normalizedLine.startsWith('[!]') || normalizedLine.startsWith('ROI detection failed')) {
      lineElement.classList.add('warning');
    } else if (normalizedLine.startsWith('->') || normalizedLine.startsWith('ROI detected successfully')) {
      lineElement.classList.add('normal');
    }
    lineElement.textContent = line;
    elements.diagnosis.append(lineElement);
    if (index < lines.length - 1) elements.diagnosis.append(document.createElement('br'));
  });
}

function renderMeasurements(result) {
  const cards = document.querySelectorAll('.measurement');
  cards.forEach((card, index) => {
    const value = result?.clinical?.[measureNames[index]];
    const unit = index === 3 ? 'px' : 'deg';
    const output = card.querySelector('strong');
    output.replaceChildren();
    output.append(document.createTextNode(value == null ? '—' : Number(value).toFixed(2)));

    const unitLabel = document.createElement('small');
    unitLabel.textContent = unit;
    output.append(unitLabel);

    const normalRange = normalRanges[measureNames[index]];
    if (normalRange) {
      const rangeLabel = document.createElement('small');
      rangeLabel.className = 'measurement-range';
      rangeLabel.textContent = `normal: ${normalRange}`;
      output.append(rangeLabel);
    }
  });
  if (!result) {
    elements.resultState.textContent = 'Ready';
    elements.resultState.className = 'result-state';
    renderDiagnosis('ROI detection, measurements, and model-generated notes will appear here after analysis.');
  } else {
    elements.resultState.textContent = result.det_success ? 'Complete' : 'Not detected';
    elements.resultState.className = `result-state ${result.det_success ? 'complete' : 'failed'}`;
    renderDiagnosis(`${result.det_success ? 'ROI detected successfully' : 'ROI detection failed'}\n\n${result.diagnosis || 'No measurement summary available.'}`);
  }
  document.querySelectorAll('.export-button').forEach(button => {
    button.disabled = state.results.length === 0 || state.busy;
  });
}

async function predict() {
  if (!state.files.length || state.busy) return;
  setBusy(true, `Submitting ${state.files.length} image(s)...`);
  elements.resultState.textContent = 'Analyzing';
  elements.resultState.className = 'result-state';
  const form = new FormData();
  state.files.forEach(file => form.append('files', file, file.name));
  try {
    const response = await fetch('/api/predict', { method: 'POST', body: form });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || 'Analysis failed.');
    state.results = payload.results;
    renderList();
    showSelectedImage();
    renderMeasurements(state.results[state.selectedIndex] || null);
    showToast(`Analysis complete for ${state.results.length} image(s).`);
  } catch (error) {
    elements.resultState.textContent = 'Error';
    elements.resultState.className = 'result-state failed';
    showToast(error.message || 'Could not connect to the local inference service.');
  } finally {
    setBusy(false);
  }
}

async function exportResults(kind) {
  if (!state.results.length || state.busy) return;
  setBusy(true, 'Preparing export...');
  const form = new FormData();
  state.files.forEach(file => form.append('files', file, file.name));
  form.append('results_json', JSON.stringify(state.results));
  try {
    const response = await fetch(exportPaths[kind], { method: 'POST', body: form });
    if (!response.ok) {
      const payload = await response.json();
      throw new Error(payload.detail || 'Export failed.');
    }
    const blob = await response.blob();
    const extension = kind === 'excel' ? 'xlsx' : 'zip';
    const filename = kind === 'excel' ? 'prediction_results.xlsx' : `${kind.replace('-', '_')}.${extension}`;
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = filename;
    link.click();
    URL.revokeObjectURL(link.href);
    showToast('Your file is ready to download.');
  } catch (error) {
    showToast(error.message || 'An error occurred while exporting.');
  } finally {
    setBusy(false);
    renderMeasurements(state.results[state.selectedIndex] || null);
  }
}

elements.imagePicker.addEventListener('change', event => addFiles(event.target.files));
elements.folderPicker.addEventListener('change', event => addFiles(event.target.files));
elements.predict.addEventListener('click', predict);
document.querySelector('#previous-button').addEventListener('click', () => selectImage(state.selectedIndex - 1));
document.querySelector('#next-button').addEventListener('click', () => selectImage(state.selectedIndex + 1));
document.querySelectorAll('.export-button').forEach(button => button.addEventListener('click', () => exportResults(button.dataset.export)));
document.querySelector('#about-button').addEventListener('click', () => showToast('For research and measurement support only. Not a substitute for clinical diagnosis. Inference runs locally.'));

const dropZone = document.querySelector('#drop-zone');
dropZone.addEventListener('dragover', event => { event.preventDefault(); dropZone.style.outline = '2px solid #157c72'; });
dropZone.addEventListener('dragleave', () => { dropZone.style.outline = ''; });
dropZone.addEventListener('drop', event => {
  event.preventDefault();
  dropZone.style.outline = '';
  addFiles(event.dataTransfer.files);
});
document.addEventListener('keydown', event => {
  if (event.target.matches('input, textarea, select')) return;
  if (event.key === 'ArrowLeft') selectImage(state.selectedIndex - 1);
  if (event.key === 'ArrowRight') selectImage(state.selectedIndex + 1);
});

checkStatus();