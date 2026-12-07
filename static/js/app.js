(() => {
  const form = document.getElementById('analysis-form');
  const submitButton = document.getElementById('submit-button');
  const formError = document.getElementById('form-error');
  const emptyResult = document.getElementById('empty-result');
  const predictionResult = document.getElementById('prediction-result');
  const resultState = document.getElementById('result-state');
  const statusDot = document.getElementById('status-dot');
  const statusText = document.getElementById('status-text');

  async function checkHealth() {
    try {
      const response = await fetch('/api/v1/health', { headers: { Accept: 'application/json' } });
      const data = await response.json();
      if (!response.ok || !data.model_loaded) throw new Error('Model unavailable');
      statusDot.classList.add('online');
      statusText.textContent = 'Screening engine online';
    } catch (_) {
      statusDot.classList.add('offline');
      statusText.textContent = 'Engine unavailable';
    }
  }

  function setLoading(loading) {
    submitButton.disabled = loading;
    submitButton.classList.toggle('loading', loading);
    submitButton.querySelector('.button-label').textContent = loading ? 'Analyzing posting…' : 'Analyze job posting';
    resultState.innerHTML = loading ? '<i class="pulse"></i> ANALYZING' : '<i></i> AWAITING INPUT';
  }

  function showError(message) {
    formError.textContent = message;
    formError.hidden = false;
  }

  function setText(id, value) {
    document.getElementById(id).textContent = value;
  }

  function displayResult(data) {
    const prediction = data.prediction || {};
    const probability = Number(prediction.fraud_probability);
    if (!Number.isFinite(probability) || probability < 0 || probability > 1) {
      throw new Error('The screening service returned an invalid probability. Please try again.');
    }
    const percent = (probability * 100).toFixed(2);
    const risk = String(prediction.risk_level || 'Unknown');
    emptyResult.hidden = true;
    predictionResult.hidden = false;
    resultState.innerHTML = '<i class="online"></i> ANALYSIS COMPLETE';
    document.getElementById('risk-label').textContent = `${risk.toUpperCase()} RISK`;
    document.getElementById('risk-label').className = `risk-label risk-${risk.toLowerCase()}`;
    setText('probability-value', `${percent}%`);
    setText('classification-value', prediction.classification || 'Unavailable');
    setText('threshold-value', `${(Number(prediction.threshold) * 100).toFixed(0)}%`);
    setText('model-version', data.model?.version || 'Unknown');
    setText('result-disclaimer', prediction.disclaimer || 'This is an automated estimate, not proof of fraud. Verify the employer independently.');
    document.getElementById('probability-fill').style.width = `${probability * 100}%`;
    document.getElementById('result-panel').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    formError.hidden = true;
    if (!form.reportValidity()) return;
    const formData = new FormData(form);
    const payload = {};
    for (const [key, value] of formData.entries()) {
      if (['telecommuting', 'has_company_logo', 'has_questions'].includes(key)) continue;
      const trimmed = String(value).trim();
      if (trimmed) payload[key] = trimmed;
    }
    for (const key of ['telecommuting', 'has_company_logo', 'has_questions']) {
      payload[key] = form.elements[key].checked ? 1 : 0;
    }
    setLoading(true);
    try {
      const response = await fetch('/api/v1/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Accept': 'application/json', 'X-CSRFToken': document.querySelector('meta[name="csrf-token"]')?.content || '' },
        body: JSON.stringify(payload)
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok || data.success === false) {
        throw new Error(data.message || `The request failed (${response.status}). Please try again.`);
      }
      displayResult(data);
      if (data.history_saved) {
        const note = document.getElementById('result-disclaimer');
        if (note) note.textContent += ' This screening was saved to your account history.';
      }
    } catch (error) {
      showError(error.message || 'Unable to connect to FraudGuard. Check that the server is running and try again.');
      resultState.innerHTML = '<i class="offline"></i> UNABLE TO ANALYZE';
    } finally {
      setLoading(false);
    }
  });

  document.getElementById('analyze-another').addEventListener('click', () => {
    form.reset();
    predictionResult.hidden = true;
    emptyResult.hidden = false;
    formError.hidden = true;
    resultState.innerHTML = '<i></i> AWAITING INPUT';
    document.getElementById('analyzer').scrollIntoView({ behavior: 'smooth' });
  });

  const ocrButton = document.getElementById('ocr-button');
  const imageInput = document.getElementById('vacancy-image');
  const ocrStatus = document.getElementById('ocr-status');
  const ocrReview = document.getElementById('ocr-review');
  const ocrText = document.getElementById('ocr-text');

  ocrButton.addEventListener('click', async () => {
    ocrStatus.textContent = '';
    ocrReview.hidden = true;
    const file = imageInput.files?.[0];
    if (!file) {
      ocrStatus.textContent = 'Choose a vacancy image first.';
      return;
    }
    if (!['image/jpeg', 'image/png'].includes(file.type) || file.size > 5 * 1024 * 1024) {
      ocrStatus.textContent = 'Choose a JPG or PNG image no larger than 5 MB.';
      return;
    }
    const body = new FormData();
    body.append('image', file);
    body.append('language', document.getElementById('ocr-language').value);
    ocrButton.disabled = true;
    ocrButton.textContent = 'Extracting text…';
    ocrStatus.textContent = 'Reading the poster. This may take a few seconds.';
    try {
      const response = await fetch('/api/v1/ocr', {
        method: 'POST',
        headers: {
          'Accept': 'application/json',
          'X-CSRFToken': document.querySelector('meta[name="csrf-token"]')?.content || ''
        },
        body
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok || data.success === false) {
        throw new Error(data.message || `Text extraction failed (${response.status}).`);
      }
      ocrText.value = data.ocr.text || '';
      ocrReview.hidden = false;
      ocrStatus.textContent = `Extracted ${data.ocr.characters} characters. Please review the text.`;
    } catch (error) {
      ocrStatus.textContent = error.message || 'Unable to extract text. Try another image.';
    } finally {
      ocrButton.disabled = false;
      ocrButton.textContent = 'Extract text from image';
    }
  });

  document.getElementById('use-ocr-text').addEventListener('click', () => {
    const description = form.elements.description;
    const extracted = ocrText.value.trim();
    if (!extracted) {
      ocrStatus.textContent = 'There is no extracted text to use.';
      return;
    }
    description.value = extracted;
    if (!form.elements.title.value.trim()) {
      const firstLine = extracted.split(/\r?\n/).map(line => line.trim()).find(Boolean) || '';
      if (firstLine && firstLine.length <= 500) form.elements.title.value = firstLine;
    }
    ocrStatus.textContent = 'Text copied into the job description. Review the title and details before screening.';
    description.scrollIntoView({ behavior: 'smooth', block: 'center' });
  });

  checkHealth();
})();
