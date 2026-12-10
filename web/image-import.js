function fileDetails(file) {
  const type = (file.name.match(/\.([^.]+)$/)?.[1] || file.type.split('/')[1] || '').toUpperCase();
  const units = ['B', 'KB', 'MB', 'GB'];
  const index = Math.min(3, Math.floor(Math.log(Math.max(1, file.size)) / Math.log(1024)));
  const size = new Intl.NumberFormat(undefined, {maximumFractionDigits: index > 0 ? 1 : 0});
  return [type, size.format(file.size / 1024 ** index) + ' ' + units[index]].filter(Boolean);
}

export function bindImagePicker(input, report) {
  const zone = input.closest('#image-drop');
  const preview = document.getElementById('photo-preview');
  const row = document.getElementById('image-file-row');
  const clear = document.getElementById('clear-image');
  const title = document.getElementById('drop-title');
  const hint = document.getElementById('image-formats');
  const caption = document.getElementById('browse-caption');
  const metadata = document.getElementById('image-metadata');
  let currentUrl;

  function refresh() {
    const file = input.files[0];
    if (currentUrl) URL.revokeObjectURL(currentUrl);
    currentUrl = null;
    preview.replaceChildren();
    zone.classList.remove('has-preview', 'is-dragging');
    zone.classList.toggle('has-file', Boolean(file));
    row.hidden = !file;
    document.getElementById('selected-image').textContent = file?.name || '';
    metadata.textContent = '';
    caption.textContent = file ? 'Change image' : 'Select image';
    input.setAttribute('aria-label', file ? 'Change aerial image' : 'Select aerial image');
    title.textContent = file ? 'Selected image' : 'Drop an aerial image';
    hint.textContent = file ? 'Drop another image to replace it' : 'PNG, JPEG, WebP or TIFF';
    report('');
    if (!file) return;

    const parts = fileDetails(file);
    metadata.textContent = parts.join(' · ');
    const image = new Image();
    image.alt = '';
    image.decoding = 'async';
    const url = URL.createObjectURL(file);
    currentUrl = url;
    image.onload = () => {
      if (currentUrl !== url) return;
      metadata.textContent = [...parts, `${image.naturalWidth} × ${image.naturalHeight} px`].join(' · ');
      preview.replaceChildren(image);
      zone.classList.add('has-preview');
    };
    image.onerror = () => {
      if (currentUrl !== url) return;
      URL.revokeObjectURL(url);
      currentUrl = null;
      title.textContent = 'Preview unavailable';
      hint.textContent = 'You can still reconstruct this file';
    };
    image.src = url;
  }

  input.addEventListener('change', refresh);
  clear.addEventListener('click', () => {
    if (input.disabled) return;
    input.value = '';
    refresh();
    input.focus();
  });
  zone.addEventListener('dragover', event => {
    if (!event.dataTransfer.types.includes('Files')) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = input.disabled ? 'none' : 'copy';
    zone.classList.toggle('is-dragging', !input.disabled);
  });
  zone.addEventListener('dragleave', event => {
    if (!zone.contains(event.relatedTarget)) zone.classList.remove('is-dragging');
  });
  zone.addEventListener('drop', event => {
    event.preventDefault();
    zone.classList.remove('is-dragging');
    if (input.disabled) return;
    if (event.dataTransfer.files.length !== 1) {
      report('Drop one aerial image at a time.');
      return;
    }
    input.files = event.dataTransfer.files;
    input.dispatchEvent(new Event('change', {bubbles: true}));
  });
  return refresh;
}

// XHR exposes actual multipart upload progress before the server returns the reconstruction.
export function uploadScene(body, onProgress, onUploaded) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open('POST', '/api/scene');
    request.responseType = 'json';
    request.timeout = 120000;
    request.upload.onprogress = event => {
      if (event.lengthComputable && event.total) onProgress(event.loaded / event.total);
    };
    request.upload.onload = onUploaded;
    request.onload = () => {
      if (request.status >= 200 && request.status < 300 && request.response?.id) {
        resolve(request.response);
      } else {
        reject(new Error(request.response?.error || `Reconstruction failed (${request.status}).`));
      }
    };
    request.onerror = () => reject(new Error('Could not reach the Elevora server. Check the connection and retry.'));
    request.ontimeout = () => reject(new DOMException('Reconstruction timed out.', 'TimeoutError'));
    request.send(body);
  });
}
