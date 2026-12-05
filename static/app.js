import { StemMixer } from './mixer.js';
import { WaveformView } from './waveform.js';
import { Metronome } from './metronome.js';

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const NOTE_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'];

const mixer = new StemMixer();
const metronome = new Metronome(mixer);
const waveforms = {};

let appInfo = null;
let selectedFile = null;
let selectedDuration = null;
let activeTab = 'url';
let activeJobId = null;
let activeEventSource = null;
let activeSongKey = null;
let activeSongMeta = null;
let bpmMultiplier = 1.0;

// --- Helpers ----------------------------------------------------------------
function fmtTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) sec = 0;
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, '0');
  return `${m}:${s}`;
}

function fmtBytes(bytes) {
  if (!bytes) return '0 MB';
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

let toastTimer = null;
function showToast(msg, ms = 3200) {
  const el = $('#toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add('hidden'), ms);
}

function updateSliderFill(el) {
  if (!el) return;
  const min = parseFloat(el.min || '0');
  const max = parseFloat(el.max || '1');
  const val = parseFloat(el.value || '0');
  const span = max - min || 1;
  const pct = Math.max(0, Math.min(100, ((val - min) / span) * 100));
  if (min < 0 && max > 0) {
    const zeroPct = ((0 - min) / span) * 100;
    el.style.setProperty('--fill-start', `${Math.min(zeroPct, pct)}%`);
    el.style.setProperty('--fill-end', `${Math.max(zeroPct, pct)}%`);
  } else {
    el.style.setProperty('--fill-start', '0%');
    el.style.setProperty('--fill-end', `${pct}%`);
  }
}

function bindSliderReset(el, defaultVal, onReset) {
  if (!el) return;
  if (!el.title) el.title = 'Double-click to reset to default';
  else if (!el.title.includes('Double-click')) el.title += ' (Double-click to reset)';
  el.addEventListener('dblclick', () => {
    el.value = String(defaultVal);
    onReset(defaultVal);
    updateSliderFill(el);
  });
  updateSliderFill(el);
}

// --- Initialization ---------------------------------------------------------
async function loadInfo() {
  const r = await fetch('/api/info');
  appInfo = await r.json();

  // Hardware badge & device select
  const devSel = $('#deviceSelect');
  devSel.innerHTML = '';
  const autoOpt = document.createElement('option');
  autoOpt.value = 'auto';
  const best = appInfo.devices[0];
  autoOpt.textContent = `Auto (${best ? best.name : 'CPU'})`;
  devSel.appendChild(autoOpt);
  for (const d of appInfo.devices) {
    const o = document.createElement('option');
    o.value = d.id;
    o.textContent = d.vram_mb ? `${d.name} (${d.vram_mb} MB)` : d.name;
    devSel.appendChild(o);
  }
  const hwLabel = best && best.type === 'gpu'
    ? `GPU: ${best.name}`
    : `CPU: ${best ? best.name : 'CPU'}`;
  $('#hwBadge').innerHTML = '<span class="led-dot"></span><span></span>';
  $('#hwBadge').lastChild.textContent = hwLabel;

  // Presets
  const preSel = $('#presetSelect');
  preSel.innerHTML = '';
  for (const pid of ['fast', 'high', 'max']) {
    const p = appInfo.presets[pid];
    if (!p) continue;
    const o = document.createElement('option');
    o.value = pid;
    o.textContent = p.ready ? p.label : `${p.label} (model missing)`;
    o.disabled = !p.ready;
    preSel.appendChild(o);
  }
  if (appInfo.presets.high?.ready) preSel.value = 'high';
  updatePresetDesc();
  $('#cacheSize').textContent = fmtBytes(appInfo.cache_bytes);
}

function fmtDurationHuman(sec) {
  sec = Math.max(1, Math.round(sec));
  if (sec < 60) return `~${sec}s`;
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return s ? `~${m}m ${s}s` : `~${m}m`;
}

async function refreshEstimate() {
  const preset = $('#presetSelect').value;
  const device = $('#deviceSelect').value;
  if (!preset) return;
  const dur = (activeTab === 'file' && selectedDuration) ? selectedDuration : 210;
  try {
    const r = await fetch(`/api/estimate?preset=${encodeURIComponent(preset)}&device=${encodeURIComponent(device)}&duration=${dur.toFixed(1)}`);
    if (!r.ok) return;
    const d = await r.json();
    $('#estimateVal').textContent = fmtDurationHuman(d.estimated_seconds);
    const basis = (activeTab === 'file' && selectedDuration)
      ? `for this track (${fmtTime(selectedDuration).replace(/\.\d+$/, '')})`
      : 'for a typical 3:30 song';
    const cal = d.calibrated ? 'calibrated on this PC' : 'hardware estimate';
    $('#estimateNote').textContent = `${basis} on ${d.device_name} (${cal})`;
  } catch (_) {}
}

function updatePresetDesc() {
  const pid = $('#presetSelect').value;
  const p = appInfo?.presets?.[pid];
  $('#presetDesc').textContent = p ? p.description : '';
  refreshEstimate();
}

async function refreshLibrary() {
  const r = await fetch('/api/songs');
  const data = await r.json();
  $('#cacheSize').textContent = fmtBytes(data.cache_bytes);
  const list = $('#songList');
  if (!data.songs.length) {
    list.innerHTML = '<div class="empty-hint">Processed songs appear here for instant reopening.</div>';
    return;
  }
  list.innerHTML = '';
  for (const s of data.songs) {
    const item = document.createElement('div');
    item.className = 'song-item' + (s.key === activeSongKey ? ' active' : '');
    item.innerHTML = `
      <div class="song-item-info">
        <div class="song-item-title truncate"></div>
        <div class="song-item-meta">${fmtTime(s.duration).replace(/\.\d+$/, '')}  ${s.preset}</div>
      </div>
      <button class="icon-btn" title="Delete from library">&times;</button>
    `;
    item.querySelector('.song-item-title').textContent = s.title || 'Untitled';
    item.addEventListener('click', (e) => {
      if (e.target.closest('.icon-btn')) return;
      openSong(s.key);
    });
    item.querySelector('.icon-btn').addEventListener('click', async (e) => {
      e.stopPropagation();
      await fetch(`/api/songs/${encodeURIComponent(s.key)}`, { method: 'DELETE' });
      if (activeSongKey === s.key) {
        mixer.stop();
        activeSongKey = null;
        $('#mixerView').classList.add('hidden');
        $('#emptyState').classList.remove('hidden');
      }
      refreshLibrary();
    });
    list.appendChild(item);
  }
}

// --- Input Controls ---------------------------------------------------------
function updateStartEnabled() {
  const hasInput = activeTab === 'file' ? Boolean(selectedFile) : Boolean($('#urlInput').value.trim());
  $('#btnStart').disabled = !hasInput || Boolean(activeJobId);
}

function setFile(file) {
  selectedFile = file;
  selectedDuration = null;
  if (file) {
    $('#selectedFileName').textContent = `${file.name} (${fmtBytes(file.size)})`;
    $('#selectedFileBox').classList.remove('hidden');
    // Probe audio/video duration locally in browser for an exact time estimate
    const objUrl = URL.createObjectURL(file);
    const media = document.createElement('video');
    media.preload = 'metadata';
    media.onloadedmetadata = () => {
      if (Number.isFinite(media.duration) && media.duration > 0) {
        selectedDuration = media.duration;
        $('#selectedFileName').textContent = `${file.name} (${fmtTime(media.duration).replace(/\.\d+$/, '')} · ${fmtBytes(file.size)})`;
        refreshEstimate();
      }
      URL.revokeObjectURL(objUrl);
    };
    media.onerror = () => URL.revokeObjectURL(objUrl);
    media.src = objUrl;
  } else {
    $('#selectedFileBox').classList.add('hidden');
    $('#fileInput').value = '';
  }
  updateStartEnabled();
  refreshEstimate();
}

$$('.tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    activeTab = btn.dataset.tab;
    $$('.tab').forEach((b) => b.classList.toggle('active', b === btn));
    $('#tabFile').classList.toggle('active', activeTab === 'file');
    $('#tabUrl').classList.toggle('active', activeTab === 'url');
    updateStartEnabled();
    refreshEstimate();
  });
});

const dropZone = $('#dropZone');
$('#btnBrowse').addEventListener('click', (e) => { e.stopPropagation(); $('#fileInput').click(); });
dropZone.addEventListener('click', () => $('#fileInput').click());
dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  if (e.dataTransfer.files?.length) setFile(e.dataTransfer.files[0]);
});
$('#fileInput').addEventListener('change', (e) => {
  if (e.target.files?.length) setFile(e.target.files[0]);
});
$('#btnClearFile').addEventListener('click', () => setFile(null));
$('#urlInput').addEventListener('input', updateStartEnabled);
$('#presetSelect').addEventListener('change', updatePresetDesc);
$('#deviceSelect').addEventListener('change', refreshEstimate);

// --- Job Submission & SSE Progress ------------------------------------------
$('#btnStart').addEventListener('click', async () => {
  const preset = $('#presetSelect').value;
  const device = $('#deviceSelect').value;
  $('#jobError').classList.add('hidden');
  $('#jobWarnings').classList.add('hidden');
  $('#progressPanel').classList.remove('hidden');
  $('#progressBar').style.width = '0%';
  $('#jobPercent').textContent = '0%';
  $('#jobDetail').textContent = 'Starting...';

  let resp;
  try {
    if (activeTab === 'file') {
      const fd = new FormData();
      fd.append('file', selectedFile);
      fd.append('preset', preset);
      fd.append('device', device);
      $('#jobTitle').textContent = selectedFile.name;
      resp = await fetch('/api/separate/file', { method: 'POST', body: fd });
    } else {
      const url = $('#urlInput').value.trim();
      $('#jobTitle').textContent = url;
      resp = await fetch('/api/separate/url', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url, preset, device }),
      });
    }
    const data = await resp.json();
    if (!resp.ok) {
      $('#jobError').textContent = data.error || 'Could not start separation.';
      $('#jobError').classList.remove('hidden');
      return;
    }
    watchJob(data.id);
  } catch (err) {
    $('#jobError').textContent = `Connection error: ${err.message}`;
    $('#jobError').classList.remove('hidden');
  }
});

$('#btnCancel').addEventListener('click', async () => {
  if (!activeJobId) return;
  await fetch(`/api/jobs/${encodeURIComponent(activeJobId)}/cancel`, { method: 'POST' });
});

function watchJob(jid) {
  activeJobId = jid;
  $('#btnCancel').classList.remove('hidden');
  updateStartEnabled();

  if (activeEventSource) activeEventSource.close();
  const es = new EventSource(`/api/jobs/${encodeURIComponent(jid)}/events`);
  activeEventSource = es;

  es.onmessage = (ev) => {
    const j = JSON.parse(ev.data);
    renderJob(j);
    if (j.status === 'done' || j.status === 'error' || j.status === 'cancelled') {
      es.close();
      activeEventSource = null;
      activeJobId = null;
      $('#btnCancel').classList.add('hidden');
      updateStartEnabled();
      if (j.status === 'done' && j.cache_key) {
        refreshLibrary();
        openSong(j.cache_key);
      }
    }
  };
  es.onerror = () => {
    es.close();
    activeEventSource = null;
  };
}

function renderJob(j) {
  $('#jobTitle').textContent = j.title || 'Processing...';
  $('#jobDetail').textContent = j.detail || j.stage;
  const pct = Math.round((j.progress || 0) * 100);
  $('#progressBar').style.width = `${pct}%`;
  $('#jobPercent').textContent = `${pct}%`;

  const etaStr = j.eta !== null && j.eta > 0 ? `   ~${j.eta.toFixed(0)}s left` : '';
  $('#jobTiming').textContent = `${(j.elapsed || 0).toFixed(1)}s${etaStr}`;
  $('#jobModel').textContent = '';
  $('#jobProvider').textContent = j.provider ? `Backend: ${j.provider}` : '';
  $('#jobChunks').textContent = j.total_chunks
    ? `Pass ${j.pass_index}/${j.total_passes}   Chunk ${j.chunk}/${j.total_chunks}`
    : '';

  if (j.warnings?.length) {
    $('#jobWarnings').textContent = j.warnings.join(' ');
    $('#jobWarnings').classList.remove('hidden');
  }
  if (j.error) {
    $('#jobError').textContent = j.error;
    $('#jobError').classList.remove('hidden');
  }
}

function updateTheoryDisplay() {
  if (!activeSongMeta) return;
  const baseBpm = Number(activeSongMeta.bpm);
  if (Number.isFinite(baseBpm) && baseBpm > 0) {
    $('#liveBpm').textContent = (baseBpm * bpmMultiplier * mixer.rate).toFixed(1);
  } else {
    $('#liveBpm').textContent = '—';
  }
  const baseRoot = activeSongMeta.key_root;
  const mode = activeSongMeta.key_mode;
  if (Number.isInteger(baseRoot) && mode) {
    const speedSemis = mixer.preservePitch ? 0 : 12 * Math.log2(mixer.rate);
    const totalSemis = mixer.pitchSemitones + speedSemis;
    const rounded = Math.round(totalSemis);
    const cents = Math.round((totalSemis - rounded) * 100);
    const rootIdx = ((baseRoot + rounded) % 12 + 12) % 12;
    const centsStr = Math.abs(cents) >= 8 ? ` (${cents > 0 ? '+' : ''}${cents}\u00a2)` : '';
    $('#liveScale').textContent = `${NOTE_NAMES[rootIdx]} ${mode}${centsStr}`;
  } else {
    $('#liveScale').textContent = '—';
  }
}

// --- Mixer & Playback -------------------------------------------------------
async function openSong(key) {
  const r = await fetch(`/api/songs/${encodeURIComponent(key)}`);
  if (!r.ok) { showToast('Could not load song.'); return; }
  activeSongMeta = await r.json();
  activeSongKey = key;

  $('#emptyState').classList.add('hidden');
  $('#mixerView').classList.remove('hidden');
  $('#activeSongTitle').textContent = activeSongMeta.title || 'Untitled';
  const presetLabel = appInfo?.presets?.[activeSongMeta.preset]?.label || activeSongMeta.preset;
  $('#activeSongMeta').textContent =
    `${fmtTime(activeSongMeta.duration).replace(/\.\d+$/, '')}   ${presetLabel}`;
  $('#totTime').textContent = fmtTime(activeSongMeta.duration);
  bpmMultiplier = 1.0;
  metronome.setTrackGrid(
    activeSongMeta.bpm,
    activeSongMeta.beat_offset || 0,
    activeSongMeta.beats || [],
    activeSongMeta.downbeat_phase || 0,
    1.0,
  );
  updateTheoryDisplay();

  for (const s of ['bass', 'drums', 'other']) {
    waveforms[s].setPeaks(activeSongMeta.peaks?.[s] || []);
  }
  refreshLibrary();
  showToast('Loading audio into mixer...');
  try {
    await mixer.loadSong(key);
    mixer.applyMixPreset('original');
    syncMixerUI();
    updatePresetPills('original');
    showToast('Ready to play!');
  } catch (err) {
    showToast(`Audio load error: ${err.message}`, 5000);
  }
}

function syncMixerUI() {
  for (const s of ['bass', 'drums', 'other']) {
    const row = $(`.track-row[data-stem="${s}"]`);
    const st = mixer.state[s];
    const effMuted = mixer.isEffectivelyMuted(s);
    row.classList.toggle('muted', effMuted);
    const slider = row.querySelector('.vol-slider');
    slider.value = st.volume;
    updateSliderFill(slider);
    row.querySelector('.vol-val').textContent = `${Math.round(st.volume * 100)}%`;
    row.querySelector('.btn-mute').classList.toggle('active-mute', st.mute);
    row.querySelector('.btn-solo').classList.toggle('active-solo', st.solo);
    waveforms[s].setState({ muted: effMuted });
  }
  $('#btnPlay').innerHTML = mixer.playing ? '&#10074;&#10074; Pause' : '&#9654; Play';
  $('#btnLoopToggle').textContent = mixer.loopOn ? 'On' : 'Off';
  $('#btnLoopToggle').classList.toggle('btn-active', mixer.loopOn);
  $('#btnLoopA').classList.toggle('btn-active', mixer.loopA !== null);
  $('#btnLoopB').classList.toggle('btn-active', mixer.loopB !== null);
}

function updatePresetPills(activeName) {
  $$('.pill').forEach((p) => p.classList.toggle('active', p.dataset.mix === activeName));
}

// Init waveforms & per-track listeners
for (const s of ['bass', 'drums', 'other']) {
  const canvas = $(`.waveform-canvas[data-stem="${s}"]`);
  waveforms[s] = new WaveformView(canvas, s, (frac) => {
    if (mixer.duration) {
      mixer.seek(frac * mixer.duration);
      metronome.resetSchedule();
    }
  });
  const row = $(`.track-row[data-stem="${s}"]`);
  const volSlider = row.querySelector('.vol-slider');
  volSlider.addEventListener('input', (e) => {
    mixer.setStemVolume(s, parseFloat(e.target.value));
    updatePresetPills('');
    syncMixerUI();
  });
  bindSliderReset(volSlider, 1.0, (v) => {
    mixer.setStemVolume(s, v);
    updatePresetPills('');
    syncMixerUI();
  });
  row.querySelector('.btn-mute').addEventListener('click', () => {
    mixer.toggleMute(s);
    updatePresetPills('');
    syncMixerUI();
  });
  row.querySelector('.btn-solo').addEventListener('click', () => {
    mixer.toggleSolo(s);
    updatePresetPills('');
    syncMixerUI();
  });
  row.querySelector('.btn-stem-export').addEventListener('click', () => {
    if (!activeSongKey) return;
    const fmt = $('#exportFormat').value;
    window.location.href = `/api/songs/${encodeURIComponent(activeSongKey)}/export?mode=stem&stem=${s}&format=${fmt}`;
  });
}

$$('.pill').forEach((btn) => {
  btn.addEventListener('click', () => {
    mixer.applyMixPreset(btn.dataset.mix);
    updatePresetPills(btn.dataset.mix);
    syncMixerUI();
  });
});

$('#btnPlay').addEventListener('click', () => { mixer.togglePlay(); metronome.resetSchedule(); syncMixerUI(); });
$('#btnStop').addEventListener('click', () => { mixer.stop(); metronome.resetSchedule(); syncMixerUI(); });

$('#btnBpmHalf').addEventListener('click', () => {
  if (!activeSongMeta?.bpm) return;
  bpmMultiplier = Math.max(0.25, bpmMultiplier * 0.5);
  metronome.setMultiplier(bpmMultiplier);
  updateTheoryDisplay();
});
$('#btnBpmDouble').addEventListener('click', () => {
  if (!activeSongMeta?.bpm) return;
  bpmMultiplier = Math.min(4.0, bpmMultiplier * 2.0);
  metronome.setMultiplier(bpmMultiplier);
  updateTheoryDisplay();
});

$('#btnLoopA').addEventListener('click', () => {
  const a = mixer.currentTime();
  const b = mixer.loopB !== null && mixer.loopB > a ? mixer.loopB : null;
  mixer.setLoop(a, b, b !== null && mixer.loopOn);
  syncMixerUI();
});
$('#btnLoopB').addEventListener('click', () => {
  const b = mixer.currentTime();
  const a = mixer.loopA !== null && mixer.loopA < b ? mixer.loopA : 0;
  mixer.setLoop(a, b, true);
  syncMixerUI();
});
$('#btnLoopToggle').addEventListener('click', () => {
  if (mixer.loopA === null || mixer.loopB === null) {
    showToast('Set loop points A and B first ([ and ]).');
    return;
  }
  mixer.setLoop(mixer.loopA, mixer.loopB, !mixer.loopOn);
  syncMixerUI();
});
$('#btnLoopClear').addEventListener('click', () => {
  mixer.setLoop(null, null, false);
  syncMixerUI();
});

function setSpeedUI(v) {
  $('#speedSlider').value = v;
  $('#speedVal').textContent = `${v.toFixed(2)}\u00d7`;
  updateSliderFill($('#speedSlider'));
  mixer.setRate(v);
  metronome.resetSchedule();
  updateTheoryDisplay();
}
$('#speedSlider').addEventListener('input', (e) => setSpeedUI(parseFloat(e.target.value)));
bindSliderReset($('#speedSlider'), 1.0, setSpeedUI);

$('#preservePitchCheck').addEventListener('change', (e) => {
  mixer.setPreservePitch(e.target.checked);
  metronome.resetSchedule();
  updateTheoryDisplay();
});
function setPitchUI(st) {
  st = Math.max(-12, Math.min(12, Math.round(st)));
  $('#pitchSlider').value = st;
  updateSliderFill($('#pitchSlider'));
  $('#btnPitchReset').textContent = st > 0 ? `+${st} st` : `${st} st`;
  mixer.setPitchSemitones(st);
  updateTheoryDisplay();
}
$('#pitchSlider').addEventListener('input', (e) => setPitchUI(parseInt(e.target.value, 10)));
bindSliderReset($('#pitchSlider'), 0, setPitchUI);
$('#btnPitchDown').addEventListener('click', () => setPitchUI(mixer.pitchSemitones - 1));
$('#btnPitchUp').addEventListener('click', () => setPitchUI(mixer.pitchSemitones + 1));
$('#btnPitchReset').addEventListener('click', () => setPitchUI(0));

// Metronome controls
$('#btnMetroToggle').addEventListener('click', () => {
  metronome.setEnabled(!metronome.enabled);
  $('#btnMetroToggle').textContent = metronome.enabled ? 'On' : 'Off';
  $('#btnMetroToggle').classList.toggle('btn-active', metronome.enabled);
});

// Sidebar hide/show toggle
$('#btnToggleSidebar').addEventListener('click', () => {
  const ws = $('.workspace');
  const hidden = ws.classList.toggle('sidebar-hidden');
  $('#btnToggleSidebar').setAttribute('aria-expanded', String(!hidden));
});
function setMetroVolUI(v) {
  $('#metroVolSlider').value = v;
  $('#metroVolVal').textContent = `${Math.round(v * 100)}%`;
  updateSliderFill($('#metroVolSlider'));
  metronome.setVolume(v);
}
$('#metroVolSlider').addEventListener('input', (e) => setMetroVolUI(parseFloat(e.target.value)));
bindSliderReset($('#metroVolSlider'), 0.65, setMetroVolUI);
$('#metroSound').addEventListener('change', (e) => metronome.setSound(e.target.value));
$('#metroSubdiv').addEventListener('change', (e) => metronome.setSubdivision(e.target.value));

function setMasterUI(v) {
  $('#masterSlider').value = v;
  $('#masterVal').textContent = `${Math.round(v * 100)}%`;
  updateSliderFill($('#masterSlider'));
  mixer.setMasterVolume(v);
}
$('#masterSlider').addEventListener('input', (e) => setMasterUI(parseFloat(e.target.value)));
bindSliderReset($('#masterSlider'), 1.0, setMasterUI);

// Export buttons
$$('[data-export]').forEach((btn) => {
  btn.addEventListener('click', () => {
    if (!activeSongKey) return;
    const fmt = $('#exportFormat').value;
    const kind = btn.dataset.export;
    const base = `/api/songs/${encodeURIComponent(activeSongKey)}/export`;
    if (kind === 'zip') {
      window.location.href = `${base}?mode=zip&format=${fmt}`;
    } else if (kind === 'current') {
      const gb = mixer.effectiveGain('bass').toFixed(3);
      const gd = mixer.effectiveGain('drums').toFixed(3);
      const go = mixer.effectiveGain('other').toFixed(3);
      window.location.href = `${base}?mode=mix&bass=${gb}&drums=${gd}&other=${go}&label=custom-mix&format=${fmt}`;
    } else if (kind === 'no-bass') {
      window.location.href = `${base}?mode=mix&bass=0&drums=1&other=1&label=no-bass&format=${fmt}`;
    } else if (kind === 'no-drums') {
      window.location.href = `${base}?mode=mix&bass=1&drums=0&other=1&label=no-drums&format=${fmt}`;
    } else if (kind === 'no-rhythm') {
      window.location.href = `${base}?mode=mix&bass=0&drums=0&other=1&label=no-bass-no-drums&format=${fmt}`;
    }
  });
});

// Cache & Tools
$('#btnClearCache').addEventListener('click', async () => {
  if (!confirm('Delete all cached songs from disk?')) return;
  await fetch('/api/cache/clear', { method: 'POST' });
  mixer.stop();
  activeSongKey = null;
  $('#mixerView').classList.add('hidden');
  $('#emptyState').classList.remove('hidden');
  refreshLibrary();
  showToast('Cache cleared.');
});

$('#btnUpdateYtdlp').addEventListener('click', async () => {
  const btn = $('#btnUpdateYtdlp');
  btn.disabled = true;
  btn.textContent = 'Updating...';
  try {
    const r = await fetch('/api/tools/update-ytdlp', { method: 'POST' });
    const d = await r.json();
    if (!r.ok) showToast(d.error || 'Update failed.', 5000);
    else showToast(d.updated ? `yt-dlp updated: ${d.previous} \u2192 ${d.current}` : `yt-dlp is already up to date (${d.current}).`);
  } catch (err) {
    showToast(`Update failed: ${err.message}`, 5000);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Update Downloader';
  }
});

$('#btnShutdown').addEventListener('click', async () => {
  if (!confirm('Stop the BassLab local server?')) return;
  try { await fetch('/api/shutdown', { method: 'POST' }); } catch (_) {}
  window.open('', '_self');
  window.close();
  // Fallback if the browser blocks script-closing a user-opened tab
  document.body.innerHTML = '<div style="display:grid;place-items:center;height:100vh;color:#8b8e96;font-family:system-ui"><h2>BassLab stopped. You can close this tab.</h2></div>';
});

// Keyboard shortcuts
window.addEventListener('keydown', (e) => {
  if (e.target.matches('input, textarea, select')) return;
  if (!activeSongKey) return;
  if (e.code === 'Space') { e.preventDefault(); mixer.togglePlay(); metronome.resetSchedule(); syncMixerUI(); }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); mixer.seek(mixer.currentTime() - 5); metronome.resetSchedule(); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); mixer.seek(mixer.currentTime() + 5); metronome.resetSchedule(); }
  else if (e.key === '[') $('#btnLoopA').click();
  else if (e.key === ']') $('#btnLoopB').click();
  else if (e.key.toLowerCase() === 'l') $('#btnLoopToggle').click();
  else if (e.key.toLowerCase() === 'k') $('#btnMetroToggle').click();
  else if (e.key === '1' || e.key === '!') { e.shiftKey ? mixer.toggleSolo('bass') : mixer.toggleMute('bass'); updatePresetPills(''); syncMixerUI(); }
  else if (e.key === '2' || e.key === '@') { e.shiftKey ? mixer.toggleSolo('drums') : mixer.toggleMute('drums'); updatePresetPills(''); syncMixerUI(); }
  else if (e.key === '3' || e.key === '#') { e.shiftKey ? mixer.toggleSolo('other') : mixer.toggleMute('other'); updatePresetPills(''); syncMixerUI(); }
});

// Animation loop for playhead & waveforms
function tick() {
  if (activeSongKey && mixer.duration > 0) {
    const t = mixer.currentTime();
    $('#curTime').textContent = fmtTime(t);
    const frac = t / mixer.duration;
    const la = mixer.loopA !== null ? mixer.loopA / mixer.duration : null;
    const lb = mixer.loopB !== null ? mixer.loopB / mixer.duration : null;
    for (const s of ['bass', 'drums', 'other']) {
      waveforms[s].setState({ progress: frac, loopA: la, loopB: lb, loopOn: mixer.loopOn });
    }
    if (!mixer.playing && $('#btnPlay').textContent.includes('Pause')) {
      syncMixerUI();
    }
  }
  requestAnimationFrame(tick);
}

// Boot
await loadInfo();
await refreshLibrary();
requestAnimationFrame(tick);
