'use strict';
const token = document.querySelector('meta[name="local-token"]').content;
const $ = id => document.getElementById(id);
let state = null, busy = false, recordingState = 'idle', captured = null, audioUrl = null;
const activeStates = new Set(['requesting', 'recording', 'stopping']);
const examples = {
  board: ['把蓝色棋子放到右上角', '按机器人视角把蓝色棋子放到右上角', '按机器人视角把蓝色棋子放到中间'],
  sorting: ['把蓝色物体都放左区，黄色保持原位', '把蓝色物体放到左边', '把蓝色物体都放右区，黄色保持原位']
};
function status(text, error = false) {
  $('status').textContent = text;
  $('status').className = error ? 'error' : '';
}
function controls() {
  const recording = activeStates.has(recordingState);
  document.querySelectorAll('button,select,textarea,input').forEach(node => node.disabled = busy || recording);
  $('record').disabled = busy || recording || !state;
  $('stop').disabled = busy || recordingState !== 'recording';
  $('cancel_recording').disabled = busy || !recording;
  $('recognize_recording').disabled = busy || recording || !captured;
  $('download_wav').disabled = busy || recording || !captured;
  $('clear_recording').disabled = busy || recording || !captured;
  const preview = state?.speech_preview;
  $('confirm_speech').disabled = busy || recording || !preview || (preview.purpose === 'answer' && !preview.proposed_label);
  $('edit_speech').disabled = busy || recording || !preview || preview.purpose !== 'command';
}
async function api(payload) {
  if (busy || activeStates.has(recordingState)) return false;
  busy = true; controls();
  try {
    const response = await fetch('/api', {
      method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Local-Token': token },
      body: JSON.stringify({ ...payload, session_id: state?.session_id })
    });
    const data = await response.json();
    if (!response.ok) throw Error(data.error || '请求失败');
    state = data; render(); return true;
  } catch (error) { status(error.message, true); return false; }
  finally { busy = false; controls(); }
}
function obj(id) {
  const node = document.createElement('span');
  node.className = 'object' + (id.includes('yellow') ? ' yellow' : '');
  node.textContent = id; return node;
}
function region(id, title, kind = 'cell') {
  const node = document.createElement('div'); node.className = kind;
  const label = document.createElement('span'); label.textContent = title; node.append(label);
  const objects = document.createElement('div'); objects.className = 'objects';
  Object.entries(state.scene.locations).filter(([, place]) => place === id).forEach(([id]) => objects.append(obj(id)));
  node.append(objects); return node;
}
function render() {
  const scene = state.scene;
  $('scene').replaceChildren();
  if (state.domain === 'board') {
    const grid = document.createElement('div'); grid.className = 'board';
    for (let row = 1; row <= 3; row++) for (let col = 1; col <= 3; col++) {
      grid.append(region(`r${row}c${col}`, `${row}行${col}列 · r${row}c${col}`));
    }
    $('scene').append(grid, region('supply', '待放置区', 'reserve'));
  } else {
    const grid = document.createElement('div'); grid.className = 'zones';
    for (const [id, title] of [['left_zone', '左区'], ['right_zone', '右区'], ['source_1', '来源区 1'], ['source_2', '来源区 2'], ['source_3', '来源区 3']]) {
      grid.append(region(id, title, 'zone'));
    }
    $('scene').append(grid);
  }
  $('meta').textContent = `场景版本 ${scene.version}　指令版本 ${state.command_version}　模式：符号模拟`;
  $('trace').textContent = JSON.stringify(state, null, 2);
  const event = state.events.at(-1), step = event?.steps.at(-1);
  const messages = {
    ask: '存在不同任务理解，请回答下面的问题。',
    execute: step?.execution?.verified ? '符号执行完成，已通过目标状态核验。' : '执行未通过核验。',
    defer: '当前证据不足或目标不可执行，已暂缓。', reobserve: '场景证据过期或不可靠，需要新观测。'
  };
  status(step ? messages[step.decision.kind] || step.decision.reason : '场景已就绪，请输入指令。');
  $('question').hidden = !state.question; $('question').replaceChildren();
  $('reply_hint').hidden = !state.question;
  if (state.question) {
    const prompt = document.createElement('p'); prompt.textContent = state.question.prompt; $('question').append(prompt);
    [...new Set(Object.values(state.question.answers))].forEach(label => {
      const button = document.createElement('button'); button.textContent = label;
      button.onclick = () => api({ action: 'answer', answer: label }); $('question').append(button);
    });
  }
  if (!state.speech_preview) $('purpose').value = state.question ? 'answer' : 'command';
  $('transcript').hidden = !event?.speech;
  if (event?.speech) $('transcript').textContent = `原始识别：${event.raw_text}\n空格整理：${event.normalized_text}\n来源声明：${event.input_source_declared}；声学置信度：未提供`;
  const preview = state.speech_preview;
  $('speech_preview').hidden = !preview;
  if (preview) {
    $('preview_title').textContent = preview.purpose === 'answer' ? '核对语音回答，确认后更新任务' : '核对完整指令，确认后提交任务';
    $('preview_text').textContent = preview.text;
    $('preview_note').textContent = preview.purpose === 'answer'
      ? (preview.proposed_label ? `当前匹配：${preview.proposed_label}。请对照完整目标核对；确认属于人工确认，不代表声学识别100%准确。` : '没有唯一匹配注册选项。请重说明确的选项编号，或直接点击目标选项；本次不会更新候选。')
      : '识别结果尚未用于执行。请核对对象、位置与否定词；可以修改为文字后重新提交。';
    $('confirm_speech').textContent = preview.purpose === 'answer' ? `确认${preview.proposed_label || '回答'}并更新` : '确认指令并提交';
    status('识别完成，尚未提交；请核对右侧预览。');
  }
  controls();
}
function updateExamples() {
  $('examples').replaceChildren();
  for (const text of examples[$('domain').value]) {
    const button = document.createElement('button'); button.textContent = text;
    button.onclick = () => { $('text').value = text; }; $('examples').append(button);
  }
  $('text').value = examples[$('domain').value][0];
}
function clearCaptured() {
  $('playback').pause(); $('playback').removeAttribute('src'); $('playback').load();
  if (audioUrl) URL.revokeObjectURL(audioUrl);
  audioUrl = null; captured = null; $('capture_result').hidden = true; controls();
}
function onRecorded(result) {
  if (captured === result) return;
  clearCaptured(); captured = result;
  audioUrl = URL.createObjectURL(result.blob); $('playback').src = audioUrl;
  $('capture_result').hidden = false;
  $('recording_status').textContent = `录音已停止：${result.duration_seconds.toFixed(2)}秒，16kHz单声道PCM WAV。可先回放核对。`;
  controls();
}
function recorderState(event) {
  recordingState = event.state;
  $('record_progress').value = event.recorded_seconds || 0;
  if (event.state === 'recording') $('recording_status').textContent = `正在录音：${(event.recorded_seconds || 0).toFixed(1)} / 20秒`;
  if (event.state === 'requesting') $('recording_status').textContent = '等待浏览器麦克风授权…';
  if (event.state === 'stopping') $('recording_status').textContent = '采集已结束，正在生成16kHz WAV…';
  if (event.state === 'cancelled') $('recording_status').textContent = '录音已取消，麦克风已释放。';
  if (event.state === 'error') $('recording_status').textContent = event.error || '录音失败，请检查麦克风权限。';
  $('record').classList.toggle('recording', event.state === 'recording');
  if (!activeStates.has(event.state)) $('level').firstElementChild.style.width = '0%';
  controls();
}
async function decodeBlob(blob, source) {
  if (!state) return;
  if ($('purpose').value === 'answer' && !state.question) { status('当前没有待回答的问题，请选择完整任务指令。', true); return; }
  if (blob.size > 8 * 1024 * 1024) { status('WAV 文件超过8MB。', true); return; }
  status('正在本地识别，完成后会先显示预览…');
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let raw = '';
  for (let i = 0; i < bytes.length; i += 8192) raw += String.fromCharCode(...bytes.subarray(i, i + 8192));
  await api({ action: 'decode_wav', audio: btoa(raw), source, purpose: $('purpose').value });
}
function downloadBlob(blob, filename) {
  const link = document.createElement('a'); link.href = URL.createObjectURL(blob); link.download = filename; link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
$('reset').onclick = () => api({ action: 'reset', domain: $('domain').value });
$('domain').onchange = () => { updateExamples(); api({ action: 'reset', domain: $('domain').value }); };
$('send').onclick = () => api({ action: 'command', text: $('text').value });
$('decode').onclick = () => {
  const file = $('wav').files[0];
  if (!file) return status('请先选择 WAV 文件。', true);
  decodeBlob(file, $('source').value).catch(error => status(error.message, true));
};
$('confirm_speech').onclick = () => api({ action: 'confirm_speech', preview_id: state.speech_preview?.id });
$('discard_speech').onclick = () => api({ action: 'discard_speech', preview_id: state.speech_preview?.id });
$('edit_speech').onclick = async () => {
  const text = state.speech_preview?.text;
  if (await api({ action: 'discard_speech', preview_id: state.speech_preview?.id })) {
    $('text').value = text; $('text').focus(); status('请修改指令，然后使用文字按钮提交。');
  }
};
$('record').onclick = async () => {
  try {
    clearCaptured();
    if (!window.LocalRecorder) throw Error('录音模块未加载，请刷新页面。');
    await LocalRecorder.start({ onState: recorderState, onComplete: onRecorded,
      onLevel: level => { $('level').firstElementChild.style.width = `${Math.min(100, Math.max(0, level.rms * 150))}%`; },
      onError: error => { status(error?.message || String(error), true); } });
  } catch (error) { recordingState = 'error'; controls(); status(error.message, true); }
};
$('stop').onclick = async () => {
  try { onRecorded(await LocalRecorder.stop()); } catch (error) { status(error.message, true); }
};
$('cancel_recording').onclick = async () => { await LocalRecorder.cancel(); clearCaptured(); };
$('recognize_recording').onclick = () => decodeBlob(captured.blob, 'human').catch(error => status(error.message, true));
$('download_wav').onclick = () => downloadBlob(captured.blob, `microphone-${new Date().toISOString().replaceAll(':', '-')}.wav`);
$('clear_recording').onclick = clearCaptured;
$('download').onclick = () => {
  if (state) downloadBlob(new Blob([JSON.stringify(state, null, 2)], { type: 'application/json' }), `symbolic-session-${state.session_id}.json`);
};
window.addEventListener('pagehide', () => { if (window.LocalRecorder) LocalRecorder.cancel(); if (audioUrl) URL.revokeObjectURL(audioUrl); });
updateExamples(); controls(); api({ action: 'reset', domain: 'board' });
