/* Explicit browser capture. Loading this file never requests a microphone. */
(function (root, factory) {
  const api = factory(root);
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.LocalRecorder = api;
})(typeof window !== 'undefined' ? window : globalThis, function (root) {
  'use strict';
  const MAX_SECONDS = 20;
  const OUTPUT_RATE = 16000;

  function rate(value) {
    if (!Number.isInteger(value) || value < 8000 || value > 192000) throw Error('采样率必须在8000至192000Hz之间');
    return value;
  }
  function samples(value, sampleRate) {
    rate(sampleRate);
    if ((!Array.isArray(value) && !(value instanceof Float32Array) && !(value instanceof Float64Array)) || !value.length) throw Error('没有采集到音频样本');
    if (value.length > sampleRate * MAX_SECONDS) throw Error('单次录音最长20秒');
    for (let i = 0; i < value.length; i++) if (!Number.isFinite(value[i])) throw Error('音频含非有限数值');
    return value;
  }

  function resample(input, inputRate, outputRate = OUTPUT_RATE) {
    samples(input, inputRate); rate(outputRate);
    if (inputRate === outputRate) return Float32Array.from(input);
    const result = new Float32Array(Math.max(1, Math.round(input.length * outputRate / inputRate)));
    // A normalized Blackman-windowed sinc filter before decimation. Kernels
    // are cached by fractional phase; 44.1k/16k requires only 160 phases.
    const radius = 48, cutoff = 0.94 * Math.min(1, outputRate / inputRate);
    const kernels = new Map();
    for (let n = 0; n < result.length; n++) {
      const position = n * inputRate / outputRate;
      const center = Math.floor(position), fraction = position - center;
      const key = Math.round(fraction * 1e8);
      let kernel = kernels.get(key);
      if (!kernel) {
        kernel = new Float64Array(2 * radius + 1);
        let total = 0;
        for (let offset = -radius; offset <= radius; offset++) {
          const x = offset - fraction;
          const window = Math.abs(x) >= radius ? 0 : 0.42 + 0.5 * Math.cos(Math.PI * x / radius) + 0.08 * Math.cos(2 * Math.PI * x / radius);
          const z = Math.PI * cutoff * x;
          const weight = cutoff * (Math.abs(z) < 1e-12 ? 1 : Math.sin(z) / z) * window;
          kernel[offset + radius] = weight; total += weight;
        }
        for (let i = 0; i < kernel.length; i++) kernel[i] /= total;
        kernels.set(key, kernel);
      }
      let value = 0;
      for (let offset = -radius; offset <= radius; offset++) {
        const index = Math.min(input.length - 1, Math.max(0, center + offset));
        value += input[index] * kernel[offset + radius];
      }
      result[n] = value;
    }
    return result;
  }

  function encodeWav(input, sampleRate = OUTPUT_RATE) {
    samples(input, sampleRate);
    const data = new Uint8Array(44 + input.length * 2), view = new DataView(data.buffer);
    function text(offset, value) { for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i)); }
    text(0, 'RIFF'); view.setUint32(4, 36 + input.length * 2, true); text(8, 'WAVE');
    text(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true); view.setUint16(34, 16, true); text(36, 'data'); view.setUint32(40, input.length * 2, true);
    for (let i = 0; i < input.length; i++) {
      const value = Math.min(1, Math.max(-1, input[i]));
      view.setInt16(44 + i * 2, Math.round(value * (value < 0 ? 32768 : 32767)), true);
    }
    return data;
  }

  const PROCESSOR = `
  class LocalPCMRecorder extends AudioWorkletProcessor {
    constructor(options) {
      super(); this.active = true; this.count = 0; this.used = 0;
      this.maxFrames = options.processorOptions.maxFrames; this.buffer = new Float32Array(2048);
      this.port.onmessage = event => { if (event.data === 'flush') this.finish('flushed'); };
    }
    flush() {
      if (this.used) { const part = this.buffer.slice(0, this.used); this.port.postMessage({type:'samples',samples:part}, [part.buffer]); this.used = 0; }
    }
    finish(type) { this.flush(); this.active = false; this.port.postMessage({type, frames:this.count}); }
    process(inputs) {
      if (!this.active) return false;
      const channels = inputs[0];
      if (!channels || !channels.length) return true;
      for (let i = 0; i < channels[0].length && this.count < this.maxFrames; i++) {
        let sum = 0;
        for (const channel of channels) sum += channel[i] || 0;
        this.buffer[this.used++] = sum / channels.length; this.count++;
        if (this.used === this.buffer.length) this.flush();
      }
      if (this.count >= this.maxFrames) { this.finish('limit'); return false; }
      return true;
    }
  }
  registerProcessor('local-pcm-recorder', LocalPCMRecorder);`;

  let phase = 'idle', current = null, lastResult = null, callbacks = {};
  function call(name, value) { try { if (typeof callbacks[name] === 'function') callbacks[name](value); } catch (_) { /* UI callbacks cannot retain capture resources. */ } }
  function state() {
    return { state: phase, recorded_seconds: current ? current.frames / current.context.sampleRate : lastResult ? lastResult.duration_seconds : 0,
      max_duration_seconds: MAX_SECONDS, has_recording: !!lastResult };
  }
  function announce(extra = {}) { call('onState', { ...state(), ...extra }); }
  async function release(session) {
    clearTimeout(session.timer); clearInterval(session.progress);
    if (session.stream) session.stream.getTracks().forEach(track => track.stop());
    for (const node of [session.source, session.node, session.mute]) if (node) { try { node.disconnect(); } catch (_) {} }
    if (session.node) { session.node.port.onmessage = null; session.node.port.close(); }
    if (session.url) { root.URL.revokeObjectURL(session.url); session.url = null; }
    if (session.context && session.context.state !== 'closed') { try { await session.context.close(); } catch (_) {} }
  }
  function friendly(error) {
    return ({NotAllowedError:'浏览器未获麦克风权限，请允许后再点击录音；也可上传WAV。',NotFoundError:'未找到可用麦克风，请检查输入设备。',NotReadableError:'麦克风被占用或无法读取，请关闭占用设备的程序后重试。'})[error.name] || error.message || '本地录音失败，请使用WAV上传。';
  }

  async function start(options = {}) {
    if (current || phase === 'requesting' || phase === 'stopping') throw Error('已有录音正在处理');
    if (!root.navigator || !root.navigator.mediaDevices || !root.navigator.mediaDevices.getUserMedia) throw Error('当前页面不支持录音，请用本机127.0.0.1页面与支持Web Audio的浏览器。');
    const Context = root.AudioContext || root.webkitAudioContext;
    if (!Context || !root.AudioWorkletNode) throw Error('浏览器不支持AudioWorklet，请升级浏览器或上传WAV。');
    callbacks = options; lastResult = null;
    const session = { context: new Context(), stream: null, frames: 0, chunks: [], cancelled: false, finished: false, stopPromise: null };
    current = session; phase = 'requesting'; announce();
    try {
      if (!session.context.audioWorklet) throw Error('录音需要安全的本机页面，请通过127.0.0.1打开。');
      await session.context.resume();
      if (current !== session || session.cancelled) throw Error('录音已取消');
      session.stream = await root.navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      if (current !== session || session.cancelled) { session.stream.getTracks().forEach(track => track.stop()); throw Error('录音已取消'); }
      session.url = root.URL.createObjectURL(new Blob([PROCESSOR], { type: 'text/javascript' }));
      await session.context.audioWorklet.addModule(session.url);
      root.URL.revokeObjectURL(session.url); session.url = null;
      if (current !== session || session.cancelled) throw Error('录音已取消');
      session.node = new root.AudioWorkletNode(session.context, 'local-pcm-recorder', {
        numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
        processorOptions: { maxFrames: Math.floor(session.context.sampleRate * MAX_SECONDS) }
      });
      session.node.port.onmessage = event => {
        if (current !== session || session.cancelled) return;
        if (event.data.type === 'samples') {
          const part = event.data.samples;
          session.chunks.push(part); session.frames += part.length;
          let squares = 0; for (const value of part) squares += value * value;
          call('onLevel', { rms: Math.sqrt(squares / part.length), recorded_seconds: session.frames / session.context.sampleRate });
        } else if (event.data.type === 'flushed' || event.data.type === 'limit') {
          session.finished = true;
          if (session.flushResolve) session.flushResolve();
          if (event.data.type === 'limit' && phase === 'recording') stop().catch(error => { call('onError', friendly(error)); });
        }
      };
      session.node.onprocessorerror = () => { cancel().then(() => { phase = 'error'; announce({error:'音频处理器中断，录音已停止。'}); }); };
      session.source = session.context.createMediaStreamSource(session.stream);
      session.mute = session.context.createGain(); session.mute.gain.value = 0;
      session.source.connect(session.node); session.node.connect(session.mute); session.mute.connect(session.context.destination);
      phase = 'recording'; announce();
      session.progress = setInterval(() => { if (current === session && phase === 'recording') announce(); }, 250);
      session.timer = setTimeout(() => { if (current === session && phase === 'recording') stop().catch(error => call('onError', friendly(error))); }, MAX_SECONDS * 1000 + 250);
      return state();
    } catch (error) {
      await release(session);
      if (current === session) { current = null; phase = session.cancelled ? 'cancelled' : 'error'; announce({error:friendly(error)}); }
      throw Error(friendly(error));
    }
  }

  async function stop() {
    const session = current;
    if (!session) { if (lastResult) return lastResult; throw Error('当前没有可停止的录音'); }
    if (session.stopPromise) return session.stopPromise;
    if (phase !== 'recording') throw Error('录音尚未开始，请等待权限或取消');
    session.stopPromise = (async () => {
      phase = 'stopping'; announce();
      clearTimeout(session.timer); clearInterval(session.progress);
      if (session.stream) session.stream.getTracks().forEach(track => track.stop());
      try {
        if (!session.finished) {
          await new Promise((resolve, reject) => {
            const timeout = setTimeout(() => reject(Error('音频收尾超时，请重新录音')), 1500);
            session.flushResolve = () => { clearTimeout(timeout); resolve(); };
            session.node.port.postMessage('flush');
          });
        }
        if (session.cancelled) throw Error('录音已取消');
        const input = new Float32Array(session.frames);
        let offset = 0; for (const part of session.chunks) { input.set(part, offset); offset += part.length; }
        const output = resample(input, session.context.sampleRate);
        const result = { blob: new Blob([encodeWav(output)], { type:'audio/wav' }), duration_seconds: output.length / OUTPUT_RATE,
          input_sample_rate: session.context.sampleRate, output_sample_rate: OUTPUT_RATE, channels:1, sample_width_bytes:2,
          input_channels: 'explicit_average_of_all_worklet_input_channels', resampler:'blackman_windowed_sinc_radius48_cutoff0.94',
          source:'human_browser_capture_declared', source_authenticity_verified:false, automatic_upload:false };
        await release(session); session.chunks.length = 0;
        if (current !== session || session.cancelled) throw Error('录音已取消');
        current = null; phase = 'ready'; lastResult = result; announce({result}); call('onComplete', result);
        return result;
      } catch (error) {
        await release(session); session.chunks.length = 0;
        if (current === session) { current = null; phase = session.cancelled ? 'cancelled' : 'error'; announce({error:friendly(error)}); }
        throw error;
      }
    })();
    return session.stopPromise;
  }

  async function cancel() {
    const session = current;
    lastResult = null;
    if (!session) { phase = 'cancelled'; announce(); return; }
    session.cancelled = true; current = null;
    phase = 'stopping'; announce();
    if (session.flushResolve) session.flushResolve();
    await release(session); session.chunks.length = 0;
    phase = 'cancelled'; announce();
  }
  if (root.addEventListener) root.addEventListener('pagehide', () => { cancel(); });
  return { start, stop, cancel, state, resample, encodeWav, MAX_SECONDS, OUTPUT_RATE };
});
