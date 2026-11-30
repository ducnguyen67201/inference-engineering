const connection = document.querySelector('#connection');
const connectionLabel = document.querySelector('#connection-label');
const modelInfo = document.querySelector('#model-info');
const scrollArea = document.querySelector('#chat-scroll');
const messages = document.querySelector('#messages');
const empty = document.querySelector('#empty');
const composer = document.querySelector('#composer');
const prompt = document.querySelector('#prompt');
const send = document.querySelector('#send');
const stop = document.querySelector('#stop');
const clear = document.querySelector('#clear');
const notice = document.querySelector('#notice');
const announcement = document.querySelector('#announcement');
const method = document.querySelector('#method');
const methodDetail = document.querySelector('#method-detail');
const temperature = document.querySelector('#temperature');
const temperatureValue = document.querySelector('#temperature-value');
const temperatureHelp = document.querySelector('#temperature-help');
const limit = document.querySelector('#limit');

const methodDetails = {
  'min-p': 'Samples from tokens that pass a cutoff relative to the most likely token.',
  'top-p': 'Samples from the smallest set of tokens that reaches a probability target.',
  'top-k': 'Samples from a fixed number of the most likely tokens.',
  greedy: 'Chooses the most likely token at every step.',
  beam: 'Tracks several candidate continuations and returns the best one when ready.',
  sample: 'Samples from the entire vocabulary after temperature scaling.',
};

const history = [];
let socket;
let modelStatus;
let statusUnavailable = false;
let reconnectDelay = 500;
let reconnecting = false;
let activeReply;

function isConnected() {
  return socket?.readyState === WebSocket.OPEN;
}

function showConnection() {
  let label = 'Connecting';
  let state = 'waiting';
  if (isConnected()) {
    if (modelStatus?.ready) {
      label = 'Model ready';
      state = 'ready';
    } else if (modelStatus) {
      label = 'Checkpoint unavailable';
    } else {
      label = statusUnavailable ? 'Model status unavailable' : 'Checking model';
    }
  } else if (reconnecting) {
    label = 'Reconnecting';
    state = 'offline';
  }
  connection.dataset.state = state;
  if (connectionLabel.textContent !== label) connectionLabel.textContent = label;
}

function updateControls() {
  const generating = Boolean(activeReply);
  const fixedMethod = method.value === 'greedy' || method.value === 'beam';
  send.disabled = generating || !isConnected() || !modelStatus?.ready || !prompt.value.trim();
  clear.disabled = generating || history.length === 0;
  stop.hidden = !generating;
  stop.disabled = !isConnected() || Boolean(activeReply?.stopping);
  stop.textContent = activeReply?.stopping ? 'Stopping…' : 'Stop';
  method.disabled = generating;
  limit.disabled = generating;
  temperature.disabled = generating || fixedMethod;
  temperatureHelp.textContent = fixedMethod
    ? 'This strategy runs without temperature.'
    : 'Higher values give less likely tokens more of a chance.';
}

function showNotice(text) {
  notice.textContent = text;
  notice.hidden = !text;
}

function displayModel() {
  modelInfo.replaceChildren();
  const fields = [
    ['Model', modelStatus.model],
    ['Device', modelStatus.device],
    ['Training data', modelStatus.training_dialogues ? modelStatus.training_dialogues.toLocaleString() + ' public chats' : ''],
    ['Context window', modelStatus.context_window ? `${modelStatus.context_window} tokens` : ''],
  ];
  for (const [label, value] of fields) {
    if (!value) continue;
    const row = document.createElement('div');
    const name = document.createElement('dt');
    const info = document.createElement('dd');
    row.className = 'model-property';
    name.textContent = label;
    info.textContent = String(value);
    row.append(name, info);
    modelInfo.append(row);
  }
  modelInfo.hidden = modelInfo.childElementCount === 0;
}

async function refreshStatus() {
  try {
    const response = await fetch('/api/status', {cache: 'no-store'});
    if (!response.ok) throw new Error('Status unavailable');
    const data = await response.json();
    if (typeof data?.ready !== 'boolean') throw new Error('Invalid status');
    modelStatus = data;
    statusUnavailable = false;
    displayModel();
    if (!data.ready) showNotice('Run the training notebook to create a checkpoint, then restart the chat server.');
    else if (notice.textContent.startsWith('Run the training notebook')) showNotice('');
  } catch {
    statusUnavailable = true;
  }
  showConnection();
  updateControls();
}

function scrollToLatest() {
  scrollArea.scrollTop = scrollArea.scrollHeight;
}

function appendMessage(role, content) {
  const item = document.createElement('li');
  const label = document.createElement('p');
  const text = document.createElement('p');
  const meta = document.createElement('p');
  item.className = `message message--${role}`;
  label.className = 'message-role';
  label.textContent = role === 'user' ? 'You' : 'Model';
  text.className = 'message-text';
  text.textContent = content;
  text.hidden = !content;
  meta.className = 'message-meta';
  meta.hidden = true;
  item.append(label, text, meta);
  messages.append(item);
  empty.hidden = true;
  return {item, text, meta};
}

function appendDelta(delta) {
  if (!activeReply || !delta) return;
  const atBottom = scrollArea.scrollHeight - scrollArea.clientHeight - scrollArea.scrollTop < 64;
  activeReply.content += delta;
  activeReply.text.textContent = activeReply.content;
  activeReply.text.hidden = false;
  if (atBottom) scrollToLatest();
}

function finishReply(result) {
  if (!activeReply) return;
  const reply = activeReply;
  const stats = [];
  if (result.finish_reason === 'stopped') stats.push('Stopped');
  if (result.finish_reason === 'length') stats.push('Token limit reached');
  if (Number.isFinite(result.tokens)) stats.push(`${result.tokens} ${result.tokens === 1 ? 'token' : 'tokens'}`);
  if (Number.isFinite(result.first_token_ms)) stats.push(`${Math.round(result.first_token_ms)} ms to first text`);
  if (Number.isFinite(result.window_rebuilds)) {
    stats.push(`${result.window_rebuilds} window ${result.window_rebuilds === 1 ? 'rebuild' : 'rebuilds'}`);
  }
  if (reply.content.trim()) {
    history.push({role: 'assistant', content: reply.content});
    reply.meta.textContent = stats.join(' · ');
    reply.meta.hidden = !stats.length;
  } else {
    reply.item.remove();
  }
  activeReply = undefined;
  announcement.textContent = result.finish_reason === 'error' ? '' : 'Generation finished.';
  if (result.finish_reason === 'stopped') announcement.textContent = 'Generation stopped.';
  updateControls();
}

function receive(event) {
  let message;
  try {
    message = JSON.parse(event.data);
  } catch {
    finishReply({finish_reason: 'error'});
    showNotice('The server sent a response the chat could not read.');
    return;
  }
  if (message?.type === 'delta' && typeof message.text === 'string') appendDelta(message.text);
  if (message?.type === 'done') finishReply(message);
  if (message?.type === 'error') {
    finishReply({finish_reason: 'error'});
    showNotice(message.message || 'Generation failed. Try again.');
  }
}

function connect() {
  const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const current = new WebSocket(`${protocol}//${location.host}/ws`);
  socket = current;
  current.addEventListener('open', () => {
    reconnectDelay = 500;
    reconnecting = false;
    showConnection();
    updateControls();
    refreshStatus();
  });
  current.addEventListener('message', receive);
  current.addEventListener('close', () => {
    modelStatus = undefined;
    modelInfo.hidden = true;
    if (activeReply) {
      finishReply({finish_reason: 'error'});
      showNotice('The connection dropped during generation. Send a new message after it reconnects.');
    }
    reconnecting = true;
    showConnection();
    updateControls();
    setTimeout(connect, reconnectDelay);
    reconnectDelay = Math.min(2 * reconnectDelay, 8000);
  });
}

function tokenLimit() {
  const value = Math.round(limit.valueAsNumber);
  const bound = Number.isFinite(value) ? Math.max(1, Math.min(value, 160)) : 96;
  limit.value = String(bound);
  return bound;
}

composer.addEventListener('submit', (event) => {
  event.preventDefault();
  if (send.disabled) return;
  const content = prompt.value.trim();
  if (!content) return;
  showNotice('');
  history.push({role: 'user', content});
  appendMessage('user', content);
  activeReply = {...appendMessage('assistant', ''), content: '', stopping: false};
  activeReply.meta.textContent = 'Generating…';
  activeReply.meta.hidden = false;
  announcement.textContent = 'Generating a reply.';
  const request = {
    type: 'generate',
    messages: history.slice(-39),
    method: method.value,
    temperature: Number(temperature.value),
    max_new_tokens: tokenLimit(),
  };
  try {
    socket.send(JSON.stringify(request));
    prompt.value = '';
  } catch {
    finishReply({finish_reason: 'error'});
    showNotice('The message could not be sent. Try again when the connection is ready.');
  }
  updateControls();
  scrollToLatest();
});

stop.addEventListener('click', () => {
  if (!activeReply || !isConnected()) return;
  socket.send(JSON.stringify({type: 'stop'}));
  activeReply.stopping = true;
  updateControls();
  prompt.focus();
});

clear.addEventListener('click', () => {
  history.length = 0;
  messages.replaceChildren();
  empty.hidden = false;
  prompt.value = '';
  if (modelStatus?.ready) showNotice('');
  updateControls();
  prompt.focus();
});

for (const starter of document.querySelectorAll('.starter')) {
  starter.addEventListener('click', () => {
    prompt.value = starter.textContent;
    updateControls();
    prompt.focus();
    if (!send.disabled) composer.requestSubmit();
  });
}

prompt.addEventListener('input', updateControls);
prompt.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!send.disabled) composer.requestSubmit();
  }
});
method.addEventListener('change', () => {
  methodDetail.textContent = methodDetails[method.value];
  updateControls();
});
temperature.addEventListener('input', () => {
  temperatureValue.value = Number(temperature.value).toFixed(2);
});
limit.addEventListener('blur', tokenLimit);

if (location.host) {
  connect();
  setInterval(() => {
    if (isConnected() && !modelStatus?.ready) refreshStatus();
  }, 5000);
} else {
  connectionLabel.textContent = 'Server required';
  connection.dataset.state = 'offline';
  showNotice('Start the chat server and open its local URL.');
}
