const form = document.querySelector("#compare");
const runButton = document.querySelector("#run");
const connection = document.querySelector("#connection");
const runStatus = document.querySelector("#run-status");
const models = Object.fromEntries([...document.querySelectorAll(".model")].map(panel => [
  panel.dataset.variant,
  {
    panel,
    output: panel.querySelector(".output"),
    status: panel.querySelector(".model-status"),
    first: panel.querySelector('[data-metric="first"]'),
    rate: panel.querySelector('[data-metric="rate"]'),
    count: panel.querySelector('[data-metric="count"]'),
  },
]));
let activeSocket = null;

function showRunStatus(message, error = false) {
  runStatus.textContent = message;
  runStatus.dataset.error = String(error);
  runStatus.hidden = !message;
}

function setModelState(model, state, label) {
  model.panel.dataset.state = state;
  model.status.textContent = label;
}

async function checkStatus() {
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    if (!response.ok) throw new Error("Status unavailable");
    const status = await response.json();
    connection.dataset.ready = String(status.ready);
    if (status.ready) {
      connection.textContent = `${status.device.toUpperCase()} · ${status.context_length}-token context`;
      runButton.disabled = false;
      return;
    }
    const missing = Object.keys(status.variants).filter(variant => !status.variants[variant]);
    connection.textContent = "Waiting for checkpoints";
    showRunStatus(`Train ${missing.map(variant => variant.toUpperCase()).join(", ")}, then restart the server.`);
  } catch {
    connection.textContent = "Server unavailable";
    showRunStatus("Refresh after starting the local server.", true);
  }
}

async function showBenchmark() {
  try {
    const response = await fetch("/api/benchmark", { cache: "no-store" });
    const benchmark = response.ok ? await response.json() : null;
    if (!benchmark?.rows.length) return;
    const table = document.querySelector("#benchmark");
    const cells = new Map(benchmark.rows.map(row => [
      `${row.variant}:${row.mode}`, row.total_tokens_per_second,
    ]));
    for (const cell of table.querySelectorAll("[data-mode]")) {
      const rate = cells.get(`${cell.parentElement.dataset.variant}:${cell.dataset.mode}`);
      if (Number.isFinite(rate)) cell.textContent = rate.toFixed(1);
    }
    document.querySelector("#benchmark-settings").textContent =
      `${benchmark.prompt_tokens}-token prompts · Batch size ${benchmark.batch_size} · ` +
      `${benchmark.output_tokens} output tokens per request · ${benchmark.device.toUpperCase()}`;
    table.hidden = false;
  } catch {
    // A saved result is optional for the live comparison.
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  if (activeSocket) {
    activeSocket.close();
    showRunStatus("Comparison stopped.");
    return;
  }

  const prompt = document.querySelector("#prompt").value;
  if (!prompt.trim()) {
    showRunStatus("Enter a prompt to compare.", true);
    return;
  }
  const request = {
    prompt,
    max_new_tokens: document.querySelector("#length").valueAsNumber,
    use_cache: document.querySelector("#cache").checked,
  };

  for (const model of Object.values(models)) {
    model.output.textContent = "";
    model.first.textContent = "—";
    model.rate.textContent = "—";
    model.count.textContent = "—";
    setModelState(model, "queued", "Queued");
  }
  runButton.textContent = "Stop";
  runButton.formNoValidate = true;
  showRunStatus(request.use_cache ? "Running with the KV cache." : "Running full-prefix recomputation.");

  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const socket = new WebSocket(`${protocol}//${window.location.host}/ws`);
  activeSocket = socket;
  let ended = false;
  socket.addEventListener("open", () => socket.send(JSON.stringify(request)));
  socket.addEventListener("message", event => {
    const data = JSON.parse(event.data);
    const model = models[data.variant];
    if (data.type === "model_started") {
      setModelState(model, "running", `Generating · ${data.prompt_tokens} input tokens`);
    } else if (data.type === "token") {
      if (data.text) model.output.append(document.createTextNode(data.text));
      model.count.textContent = data.tokens;
      model.first.textContent = `${data.first_token_ms.toFixed(1)} ms`;
      if (data.decode_tokens_per_second !== null) {
        model.rate.textContent = `${data.decode_tokens_per_second.toFixed(1)} tok/s`;
      }
    } else if (data.type === "model_done") {
      const finish = data.finish_reason === "eos" ? "End of text" : "Token limit reached";
      setModelState(model, "complete", finish);
      if (!model.output.textContent) model.output.textContent = "No visible text emitted.";
    } else if (data.type === "done") {
      ended = true;
      showRunStatus("Comparison complete.");
    } else if (data.type === "error") {
      ended = true;
      showRunStatus(data.message, true);
      socket.close();
    }
  });
  socket.addEventListener("close", () => {
    activeSocket = null;
    runButton.textContent = "Run comparison";
    runButton.formNoValidate = false;
    for (const model of Object.values(models)) {
      if (model.panel.dataset.state !== "complete") setModelState(model, "waiting", "Waiting");
    }
    if (!ended && runStatus.textContent !== "Comparison stopped.") {
      showRunStatus("The streaming connection closed. Run the comparison again to retry.", true);
    }
  });
});

checkStatus();
showBenchmark();
