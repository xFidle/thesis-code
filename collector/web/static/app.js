const currentSetId = () => document.getElementById("current-set")?.dataset.setId;

const fetchQueue = { waiting: [], running: null };

function enqueueFetch(setId, fetcher) {
  fetchQueue.waiting.push({ setId, fetcher });
  runFetchQueue();
}

async function runFetchQueue() {
  renderFetchQueue();
  if (fetchQueue.running || !fetchQueue.waiting.length) return;
  const job = (fetchQueue.running = fetchQueue.waiting.shift());
  renderFetchQueue();
  try {
    const response = await fetch(`/sets/${job.setId}/${job.fetcher}/more`, { method: "POST" });
    if (response.ok && job.setId === currentSetId())
      htmx.swap("#grid", await response.text(), { swapStyle: "beforeend" });
  } finally {
    fetchQueue.running = null;
    runFetchQueue();
  }
}

function renderFetchQueue() {
  const setId = currentSetId();
  const { waiting, running } = fetchQueue;

  for (const group of document.querySelectorAll(".fetch-group")) {
    let total = 0;
    for (const button of group.querySelectorAll("[data-fetcher]")) {
      const here = (job) => job?.setId === setId && job.fetcher === button.dataset.fetcher;
      const queued = waiting.filter(here).length;
      button.classList.toggle("is-fetching", here(running));
      button.dataset.queued = queued || "";
      total += queued;
    }
    group.firstElementChild.dataset.queued = total || "";
  }

  const chip = document.getElementById("fetch-queue");
  const elsewhere = [running, ...waiting].filter((job) => job && job.setId !== setId);
  chip.hidden = !elsewhere.length;
  chip.textContent = `${elsewhere.length} fetch${elsewhere.length > 1 ? "es" : ""} for other sets`;
  chip.title = elsewhere.map((job) => `${job.setId} ${job.fetcher}${job === running ? " (running)" : ""}`).join("\n");
}

const setTimer = { setId: null, start: 0 };

function renderSetTimer() {
  const el = document.getElementById("set-timer");
  if (!el) return;
  const setId = currentSetId();
  if (setId !== setTimer.setId) Object.assign(setTimer, { setId, start: Date.now() });
  const seconds = Math.floor((Date.now() - setTimer.start) / 1000);
  el.textContent = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  el.classList.toggle("overtime", seconds > 120);
}

setInterval(renderSetTimer, 1000);

const CARDS = "#grid > article, #discarded > article";

const DECISION_KEYS = {
  r: { decision: "REJECTED" },
  y: { decision: "YOLO" },
  Escape: { decision: "" },
};

function decisionFor(key) {
  if (Object.hasOwn(DECISION_KEYS, key)) return DECISION_KEYS[key];
  const n = /^[1-9]$/.test(key) ? Number(key) : 0;
  const submodels = Number(document.getElementById("current-set").dataset.submodels);
  return n >= 1 && n <= submodels ? { decision: "ACCEPTED", submodel: n - 1 } : null;
}

function openPreview(src) {
  const preview = document.getElementById("preview");
  preview.querySelector("img").src = src;
  preview.showModal();
}

function moveFocus(key) {
  const cards = [...document.querySelectorAll(CARDS)].filter((c) => c.offsetParent !== null);
  const cols = cards.filter((c) => c.offsetTop === cards[0]?.offsetTop).length;
  const step = { h: -1, l: 1, j: cols, k: -cols, ArrowLeft: -1, ArrowRight: 1, ArrowDown: cols, ArrowUp: -cols }[key];
  if (step === undefined) return false;
  const i = cards.indexOf(document.activeElement);
  (i === -1 ? cards[0] : cards[i + step])?.focus();
  return true;
}

document.addEventListener("click", (e) => {
  const button = e.target.closest("[data-fetcher]:enabled");
  if (button) enqueueFetch(currentSetId(), button.dataset.fetcher);
});

document.addEventListener("keydown", (e) => {
  const preview = document.getElementById("preview");
  if (e.key === " " && preview.open) {
    e.preventDefault();
    preview.close();
    return;
  }
  if (e.target.tagName === "INPUT" || document.querySelector("dialog[open]") || e.altKey || e.metaKey) return;

  if (e.ctrlKey) {
    if (e.key === "p" || e.key === "n") {
      e.preventDefault();
      document.getElementById(e.key === "p" ? "prev-set" : "next-set").click();
    }
    return;
  }

  switch (e.key) {
    case "?":
      document.getElementById("instructions").showModal();
      break;
    case " ":
      if (!e.target.matches(CARDS)) return;
      openPreview(e.target.querySelector("img").src);
      break;
    case "p":
      document.getElementById("reference").click();
      break;
    case "f": {
      const nextSetId = document.getElementById("next-set").dataset.setId;
      if (nextSetId)
        for (const button of document.querySelectorAll("#fetch-EBAY [data-fetcher]"))
          enqueueFetch(nextSetId, button.dataset.fetcher);
      break;
    }
    default:
      if (!moveFocus(e.key)) return;
  }
  e.preventDefault();
});

for (const event of ["DOMContentLoaded", "htmx:afterSettle", "htmx:historyRestore"]) {
  document.addEventListener(event, () => {
    renderFetchQueue();
    renderSetTimer();
  });
}
