// Loaded once in <head>. hx-boost swaps only <body>, so state here survives navigation between sets;
// anything that draws into the page re-renders after each swap (see "Re-render hooks" at the bottom).

const currentSetId = () => document.getElementById("current-set")?.dataset.setId;

// ----------------------------------------------------------------------------------------------------
// Fetch queue: fetches run one at a time in click order, also for sets other than the current one.
// ----------------------------------------------------------------------------------------------------
const FETCH_NEXT_FETCHERS = ["EBAY_US", "EBAY_GB", "EBAY_DE"];
const fetchQueue = { waiting: [], running: null };

function enqueueFetch(setId, fetcher) {
  fetchQueue.waiting.push({ setId, fetcher });
  renderFetchQueue();
  runFetchQueue();
}

async function runFetchQueue() {
  if (fetchQueue.running || fetchQueue.waiting.length === 0) return;
  const job = (fetchQueue.running = fetchQueue.waiting.shift());
  renderFetchQueue();
  try {
    const url = `/sets/${encodeURIComponent(job.setId)}/${encodeURIComponent(job.fetcher)}/more`;
    const response = await fetch(url, { method: "POST" });
    if (response.ok && job.setId === currentSetId()) {
      htmx.swap("#grid", await response.text(), { swapStyle: "beforeend" });
    }
  } finally {
    fetchQueue.running = null;
    renderFetchQueue();
    runFetchQueue();
  }
}

function renderFetchQueue() {
  const setId = currentSetId();
  const { waiting, running } = fetchQueue;
  const isHere = (job, fetchers) =>
    job.setId === setId && fetchers.includes(job.fetcher);
  const showCount = (badge, count) => {
    badge.textContent = count ? `${count} queued` : "";
    badge.classList.toggle("hidden", !count);
  };

  for (const group of document.querySelectorAll(".fetch-group")) {
    const fetchers = [
      ...group.querySelectorAll(".fetch-button[data-fetcher]"),
    ].map((b) => b.dataset.fetcher);
    group.classList.toggle(
      "is-running",
      !!running && isHere(running, fetchers),
    );
    showCount(
      group.querySelector(":scope > button .queued-badge"),
      waiting.filter((j) => isHere(j, fetchers)).length,
    );
  }

  for (const button of document.querySelectorAll(
    ".fetch-button[data-fetcher]",
  )) {
    const fetchers = [button.dataset.fetcher];
    button.classList.toggle(
      "is-fetching",
      !!running && isHere(running, fetchers),
    );
    showCount(
      button.querySelector(".queued-badge"),
      waiting.filter((j) => isHere(j, fetchers)).length,
    );
  }

  const chip = document.getElementById("fetch-queue");
  const elsewhere = [running, ...waiting].filter(
    (job) => job && job.setId !== setId,
  );
  chip.textContent = elsewhere.length
    ? `${elsewhere.length} fetch${elsewhere.length > 1 ? "es" : ""} for other sets`
    : "";
  chip.title = elsewhere
    .map(
      (job) =>
        `${job.setId} ${job.fetcher}${job === running ? " (running)" : ""}`,
    )
    .join("\n");
  chip.classList.toggle("hidden", !elsewhere.length);
}

document.addEventListener("click", (e) => {
  const button = e.target.closest(
    ".fetch-button[data-fetcher]:not([disabled])",
  );
  if (button) enqueueFetch(currentSetId(), button.dataset.fetcher);
});

// ----------------------------------------------------------------------------------------------------
// Set timer: time spent on the current set, red past the limit.
// ----------------------------------------------------------------------------------------------------
const SET_TIMER_LIMIT_SECONDS = 120;
const setTimer = { setId: null, start: 0 };

function renderSetTimer() {
  const el = document.getElementById("set-timer");
  if (!el) return;
  const setId = currentSetId();
  if (setId !== setTimer.setId)
    Object.assign(setTimer, { setId, start: Date.now() });
  const seconds = Math.floor((Date.now() - setTimer.start) / 1000);
  el.textContent = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  el.classList.toggle("overtime", seconds > SET_TIMER_LIMIT_SECONDS);
}

setInterval(renderSetTimer, 1000);

// ----------------------------------------------------------------------------------------------------
// Keyboard shortcuts
// ----------------------------------------------------------------------------------------------------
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
  const cards = [...document.querySelectorAll(CARDS)].filter(
    (c) => c.offsetParent !== null,
  );
  const cols = cards.filter((c) => c.offsetTop === cards[0]?.offsetTop).length;
  const step = {
    h: -1,
    l: 1,
    j: cols,
    k: -cols,
    ArrowLeft: -1,
    ArrowRight: 1,
    ArrowDown: cols,
    ArrowUp: -cols,
  }[key];
  if (step === undefined) return false;
  const i = cards.indexOf(document.activeElement);
  (i === -1 ? cards[0] : cards[i + step])?.focus();
  return true;
}

document.addEventListener("keydown", (e) => {
  const preview = document.getElementById("preview");
  if (e.key === " " && preview.open) {
    e.preventDefault();
    preview.close();
    return;
  }
  if (
    e.target.tagName === "INPUT" ||
    document.querySelector("dialog[open]") ||
    e.altKey ||
    e.metaKey
  )
    return;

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
        FETCH_NEXT_FETCHERS.forEach((fetcher) =>
          enqueueFetch(nextSetId, fetcher),
        );
      break;
    }
    default:
      if (!moveFocus(e.key)) return;
  }
  e.preventDefault();
});

// ----------------------------------------------------------------------------------------------------
// Re-render hooks: after the first load, every htmx swap and back/forward navigation.
// ----------------------------------------------------------------------------------------------------
for (const event of [
  "DOMContentLoaded",
  "htmx:afterSettle",
  "htmx:historyRestore",
]) {
  document.addEventListener(event, () => {
    renderFetchQueue();
    renderSetTimer();
  });
}
