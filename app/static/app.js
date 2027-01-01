const $ = (id) => document.getElementById(id);
const picks = new Map();           // movieId -> {title, rating}  (new-user ratings)
let selectedMovie = null;

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").className = isError ? "error" : "";
}

async function api(url, options) {
  const res = await fetch(url, options);
  let data = {};
  try { data = await res.json(); } catch (e) { /* not JSON */ }
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

function colorFor(text) {
  let h = 0;
  for (const ch of text) h = (h * 31 + ch.charCodeAt(0)) % 360;
  return `linear-gradient(135deg, hsl(${h},55%,38%), hsl(${(h + 40) % 360},55%,28%))`;
}

function initials(title) {
  return title.replace(/[^A-Za-z0-9 ]/g, "").split(" ")
    .filter((w) => !/^(the|a|an)$/i.test(w)).slice(0, 2)
    .map((w) => w[0] || "").join("").toUpperCase() || "?";
}

function makePoster(m) {
  const poster = document.createElement("div");
  poster.className = "poster";
  poster.style.background = colorFor(m.genres[0] || m.title);
  const tile = document.createElement("span");       // colored tile with initials (fallback)
  tile.textContent = initials(m.title);
  poster.appendChild(tile);
  if (m.poster_url) {
    const img = document.createElement("img");
    img.alt = `Poster of ${m.title}`;
    img.style.display = "none";                      // shown only after it has loaded
    img.addEventListener("load", () => { tile.remove(); img.style.display = "block"; });
    img.addEventListener("error", () => img.remove());   // tile stays if the poster cannot load
    poster.appendChild(img);                         // attach first, then start loading
    img.src = m.poster_url;
  }
  return poster;
}

function renderCards(list, note) {
  $("note").textContent = note || "";
  const box = $("cards");
  box.replaceChildren();
  if (!list.length) { setStatus("No results."); return; }
  for (const m of list) {
    const card = document.createElement("div");
    card.className = "card";
    const info = document.createElement("div");
    info.className = "info";
    const add = (cls, text) => {
      const p = document.createElement("p");
      p.className = cls; p.textContent = text; info.appendChild(p);
    };
    add("title", m.title);
    add("meta", [m.year ?? "year n/a", m.genres.join(", ") || "genre n/a"].join(" - "));
    if (m.score !== null) add("score", `score ${m.score}`);
    if (m.overview) add("plot", m.overview);
    if (m.reason) add("why", m.reason);
    card.append(makePoster(m), info);
    box.appendChild(card);
  }
}

async function run(task) {
  setStatus("Loading...");
  $("cards").replaceChildren();
  try { await task(); setStatus(""); }
  catch (e) { setStatus(e.message, true); $("note").textContent = ""; }
}

// ---- tabs ----
document.querySelectorAll(".tab").forEach((btn) => btn.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
  document.querySelectorAll(".panel").forEach((p) =>
    p.classList.toggle("hidden", p.id !== `tab-${btn.dataset.tab}`));
  $("cards").replaceChildren(); $("note").textContent = ""; setStatus("");
}));

// ---- existing user ----
$("user-go").addEventListener("click", () => run(async () => {
  const id = parseInt($("user-id").value, 10);
  if (!Number.isInteger(id) || id < 1) throw new Error("Enter a user id of 1 or more.");
  const d = await api(`/api/recommend/user/${id}`);
  renderCards(d.results, d.note);
}));

// ---- search helper (debounced) ----
function bindSearch(inputId, outId, onPick) {
  let timer;
  $(inputId).addEventListener("input", () => {
    clearTimeout(timer);
    const q = $(inputId).value.trim();
    if (q.length < 2) { $(outId).replaceChildren(); return; }
    timer = setTimeout(async () => {
      try {
        const d = await api(`/api/search?q=${encodeURIComponent(q)}`);
        $(outId).replaceChildren();
        if (!d.results.length) { $(outId).textContent = "No movie found with that title."; return; }
        for (const m of d.results) {
          const b = document.createElement("button");
          b.textContent = `${m.title}${m.year ? " (" + m.year + ")" : ""}`;
          b.addEventListener("click", () => onPick(m));
          $(outId).appendChild(b);
        }
      } catch (e) { setStatus(e.message, true); }
    }, 250);
  });
}

// ---- new user: rate a few movies ----
function drawPicks() {
  $("picks").replaceChildren();
  for (const [id, p] of picks) {
    const row = document.createElement("div");
    row.className = "pick-row";
    const name = document.createElement("span");
    name.textContent = p.title;
    const sel = document.createElement("select");
    sel.setAttribute("aria-label", `Your rating for ${p.title}`);
    for (let s = 5; s >= 1; s--) {
      const o = document.createElement("option");
      o.value = s; o.textContent = `${s} star${s > 1 ? "s" : ""}`;
      if (s === p.rating) o.selected = true;
      sel.appendChild(o);
    }
    sel.addEventListener("change", () => { p.rating = parseInt(sel.value, 10); updateGo(); });
    const rm = document.createElement("button");
    rm.textContent = "Remove";
    rm.addEventListener("click", () => { picks.delete(id); drawPicks(); });
    row.append(name, sel, rm);
    $("picks").appendChild(row);
  }
  updateGo();
}
function updateGo() {
  const n = picks.size;
  const liked = [...picks.values()].some((p) => p.rating >= 4);
  $("new-go").disabled = n < 3 || !liked;
  $("new-go").textContent = n < 3 ? `Rate ${3 - n} more`
    : !liked ? "Give at least one 4-5 star rating" : "Get recommendations";
}
bindSearch("new-search", "new-results", (m) => {
  if (picks.size < 20 && !picks.has(m.movieId)) picks.set(m.movieId, { title: m.title, rating: 5 });
  drawPicks();
});
$("new-go").addEventListener("click", () => run(async () => {
  const ratings = [...picks.entries()].map(([id, p]) => ({ movieId: id, rating: p.rating }));
  const d = await api("/api/recommend/new-rated", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ratings }),
  });
  renderCards(d.results, d.note);
}));

// ---- explore a movie ----
bindSearch("movie-search", "movie-results", (m) => run(async () => {
  selectedMovie = m;
  $("predict-title").textContent = m.title;
  $("predict-box").classList.remove("hidden");
  $("predict-out").textContent = "";
  const d = await api(`/api/movie/${m.movieId}`);
  renderCards(d.similar, `${d.note} Movies similar to "${m.title}".`);
}));
$("predict-go").addEventListener("click", async () => {
  if (!selectedMovie) return;
  try {
    const u = parseInt($("predict-user").value, 10);
    const d = await api(`/api/predict?user_id=${u}&movie_id=${selectedMovie.movieId}`);
    $("predict-out").textContent = `Predicted rating: ${d.predicted_rating} / 5`;
    setStatus("");
  } catch (e) { $("predict-out").textContent = ""; setStatus(e.message, true); }
});

// ---- start: show popular movies ----
drawPicks();
run(async () => {
  const d = await api("/api/popular");
  renderCards(d.results, "Popular with MovieLens users (not personalized).");
});