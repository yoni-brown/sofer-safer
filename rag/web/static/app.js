(() => {
  const qInput = document.querySelector('#q');
  const statusEl = document.querySelector('#status');
  const resultsEl = document.querySelector('#results');
  const modeBtns = document.querySelectorAll('.mode-btn');

  let mode = 'search';
  let inFlight = null;

  // mode switching
  modeBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      mode = btn.dataset.mode;
      modeBtns.forEach(b => b.classList.toggle('active', b === btn));
      qInput.focus();
    });
  });

  qInput.addEventListener('input', () => {
    document.body.classList.toggle('has-query', qInput.value.length > 0);
  });

  qInput.addEventListener('keydown', async (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      const q = qInput.value.trim();
      if (!q) return;
      await runSearch(q);
    } else if (e.key === 'Escape') {
      qInput.value = '';
      resultsEl.innerHTML = '';
      statusEl.classList.add('hidden');
      document.body.classList.remove('has-results', 'has-query');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  });

  async function runSearch(q) {
    if (inFlight) inFlight.abort();
    const ctrl = new AbortController();
    inFlight = ctrl;

    document.body.classList.add('has-results');
    statusEl.classList.remove('hidden');
    statusEl.innerHTML = mode === 'idea'
      ? 'asking Claude for contrast<span class="dots"></span>'
      : 'searching<span class="dots"></span>';
    resultsEl.innerHTML = '';

    const path = mode === 'idea' ? '/api/idea' : '/api/search';
    const url = `${path}?q=${encodeURIComponent(q)}`;

    try {
      const resp = await fetch(url, { signal: ctrl.signal });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

      if (mode === 'idea') {
        // Streamed NDJSON: progress events + final data
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buf = '';
        const startedAt = Date.now();
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          let nl;
          while ((nl = buf.indexOf('\n')) !== -1) {
            const line = buf.slice(0, nl).trim();
            buf = buf.slice(nl + 1);
            if (!line) continue;
            const msg = JSON.parse(line);
            handleIdeaEvent(msg, startedAt);
          }
        }
      } else {
        const data = await resp.json();
        statusEl.classList.add('hidden');
        render(data);
      }
    } catch (err) {
      if (err.name === 'AbortError') return;
      statusEl.innerHTML = `<span style="color:#8a4a1a">error: ${escape(err.message)}</span>`;
    } finally {
      if (inFlight === ctrl) inFlight = null;
    }
  }

  function handleIdeaEvent(msg, startedAt) {
    const secs = ((Date.now() - startedAt) / 1000).toFixed(0);
    if (msg.phase === 'done') {
      statusEl.classList.add('hidden');
      render(msg);
      return;
    }
    const phaseLabel = {
      counter: 'writing counter-claim',
      counter_done: 'counter-claim ready',
      retrieve: 'retrieving candidates',
      retrieve_done: `${msg.n_candidates} candidates retrieved`,
      rerank: `rating ${(msg.msg || '').match(/\d+/)?.[0] || ''} sources`,
    }[msg.phase] || msg.phase;
    statusEl.innerHTML =
      `<span>${phaseLabel}</span><span class="dots"></span>` +
      `<span class="status-time">${secs}s</span>`;
  }

  function render(data) {
    resultsEl.innerHTML = '';
    if (data.mode === 'idea') {
      if (data.counter_claim) {
        resultsEl.appendChild(renderCounter(data.counter_claim));
      }
      if (data.supporting && data.supporting.length) {
        resultsEl.appendChild(renderGroupLabel('supporting', 'support'));
        data.supporting.forEach(h => resultsEl.appendChild(renderHit(h)));
      }
      if (data.contradicting && data.contradicting.length) {
        resultsEl.appendChild(renderGroupLabel('contradicting', 'contradict'));
        data.contradicting.forEach(h => resultsEl.appendChild(renderHit(h)));
      }
      if ((!data.supporting || !data.supporting.length) &&
          (!data.contradicting || !data.contradicting.length)) {
        resultsEl.appendChild(renderEmpty('no clear stance found — try search mode instead'));
      }
    } else {
      if (!data.hits || !data.hits.length) {
        resultsEl.appendChild(renderEmpty('nothing matched'));
      } else {
        data.hits.forEach(h => resultsEl.appendChild(renderHit(h)));
      }
    }
  }

  function renderCounter(text) {
    const el = document.createElement('div');
    el.className = 'counter';
    el.textContent = `counter-claim used for retrieval: ${text}`;
    return el;
  }

  function renderGroupLabel(text, kind) {
    const el = document.createElement('div');
    el.className = 'group-label' + (kind === 'contradict' ? ' contradict' : '');
    el.textContent = text;
    return el;
  }

  function renderHit(h) {
    const el = document.createElement('article');
    el.className = 'hit';

    const head = document.createElement('div');
    head.className = 'hit-head';
    const refText = h.ref || h.book || '';
    const ref = document.createElement('a');
    ref.className = 'hit-ref';
    ref.textContent = refText;
    ref.href = sefariaUrl(refText);
    ref.target = '_blank';
    ref.rel = 'noopener';
    head.appendChild(ref);
    if (h.categories && h.categories.length) {
      const cats = document.createElement('span');
      cats.className = 'hit-cats';
      cats.textContent = h.categories.join(' / ');
      head.appendChild(cats);
    }
    if (typeof h.support === 'number' || typeof h.contradict === 'number') {
      const score = document.createElement('span');
      score.className = 'hit-score';
      score.textContent = `support ${fmt(h.support)} · contradict ${fmt(h.contradict)}`;
      head.appendChild(score);
    }
    el.appendChild(head);

    if (h.note) {
      const note = document.createElement('div');
      note.className = 'hit-note';
      note.textContent = h.note;
      el.appendChild(note);
    }

    if (h.he_text) {
      const he = document.createElement('div');
      he.className = 'hit-he';
      he.lang = 'he';
      he.dir = 'rtl';
      he.textContent = h.he_text;
      el.appendChild(he);
    }
    if (h.en_text) {
      if (h.en_version) {
        const ver = document.createElement('div');
        ver.className = 'hit-en-version';
        ver.textContent = `translation: ${h.en_version}`;
        el.appendChild(ver);
      }
      const en = document.createElement('div');
      en.className = 'hit-en';
      en.textContent = h.en_text;
      el.appendChild(en);
    }
    return el;
  }

  function renderEmpty(msg) {
    const el = document.createElement('div');
    el.className = 'group-label';
    el.textContent = msg;
    return el;
  }

  function sefariaUrl(ref) {
    // Sefaria accepts refs like "Genesis.1.1" or "Mishneh_Torah,_Neighbors.12.13".
    // Split on the last space before the colon-separated coordinates, then
    // spaces→underscores in the book, colons→dots in the path.
    const m = ref.match(/^(.+?)\s([\d:]+)$/);
    let url;
    if (m) {
      const book = m[1].replace(/\s+/g, '_');
      const path = m[2].replace(/:/g, '.');
      url = `${book}.${path}`;
    } else {
      url = ref.replace(/\s+/g, '_');
    }
    return `https://www.sefaria.org/${encodeURI(url)}`;
  }

  function fmt(x) {
    return (x === null || x === undefined) ? '–' : `${Math.round(x)}/10`;
  }

  function escape(s) {
    const d = document.createElement('div');
    d.textContent = s;
    return d.innerHTML;
  }
})();
