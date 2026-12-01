document.addEventListener('DOMContentLoaded', () => {
  if (window.lucide) lucide.createIcons();

  const storageKey = 'microsleepEvents';
  const labels = {
    yawn: 'Menguap',
    eyes_closed: 'Mata Tertutup',
  };
  const methodLabels = {
    yawn: 'Heuristik MAR',
    eyes_closed: 'Heuristik EAR',
  };
  const detailsCopy = {
    yawn: 'Mulut terbuka berkelanjutan terdeteksi menggunakan rasio MAR. Ini adalah indikator heuristik prototipe, bukan klasifikasi CNN atau diagnosis.',
    eyes_closed: 'Mata tertutup berkelanjutan terdeteksi menggunakan rasio EAR. Ini adalah indikator heuristik prototipe, bukan klasifikasi CNN atau diagnosis.',
  };

  // Preview placeholder events used ONLY when localStorage has no real camera events yet
  const samplePreviewEvents = [
    {
      id: 'SIM-001',
      type: 'eyes_closed',
      duration: 1.8,
      score: 0.178,
      timestamp: new Date(Date.now() - 4 * 60 * 1000).toISOString(),
      isSample: true,
    },
    {
      id: 'SIM-002',
      type: 'yawn',
      duration: 1.6,
      score: 0.712,
      timestamp: new Date(Date.now() - 11 * 60 * 1000).toISOString(),
      isSample: true,
    },
    {
      id: 'SIM-003',
      type: 'eyes_closed',
      duration: 2.1,
      score: 0.162,
      timestamp: new Date(Date.now() - 19 * 60 * 1000).toISOString(),
      isSample: true,
    },
    {
      id: 'SIM-004',
      type: 'yawn',
      duration: 1.4,
      score: 0.684,
      timestamp: new Date(Date.now() - 28 * 60 * 1000).toISOString(),
      isSample: true,
    },
  ];

  const clockEl = document.getElementById('liveClock');
  const eventListEl = document.getElementById('eventList');
  const emptyEventsEl = document.getElementById('emptyEvents');
  const filterTypeEl = document.getElementById('filterType');
  const filterSortEl = document.getElementById('filterSort');
  const filterSearchEl = document.getElementById('filterSearch');
  const clearFiltersBtn = document.getElementById('clearFilters');
  const activeFilterCountEl = document.getElementById('activeFilterCount');
  const notchTabs = [...document.querySelectorAll('.notch-tab')];

  let activeTab = 'all';
  let selectedKey = null;
  let chart = null;

  function formatTime(isoString) {
    return `${new Intl.DateTimeFormat('id-ID', {
      timeZone: 'Asia/Jakarta',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hour12: false,
    }).format(new Date(isoString))} WIB`;
  }

  function updateClock() {
    if (!clockEl) return;
    clockEl.textContent = formatTime(new Date().toISOString());
  }

  function getStoredEvents() {
    try {
      const parsed = JSON.parse(localStorage.getItem(storageKey) || '[]');
      if (!Array.isArray(parsed)) return [];
      return parsed
        .filter((ev) => labels[ev.type] && Number.isFinite(Date.parse(ev.timestamp)))
        .map((ev, index) => ({
          ...ev,
          id: ev.id || `EVT-${String(parsed.length - index).padStart(3, '0')}`,
          isSample: false,
        }));
    } catch {
      return [];
    }
  }

  function getActiveFilterCount() {
    let count = 0;
    if (activeTab !== 'all') count += 1;
    if (filterSortEl.value !== 'newest') count += 1;
    if (filterSearchEl.value.trim() !== '') count += 1;
    return count;
  }

  function applyFilters(events) {
    const query = filterSearchEl.value.trim().toLowerCase();
    let result = events.filter((ev) => {
      if (activeTab !== 'all' && ev.type !== activeTab) return false;
      if (!query) return true;
      const haystack = `${ev.id} ${labels[ev.type]} ${methodLabels[ev.type]} ${Number(ev.duration).toFixed(1)} ${formatTime(ev.timestamp)}`.toLowerCase();
      return haystack.includes(query);
    });

    const sortMode = filterSortEl.value;
    if (sortMode === 'longest') {
      result = [...result].sort((a, b) => Number(b.duration) - Number(a.duration));
    } else if (sortMode === 'oldest') {
      result = [...result].sort((a, b) => Date.parse(a.timestamp) - Date.parse(b.timestamp));
    } else {
      result = [...result].sort((a, b) => Date.parse(b.timestamp) - Date.parse(a.timestamp));
    }
    return result;
  }

  function renderDetail(item, allEvents) {
    const closedTotal = allEvents.filter((ev) => ev.type === 'eyes_closed').length;
    const yawnTotal = allEvents.filter((ev) => ev.type === 'yawn').length;

    document.getElementById('footTotal').textContent = `${allEvents.length} event`;
    document.getElementById('footClosed').textContent = String(closedTotal);
    document.getElementById('footYawn').textContent = String(yawnTotal);

    if (!item) {
      document.getElementById('detailCode').textContent = '#—';
      document.getElementById('detailBadge').textContent = 'Kosong';
      document.getElementById('detailMethod').textContent = 'Heuristik EAR/MAR';
      document.getElementById('detailUnit').textContent = 'Unit-01 (Lokal)';
      document.getElementById('detailSource').textContent = 'Tidak ada item terpilih';
      document.getElementById('detailDuration').textContent = '—';
      document.getElementById('detailScore').textContent = '—';
      document.getElementById('detailScoreLabel').textContent = 'Skor Geometri';
      document.getElementById('detailTime').textContent = '—';
      document.getElementById('detailDescription').textContent = 'Ubah filter atau mulai sesi di halaman Kamera Deteksi untuk melihat detail kejadian.';
      return;
    }

    const isYawn = item.type === 'yawn';
    document.getElementById('detailCode').textContent = `#${item.id}`;
    document.getElementById('detailBadge').textContent = item.isSample ? `${labels[item.type]} · Contoh` : labels[item.type];
    document.getElementById('detailMethod').textContent = methodLabels[item.type];
    document.getElementById('detailUnit').textContent = item.isSample ? 'Contoh Preview' : 'Unit-01 (Lokal)';
    document.getElementById('detailSource').textContent = item.isSample ? 'Data simulasi antarmuka' : 'Browser · On-device';
    document.getElementById('detailDuration').textContent = `${Number(item.duration).toFixed(1)} dtk`;
    document.getElementById('detailScore').textContent = Number(item.score).toFixed(3);
    document.getElementById('detailScoreLabel').textContent = isYawn ? 'Skor Geometri MAR' : 'Skor Geometri EAR';
    document.getElementById('detailTime').textContent = formatTime(item.timestamp);
    document.getElementById('detailDescription').textContent = item.isSample
      ? `${detailsCopy[item.type]} (Menampilkan contoh tampilan karena belum ada rekaman sesi kamera lokal.)`
      : detailsCopy[item.type];
  }

  function updateChart(realEvents) {
    const canvas = document.getElementById('drowsinessChart');
    const emptyEl = document.getElementById('chartEmpty');
    const buckets = new Map();

    realEvents.forEach((ev) => {
      const key = new Intl.DateTimeFormat('id-ID', {
        timeZone: 'Asia/Jakarta',
        hour: '2-digit',
        minute: '2-digit',
        hour12: false,
      }).format(new Date(ev.timestamp));
      buckets.set(key, (buckets.get(key) || 0) + 1);
    });

    const points = [...buckets.entries()].slice(-20);
    emptyEl.hidden = points.length > 0;
    if (!window.Chart || !canvas) return;

    if (chart) {
      chart.data.labels = points.map(([key]) => key);
      chart.data.datasets[0].data = points.map(([, count]) => count);
      chart.update();
      return;
    }

    chart = new Chart(canvas, {
      type: 'line',
      data: {
        labels: points.map(([key]) => key),
        datasets: [{
          label: 'Kejadian terdeteksi',
          data: points.map(([, count]) => count),
          borderColor: '#2563eb',
          backgroundColor(context) {
            const { chart: currentChart } = context;
            const { ctx, chartArea } = currentChart;
            if (!chartArea) return 'rgba(37, 99, 235, 0.16)';
            const gradient = ctx.createLinearGradient(0, chartArea.top, 0, chartArea.bottom);
            gradient.addColorStop(0, 'rgba(37, 99, 235, 0.22)');
            gradient.addColorStop(1, 'rgba(37, 99, 235, 0)');
            return gradient;
          },
          fill: true,
          tension: 0.36,
          borderWidth: 2.5,
          pointRadius: 3.5,
          pointHoverRadius: 5.5,
          pointBackgroundColor: '#ffffff',
          pointBorderColor: '#2563eb',
          pointBorderWidth: 2,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: {
            grid: { display: false },
            border: { display: false },
            ticks: { color: '#8a8ca3', maxRotation: 0 },
          },
          y: {
            beginAtZero: true,
            ticks: { precision: 0, color: '#8a8ca3', stepSize: 1 },
            grid: { color: 'rgba(138, 140, 163, 0.12)' },
            border: { display: false },
          },
        },
      },
    });
  }

  function render() {
    const realEvents = getStoredEvents();
    const isUsingSample = realEvents.length === 0;
    const displaySource = isUsingSample ? samplePreviewEvents : realEvents;

    const realYawns = realEvents.filter((ev) => ev.type === 'yawn').length;
    const realClosures = realEvents.filter((ev) => ev.type === 'eyes_closed').length;

    document.getElementById('sessionCount').textContent = `${realEvents.length} kejadian`;
    document.getElementById('alertCount').textContent = `${realClosures} kejadian`;
    document.getElementById('yawnCount').textContent = `${realYawns} menguap`;

    const cameraActive = localStorage.getItem('microsleepCameraActive') === 'true';
    document.getElementById('dashboardStatus').textContent = cameraActive ? 'Kamera aktif' : 'Demo lokal';
    const cameraStateEl = document.getElementById('cameraState');
    cameraStateEl.textContent = cameraActive ? 'Aktif' : 'Tidak aktif';
    cameraStateEl.classList.toggle('is-active', cameraActive);

    // Tab counts reflect the currently shown source
    document.getElementById('tabCountAll').textContent = String(displaySource.length);
    document.getElementById('tabCountYawn').textContent = String(displaySource.filter((e) => e.type === 'yawn').length);
    document.getElementById('tabCountClosed').textContent = String(displaySource.filter((e) => e.type === 'eyes_closed').length);

    const sourcePill = document.getElementById('dataSourcePill');
    sourcePill.textContent = isUsingSample ? 'Contoh preview' : `${realEvents.length} data lokal`;
    sourcePill.classList.toggle('is-live', !isUsingSample);

    // Sync filter badge & reset button
    const activeCount = getActiveFilterCount();
    activeFilterCountEl.textContent = String(activeCount);
    clearFiltersBtn.hidden = activeCount === 0;

    const filtered = applyFilters(displaySource);

    if (!filtered.some((item) => item.id === selectedKey)) {
      selectedKey = filtered[0] ? filtered[0].id : null;
    }

    eventListEl.innerHTML = '';
    emptyEventsEl.hidden = filtered.length > 0;

    filtered.slice(0, 30).forEach((item) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `event-row${item.id === selectedKey ? ' is-selected' : ''}`;
      btn.setAttribute('role', 'option');
      btn.setAttribute('aria-selected', String(item.id === selectedKey));

      const iconName = item.type === 'yawn' ? 'wind' : 'eye-off';
      btn.innerHTML = `
        <span class="row-avatar"><i data-lucide="${iconName}" aria-hidden="true"></i></span>
        <span class="row-main">
          <strong>#${item.id} · ${labels[item.type]}</strong>
          <small>${formatTime(item.timestamp)}</small>
        </span>
        <span class="row-pill">${item.isSample ? 'Contoh' : methodLabels[item.type]}</span>
        <span class="row-metric">${Number(item.duration).toFixed(1)} dtk</span>
      `;

      btn.addEventListener('click', () => {
        selectedKey = item.id;
        render();
      });

      eventListEl.append(btn);
    });

    const selectedItem = filtered.find((item) => item.id === selectedKey) || null;
    renderDetail(selectedItem, realEvents);
    updateChart(realEvents);
    if (window.lucide) lucide.createIcons();
  }

  function exportCsv() {
    const rows = [
      ['timestamp', 'event', 'duration_seconds', 'geometry_score'],
      ...getStoredEvents().map((ev) => [ev.timestamp, ev.type, ev.duration, ev.score]),
    ];
    const csv = rows
      .map((row) => row.map((v) => `"${String(v ?? '').replaceAll('"', '""')}"`).join(','))
      .join('\r\n');
    const url = URL.createObjectURL(new Blob(['\ufeff', csv], { type: 'text/csv;charset=utf-8' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'dontblink-log-deteksi.csv';
    link.click();
    URL.revokeObjectURL(url);
  }

  function setTab(tabValue) {
    activeTab = tabValue;
    filterTypeEl.value = tabValue;
    notchTabs.forEach((tab) => {
      const active = tab.dataset.tab === tabValue;
      tab.classList.toggle('active', active);
      tab.setAttribute('aria-selected', String(active));
    });
    render();
  }

  function resetAllFilters() {
    activeTab = 'all';
    filterTypeEl.value = 'all';
    filterSortEl.value = 'newest';
    filterSearchEl.value = '';
    setTab('all');
  }

  notchTabs.forEach((tab) => {
    tab.addEventListener('click', () => setTab(tab.dataset.tab));
  });
  filterTypeEl.addEventListener('change', () => setTab(filterTypeEl.value));
  filterSortEl.addEventListener('change', render);
  filterSearchEl.addEventListener('input', render);
  clearFiltersBtn.addEventListener('click', resetAllFilters);
  document.getElementById('emptyResetBtn').addEventListener('click', resetAllFilters);

  document.getElementById('btnExportCsv').addEventListener('click', exportCsv);
  document.getElementById('detailExportBtn').addEventListener('click', exportCsv);
  document.getElementById('footExportBtn').addEventListener('click', exportCsv);

  document.getElementById('refreshDashboard').addEventListener('click', render);
  document.getElementById('detailRefreshBtn').addEventListener('click', render);

  window.addEventListener('storage', render);
  window.addEventListener('microsleep:event', render);
  window.addEventListener('microsleep:camera-state', render);

  updateClock();
  setInterval(updateClock, 1000);
  render();
});
