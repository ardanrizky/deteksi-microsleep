document.addEventListener('DOMContentLoaded', () => {
  if (window.lucide) lucide.createIcons();
  const storageKey = 'microsleepEvents';
  const eventList = document.getElementById('eventList');
  const labels = { yawn: 'Indikasi menguap', eyes_closed: 'Mata tertutup lama' };
  const details = { yawn: 'Mulut terbuka berkelanjutan terdeteksi dengan rasio MAR. Ini heuristik, bukan klasifikasi CNN.', eyes_closed: 'Mata tertutup berkelanjutan terdeteksi dengan rasio EAR. Ini heuristik, bukan diagnosis.' };
  const clock = document.getElementById('liveClock');
  let chart = null;

  function updateClock() {
    clock.textContent = new Intl.DateTimeFormat('id-ID', { timeZone: 'Asia/Jakarta', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }).format(new Date()) + ' WIB';
  }

  function getEvents() {
    try {
      const events = JSON.parse(localStorage.getItem(storageKey) || '[]');
      return Array.isArray(events) ? events.filter((event) => labels[event.type] && Number.isFinite(Date.parse(event.timestamp))) : [];
    } catch {
      return [];
    }
  }

  function render() {
    const events = getEvents();
    const yawns = events.filter((event) => event.type === 'yawn').length;
    const closures = events.filter((event) => event.type === 'eyes_closed').length;
    document.getElementById('sessionCount').textContent = `${events.length} kejadian`;
    document.getElementById('alertCount').textContent = `${closures} kejadian`;
    document.getElementById('yawnCount').textContent = `${yawns} menguap`;
    const active = localStorage.getItem('microsleepCameraActive') === 'true';
    document.getElementById('dashboardStatus').textContent = active ? 'Kamera aktif' : 'Demo lokal';
    document.getElementById('cameraState').textContent = active ? 'Aktif' : 'Tidak aktif';
    document.getElementById('cameraState').className = `text-2xl font-extrabold mt-1 ${active ? 'text-emerald-600' : 'text-slate-800'}`;
    eventList.querySelectorAll('.event-card').forEach((card) => card.remove());
    document.getElementById('sampleEvents').classList.add('hidden');
    const empty = document.getElementById('emptyEvents');
    empty.classList.toggle('hidden', events.length > 0);
    events.slice(0, 30).forEach((event) => {
      const yawn = event.type === 'yawn';
      const card = document.createElement('article');
      card.className = `event-card border-l-4 ${yawn ? 'border-amber-500 bg-amber-50/50' : 'border-rose-500 bg-rose-50/50'} p-3 rounded-r-xl`;
      const time = new Intl.DateTimeFormat('id-ID', { timeZone: 'Asia/Jakarta', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }).format(new Date(event.timestamp));
      const heading = document.createElement('div');
      heading.className = 'flex items-center justify-between';
      const badge = document.createElement('span');
      badge.className = `text-[11px] font-bold uppercase px-2 py-0.5 rounded ${yawn ? 'text-amber-800 bg-amber-200/60' : 'text-rose-700 bg-rose-200/60'}`;
      badge.textContent = labels[event.type];
      const timeEl = document.createElement('time');
      timeEl.className = 'text-[11px] text-slate-500 font-mono';
      timeEl.dateTime = event.timestamp;
      timeEl.textContent = `${time} WIB`;
      heading.append(badge, timeEl);
      const description = document.createElement('p');
      description.className = 'text-xs font-semibold text-slate-800 mt-2';
      description.textContent = `${details[event.type]} Durasi ${Number(event.duration).toFixed(1)} dtk; skor geometri ${Number(event.score).toFixed(3)}.`;
      card.append(heading, description);
      eventList.append(card);
    });
    updateChart(events);
  }

  function updateChart(events) {
    const canvas = document.getElementById('drowsinessChart');
    const empty = document.getElementById('chartEmpty');
    const buckets = new Map();
    events.forEach((event) => {
      const date = new Date(event.timestamp);
      const key = new Intl.DateTimeFormat('id-ID', { timeZone: 'Asia/Jakarta', hour: '2-digit', minute: '2-digit', hour12: false }).format(date);
      buckets.set(key, (buckets.get(key) || 0) + 1);
    });
    const points = [...buckets.entries()].slice(-20);
    empty.classList.toggle('hidden', points.length > 0);
    if (!window.Chart) return;
    if (chart) {
      chart.data.labels = points.map(([key]) => key);
      chart.data.datasets[0].data = points.map(([, count]) => count);
      chart.update();
      return;
    }
    chart = new Chart(canvas, {
      type: 'line',
      data: { labels: points.map(([key]) => key), datasets: [{
        label: 'Event terdeteksi',
        data: points.map(([, count]) => count),
        borderColor: '#6c5ce7',
        backgroundColor(context) {
          const { chart: currentChart } = context;
          const { ctx, chartArea } = currentChart;
          if (!chartArea) return 'rgba(108, 92, 231, 0.16)';
          const gradient = ctx.createLinearGradient(0, chartArea.top, 0, chartArea.bottom);
          gradient.addColorStop(0, 'rgba(108, 92, 231, 0.2)');
          gradient.addColorStop(1, 'rgba(108, 92, 231, 0)');
          return gradient;
        },
        fill: true,
        tension: 0.38,
        borderWidth: 2.5,
        pointRadius: 3,
        pointHoverRadius: 5,
        pointBackgroundColor: '#ffffff',
        pointBorderColor: '#6c5ce7',
        pointBorderWidth: 2
      }] },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { display: false }, border: { display: false }, ticks: { color: '#9292a5', maxRotation: 0 } },
          y: { beginAtZero: true, ticks: { precision: 0, color: '#9292a5', stepSize: 1 }, grid: { color: 'rgba(115, 113, 145, 0.12)' }, border: { display: false } }
        }
      }
    });
  }

  document.getElementById('btnExportCsv').addEventListener('click', () => {
    const rows = [['timestamp', 'event', 'duration_seconds', 'geometry_score'], ...getEvents().map((event) => [event.timestamp, event.type, event.duration, event.score])];
    const csv = rows.map((row) => row.map((value) => `"${String(value ?? '').replaceAll('"', '""')}"`).join(',')).join('\r\n');
    const url = URL.createObjectURL(new Blob(['\ufeff', csv], { type: 'text/csv;charset=utf-8' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'log-deteksi-lokal.csv';
    link.click();
    URL.revokeObjectURL(url);
  });
  document.getElementById('refreshDashboard').addEventListener('click', render);
  window.addEventListener('storage', render);
  window.addEventListener('microsleep:event', render);
  window.addEventListener('microsleep:camera-state', render);
  updateClock();
  setInterval(updateClock, 1000);
  render();
});
