document.addEventListener('DOMContentLoaded', () => {
  if (window.lucide) lucide.createIcons();

  const video = document.getElementById('cameraVideo');
  const placeholder = document.getElementById('cameraPlaceholder');
  const status = document.getElementById('cameraStatus');
  const mobileStatus = document.getElementById('cameraStatusMobile');
  const message = document.getElementById('cameraMessage');
  const startButton = document.getElementById('startCamera');
  const stopButton = document.getElementById('stopCamera');
  const previewDot = document.getElementById('previewDot');
  const previewLabel = document.getElementById('previewLabel');
  const canvas = document.getElementById('landmarkCanvas');
  const context = canvas.getContext('2d');
  const detectionPanel = document.getElementById('detectionPanel');
  const detectionLabel = document.getElementById('detectionLabel');
  const detectionDetail = document.getElementById('detectionDetail');
  const faceValue = document.getElementById('faceValue');
  const earValue = document.getElementById('earValue');
  const closedDuration = document.getElementById('closedDuration');
  const eventCount = document.getElementById('eventCount');
  const eyeIndices = [[33, 160, 158, 133, 153, 144], [362, 385, 387, 263, 373, 380]];
  let stream = null;
  let landmarker = null;
  let visionLibrary = null;
  let detectorError = null;
  let animationFrame = 0;
  let lastVideoTime = -1;
  let closedSince = null;
  let warningCount = 0;
  let warningActive = false;
  let lastWarning = 0;
  const closedThreshold = 0.18;
  const warningDuration = 1.5;
  const warningCooldown = 5000;

  // Web Audio API untuk Suara Alarm
  let audioContext = null;
  let alarmInterval = null;

  function initAudio() {
    if (!audioContext) {
      audioContext = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (audioContext && audioContext.state === 'suspended') {
      audioContext.resume();
    }
  }

  function playAlertBeep(frequency = 900, duration = 0.2, type = 'sawtooth') {
    try {
      initAudio();
      if (!audioContext) return;
      const osc = audioContext.createOscillator();
      const gain = audioContext.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(frequency, audioContext.currentTime);
      gain.gain.setValueAtTime(0.25, audioContext.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.01, audioContext.currentTime + duration);
      osc.connect(gain);
      gain.connect(audioContext.destination);
      osc.start();
      osc.stop(audioContext.currentTime + duration);
    } catch (e) {
      console.warn('Gagal memutar audio:', e);
    }
  }

  function startAlarmSound() {
    if (alarmInterval) return;
    // Suara sirine / dual-tone alarm dua nada cepat
    playAlertBeep(950, 0.18, 'sawtooth');
    setTimeout(() => playAlertBeep(750, 0.18, 'sawtooth'), 200);
    alarmInterval = setInterval(() => {
      playAlertBeep(950, 0.18, 'sawtooth');
      setTimeout(() => playAlertBeep(750, 0.18, 'sawtooth'), 200);
    }, 450);

    const frame = document.querySelector('.camera-frame');
    if (frame) {
      frame.classList.add('ring-4', 'ring-rose-500', 'animate-pulse');
    }
  }

  function stopAlarmSound() {
    if (alarmInterval) {
      clearInterval(alarmInterval);
      alarmInterval = null;
    }
    const frame = document.querySelector('.camera-frame');
    if (frame) {
      frame.classList.remove('ring-4', 'ring-rose-500', 'animate-pulse');
    }
  }

  function distance(a, b) {
    return Math.hypot(a.x - b.x, a.y - b.y);
  }

  function eyeAspectRatio(points, indices) {
    const [a, b, c, d, e, f] = indices.map((index) => ({
      x: points[index].x * video.videoWidth,
      y: points[index].y * video.videoHeight
    }));
    return (distance(b, f) + distance(c, e)) / (2 * distance(a, d));
  }

  function setDetectionState(kind, label, detail) {
    const styles = {
      idle: 'border-slate-700 bg-slate-950/60',
      normal: 'border-emerald-400/20 bg-emerald-400/5',
      warning: 'border-amber-400/30 bg-amber-400/10',
      alert: 'border-rose-400/30 bg-rose-400/10'
    };
    detectionPanel.className = `mt-5 rounded-xl border p-4 ${styles[kind]}`;
    detectionLabel.className = `text-xs font-semibold uppercase tracking-wider ${kind === 'alert' ? 'text-rose-300' : kind === 'warning' ? 'text-amber-300' : kind === 'normal' ? 'text-emerald-300' : 'text-slate-300'}`;
    detectionLabel.textContent = label;
    detectionDetail.textContent = detail;
  }

  function drawEyes(points) {
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (!width || !height) return;
    const scale = Math.max(canvas.clientWidth / width, canvas.clientHeight / height);
    const drawWidth = width * scale;
    const drawHeight = height * scale;
    const offsetX = (canvas.clientWidth - drawWidth) / 2;
    const offsetY = (canvas.clientHeight - drawHeight) / 2;
    canvas.width = canvas.clientWidth * devicePixelRatio;
    canvas.height = canvas.clientHeight * devicePixelRatio;
    context.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
    context.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
    context.strokeStyle = '#22d3ee';
    context.lineWidth = 2;
    for (const indices of eyeIndices) {
      context.beginPath();
      indices.forEach((index, position) => {
        const point = points[index];
        const x = point.x * width * scale + offsetX;
        const y = point.y * height * scale + offsetY;
        if (position === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
      });
      context.closePath();
      context.stroke();
    }
  }

  function processFrame() {
    if (!stream || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      animationFrame = requestAnimationFrame(processFrame);
      return;
    }
    if (!landmarker) {
      faceValue.textContent = detectorError ? 'Model gagal' : 'Menyiapkan model';
      faceValue.className = 'text-amber-300';
      earValue.textContent = 'Tidak tersedia';
      earValue.className = 'text-slate-400';
      closedDuration.textContent = 'Tidak tersedia';
      setDetectionState('warning', 'Model landmark tidak tersedia', 'Kamera tetap aktif, tetapi analisis wajah/EAR tidak berjalan. Periksa koneksi CDN dan muat ulang halaman.');
      animationFrame = requestAnimationFrame(processFrame);
      return;
    }
    if (video.currentTime !== lastVideoTime) {
      const result = landmarker.detectForVideo(video, performance.now());
      lastVideoTime = video.currentTime;
      if (!result.faceLandmarks.length) {
        stopAlarmSound();
        context.clearRect(0, 0, canvas.width, canvas.height);
        faceValue.textContent = 'Tidak terdeteksi';
        faceValue.className = 'text-amber-300';
        earValue.textContent = '—';
        closedSince = null;
        warningActive = false;
        closedDuration.textContent = '0,0 dtk';
        setDetectionState('warning', 'Wajah tidak terdeteksi', 'Posisikan wajah di depan kamera dengan pencahayaan cukup.');
      } else {
        const points = result.faceLandmarks[0];
        const ears = eyeIndices.map((indices) => eyeAspectRatio(points, indices));
        const ear = ears.reduce((sum, value) => sum + value, 0) / ears.length;
        const now = performance.now();
        drawEyes(points);
        faceValue.textContent = 'Terdeteksi';
        faceValue.className = 'text-emerald-300';
        earValue.textContent = ear.toFixed(3);
        earValue.className = ear < closedThreshold ? 'text-amber-300' : 'text-emerald-300';
        if (ear < closedThreshold) {
          if (closedSince === null) closedSince = now;
          const duration = (now - closedSince) / 1000;
          closedDuration.textContent = `${duration.toFixed(1)} dtk`;
          if (duration >= warningDuration) {
            setDetectionState('alert', 'Mata tertutup lama (Microsleep)', 'Peringatan! Mata terpejam melewati batas 1.5 detik. Segera beristirahat!');
            startAlarmSound();
            if (!warningActive && now - lastWarning > warningCooldown) {
              warningCount += 1;
              eventCount.textContent = String(warningCount);
              lastWarning = now;
              if ('Notification' in window && Notification.permission === 'granted') new Notification('Indikator mata tertutup lama', { body: 'Prototipe mendeteksi mata tertutup berkelanjutan. Beristirahatlah.' });
            }
            warningActive = true;
          } else {
            setDetectionState('warning', 'Mata tampak tertutup', `Memantau durasi; peringatan prototipe setelah ${warningDuration.toFixed(1)} detik.`);
          }
        } else {
          stopAlarmSound();
          closedSince = null;
          warningActive = false;
          closedDuration.textContent = '0,0 dtk';
          setDetectionState('normal', 'Wajah terdeteksi', 'Tidak ada penutupan mata berkelanjutan saat ini.');
        }
      }
    }
    animationFrame = requestAnimationFrame(processFrame);
  }

  async function createLandmarker() {
    if (!visionLibrary) {
      visionLibrary = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs');
    }
    const fileset = await visionLibrary.FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm');
    return visionLibrary.FaceLandmarker.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
        delegate: 'GPU'
      },
      runningMode: 'VIDEO',
      numFaces: 1,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false
    });
  }

  function formatCameraError(error) {
    const descriptions = {
      NotAllowedError: 'Izin kamera ditolak. Izinkan akses kamera dari pengaturan situs/browser.',
      MediaDevicesUnavailableError: 'Akses kamera memerlukan localhost atau HTTPS.',
      NotFoundError: 'Kamera tidak ditemukan pada perangkat ini.',
      NotReadableError: 'Kamera sedang digunakan aplikasi lain atau tidak dapat dibuka.',
      OverconstrainedError: 'Kamera tidak mendukung konfigurasi yang diminta. Coba perangkat kamera lain.',
      SecurityError: 'Akses kamera diblokir browser. Gunakan localhost atau HTTPS.'
    };
    return descriptions[error.name] || `Kamera gagal dibuka: ${error.message || error.name}`;
  }

  function getCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const error = new Error('Akses kamera memerlukan localhost atau HTTPS.');
      error.name = 'MediaDevicesUnavailableError';
      throw error;
    }
    return navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false
    });
  }

  function updateClock() {
    document.getElementById('clock').textContent = new Intl.DateTimeFormat('id-ID', {
      timeZone: 'Asia/Jakarta', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false
    }).format(new Date()) + ' WIB';
  }

  function setCameraState(active, label) {
    const badge = `<span class="h-2 w-2 rounded-full ${active ? 'bg-emerald-400' : 'bg-slate-500'}"></span>${label}`;
    const badgeClass = `inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs ${active ? 'border-emerald-400/20 bg-emerald-400/5 text-emerald-300' : 'border-slate-700 bg-slate-900 text-slate-300'}`;
    status.innerHTML = badge;
    status.className = badgeClass;
    if (mobileStatus) {
      mobileStatus.innerHTML = badge;
      mobileStatus.className = badgeClass;
    }
    previewDot.className = `mr-2 inline-block h-2 w-2 rounded-full ${active ? 'bg-emerald-400' : 'bg-slate-500'}`;
    previewLabel.textContent = active ? 'Kamera aktif' : 'Menunggu kamera';
    video.classList.toggle('camera-active', active);
    placeholder.classList.toggle('hidden', active);
    startButton.disabled = active;
    stopButton.disabled = !active;
  }

  startButton.addEventListener('click', async () => {
    initAudio();
    startButton.disabled = true;
    message.textContent = 'Meminta izin kamera…';
    console.log('[camera] Meminta akses kamera');
    try {
      stream = await getCamera();
      video.srcObject = stream;
      await video.play();
      setCameraState(true, 'Kamera aktif');
      faceValue.textContent = 'Menganalisis';
      earValue.textContent = 'Menghitung…';
      closedDuration.textContent = '0,0 dtk';
      setDetectionState('idle', 'Kamera aktif', 'Memulai analisis wajah lokal.');
      message.textContent = 'Kamera aktif. Video diproses di perangkat dan tidak direkam.';
      animationFrame = requestAnimationFrame(processFrame);
      console.log('[camera] Kamera aktif', stream.getVideoTracks().map((track) => track.label));

      try {
        landmarker = await createLandmarker();
        detectorError = null;
        setDetectionState('idle', 'Menganalisis', 'Kamera aktif; menunggu wajah terlihat.');
        message.textContent = 'Video diproses di perangkat. Ambang EAR masih perlu dikalibrasi.';
        console.log('[camera] Face Landmarker berhasil dimuat');
      } catch (error) {
        detectorError = error;
        console.error('[camera] Face Landmarker gagal dimuat', error);
        setDetectionState('warning', 'Model landmark tidak tersedia', 'Kamera tetap menyala, tetapi analisis wajah/EAR tidak berjalan. Periksa koneksi CDN lalu muat ulang halaman.');
        message.textContent = `Kamera aktif, tetapi model landmark gagal dimuat: ${error.message || error.name}`;
        faceValue.textContent = 'Model gagal';
      earValue.textContent = detectorError ? 'Tidak tersedia' : 'Memuat…';
        closedDuration.textContent = 'Tidak tersedia';
      }
    } catch (error) {
      console.error('[camera] Gagal membuka kamera', error);
      startButton.disabled = false;
      if (stream) stream.getTracks().forEach((track) => track.stop());
      stream = null;
      video.srcObject = null;
      setCameraState(false, 'Kamera mati');
      message.textContent = error.name === 'MediaDevicesUnavailableError'
        ? error.message
        : formatCameraError(error);
      setDetectionState('warning', 'Kamera tidak aktif', message.textContent);
    }
  });

  stopButton.addEventListener('click', () => {
    stopAlarmSound();
    cancelAnimationFrame(animationFrame);
    if (stream) stream.getTracks().forEach((track) => track.stop());
    if (landmarker) landmarker.close();
    stream = null;
    landmarker = null;
    video.srcObject = null;
      context.clearRect(0, 0, canvas.width, canvas.height);
      faceValue.textContent = '—';
      earValue.textContent = '—';
      closedDuration.textContent = '0,0 dtk';
      if (landmarker) landmarker.close();
      landmarker = null;
      detectorError = null;
      closedSince = null;
      warningActive = false;
      warningCount = 0;
      eventCount.textContent = '0';
      setDetectionState('idle', 'Menunggu kamera', 'Analisis EAR berjalan lokal di browser. Ini hanya indikator prototipe, bukan diagnosis.');
    setCameraState(false, 'Kamera mati');
    message.textContent = 'Kamera dimatikan. Tidak ada video yang direkam atau diunggah.';
  });

  window.addEventListener('pagehide', () => {
    stopAlarmSound();
    cancelAnimationFrame(animationFrame);
    if (stream) stream.getTracks().forEach((track) => track.stop());
    if (landmarker) landmarker.close();
  });

  updateClock();
  setInterval(updateClock, 1000);
});
