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
  const marValue = document.getElementById('marValue');
  const closedDuration = document.getElementById('closedDuration');
  const yawnDuration = document.getElementById('yawnDuration');
  const setText = (element, value) => {
    if (element) element.textContent = value;
  };
  const eventCount = document.getElementById('eventCount');
  const eyeIndices = [[33, 160, 158, 133, 153, 144], [362, 385, 387, 263, 373, 380]];
  const mouthIndices = { upper: 13, lower: 14, left: 78, right: 308 };
  let stream = null;
  let landmarker = null;
  let visionLibrary = null;
  let detectorError = null;
  let animationFrame = 0;
  let lastVideoTime = -1;
  let closedSince = null;
  let yawnSince = null;
  let warningCount = 0;
  let warningActive = false;
  let yawnWarningActive = false;
  let lastWarning = 0;
  let lastYawnWarning = 0;
  let lastDetectionTime = 0;
  const closedThreshold = 0.18;
  const yawnThreshold = 0.32;
  const warningDuration = 1.5;
  const yawnDurationLimit = 1.5;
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

  function mouthAspectRatio(points) {
    const upper = points[mouthIndices.upper];
    const lower = points[mouthIndices.lower];
    const left = points[mouthIndices.left];
    const right = points[mouthIndices.right];
    return distance(upper, lower) / Math.max(distance(left, right), 1e-6);
  }

  function publishEvent(type, duration, score) {
    const event = { type, duration: Number(duration.toFixed(2)), score: Number(score.toFixed(3)), timestamp: new Date().toISOString() };
    try {
      const events = JSON.parse(localStorage.getItem('microsleepEvents') || '[]');
      events.unshift(event);
      localStorage.setItem('microsleepEvents', JSON.stringify(events.slice(0, 100)));
      window.dispatchEvent(new CustomEvent('microsleep:event', { detail: event }));
    } catch (error) {
      console.warn('Gagal menyimpan event lokal', error);
    }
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

  function drawLandmarks(points) {
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (!width || !height || !canvas.clientWidth || !canvas.clientHeight) return;
    const scale = Math.max(canvas.clientWidth / width, canvas.clientHeight / height);
    const drawWidth = width * scale;
    const drawHeight = height * scale;
    const offsetX = (canvas.clientWidth - drawWidth) / 2;
    const offsetY = (canvas.clientHeight - drawHeight) / 2;
    canvas.width = canvas.clientWidth * devicePixelRatio;
    canvas.height = canvas.clientHeight * devicePixelRatio;
    context.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
    context.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
    context.lineWidth = 2;

    function trace(indices, color, close = true) {
      context.beginPath();
      indices.forEach((index, position) => {
        const point = points[index];
        const x = point.x * width * scale + offsetX;
        const y = point.y * height * scale + offsetY;
        if (position === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
      });
      if (close) context.closePath();
      context.strokeStyle = color;
      context.stroke();
    }

    eyeIndices.forEach((indices) => trace(indices, '#22d3ee'));
    trace([78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308], '#f472b6', false);
    trace([78, 14, 308], '#f472b6', false);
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
      marValue.textContent = 'Tidak tersedia';
      marValue.className = 'text-slate-400';
      closedDuration.textContent = 'Tidak tersedia';
      yawnDuration.textContent = 'Tidak tersedia';
      setDetectionState('warning', 'Model landmark tidak tersedia', 'Kamera tetap aktif, tetapi analisis wajah/EAR tidak berjalan. Periksa koneksi CDN dan muat ulang halaman.');
      animationFrame = requestAnimationFrame(processFrame);
      return;
    }
    if (video.currentTime !== lastVideoTime) {
      const now = performance.now();
      const result = landmarker.detectForVideo(video, now);
      lastDetectionTime = now;
      lastVideoTime = video.currentTime;
      if (!result.faceLandmarks.length) {
        lastDetectionTime = 0;
        stopAlarmSound();
        context.clearRect(0, 0, canvas.width, canvas.height);
        faceValue.textContent = 'Tidak terdeteksi';
        faceValue.className = 'text-amber-300';
        earValue.textContent = '—';
        closedSince = null;
        yawnSince = null;
        warningActive = false;
        yawnWarningActive = false;
        closedDuration.textContent = '0,0 dtk';
        yawnDuration.textContent = '0,0 dtk';
        setDetectionState('warning', 'Wajah tidak terdeteksi', 'Posisikan wajah di depan kamera dengan pencahayaan cukup.');
      } else {
        const points = result.faceLandmarks[0];
        const ears = eyeIndices.map((indices) => eyeAspectRatio(points, indices));
        const ear = ears.reduce((sum, value) => sum + value, 0) / ears.length;
        const mar = mouthAspectRatio(points);
        drawLandmarks(points);
        faceValue.textContent = 'Terdeteksi';
        faceValue.className = 'text-emerald-300';
        earValue.textContent = ear.toFixed(3);
        earValue.className = ear < closedThreshold ? 'text-amber-300' : 'text-emerald-300';
        marValue.textContent = mar.toFixed(3);
        marValue.className = mar >= yawnThreshold ? 'text-amber-300' : 'text-emerald-300';
        if (mar >= yawnThreshold) {
          yawnSince ??= now;
        } else {
          yawnSince = null;
          yawnWarningActive = false;
          yawnDuration.textContent = '0,0 dtk';
        }
        if (yawnSince !== null) {
          const duration = (now - yawnSince) / 1000;
          yawnDuration.textContent = `${duration.toFixed(1)} dtk`;
          if (duration >= yawnDurationLimit && !yawnWarningActive && now - lastYawnWarning > warningCooldown) {
            warningCount += 1;
            eventCount.textContent = String(warningCount);
            lastYawnWarning = now;
            yawnWarningActive = true;
            publishEvent('yawn', duration, mar);
            setDetectionState('warning', 'Indikasi menguap', `MAR ${mar.toFixed(2)} melewati ambang ${yawnThreshold.toFixed(2)} selama ${duration.toFixed(1)} detik. Heuristik prototipe; bicara dapat memicu false positive.`);
            if ('Notification' in window && Notification.permission === 'granted') new Notification('Indikasi mulut terbuka lama', { body: 'Prototipe mendeteksi mulut terbuka berkelanjutan.' });
          }
        }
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
              publishEvent('eyes_closed', duration, ear);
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
          if (!yawnWarningActive) setDetectionState('normal', 'Wajah terdeteksi', 'EAR dan MAR dihitung dari landmark. Nilai mulut dapat naik saat bicara atau tertawa.');
        }
      }
    }
    animationFrame = requestAnimationFrame(processFrame);
  }

  async function createLandmarker() {
    if (!visionLibrary) {
      message.textContent = 'Mengunduh library analisis wajah dari CDN…';
      visionLibrary = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs');
    }
    message.textContent = 'Menyiapkan runtime WASM dan mengunduh model wajah (pertama kali bisa perlu beberapa detik)…';
    const fileset = await visionLibrary.FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm');
    const options = {
      runningMode: 'VIDEO',
      numFaces: 1,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false,
      baseOptions: {
        modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
        delegate: 'GPU'
      }
    };
    try {
      message.textContent = 'Memuat model wajah dengan GPU…';
      return await visionLibrary.FaceLandmarker.createFromOptions(fileset, options);
    } catch (gpuError) {
      console.warn('[camera] GPU tidak tersedia, mencoba CPU', gpuError);
      options.baseOptions.delegate = 'CPU';
      message.textContent = 'GPU tidak tersedia; mencoba memuat model dengan CPU…';
      return visionLibrary.FaceLandmarker.createFromOptions(fileset, options);
    }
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
    if (status) {
      status.innerHTML = badge;
      status.className = badgeClass;
    }
    localStorage.setItem('microsleepCameraActive', String(active));
    window.dispatchEvent(new CustomEvent('microsleep:camera-state'));
    if (mobileStatus) {
      mobileStatus.innerHTML = badge;
      mobileStatus.className = badgeClass;
    }
    if (previewDot) previewDot.className = `mr-2 inline-block h-2 w-2 rounded-full ${active ? 'bg-emerald-400' : 'bg-slate-500'}`;
    setText(previewLabel, active ? 'Kamera aktif' : 'Menunggu kamera');
    if (video) video.classList.toggle('camera-active', active);
    if (placeholder) placeholder.classList.toggle('hidden', active);
    if (startButton) startButton.disabled = active;
    if (stopButton) stopButton.disabled = !active;
  }

  startButton.addEventListener('click', async () => {
    initAudio();
      if (startButton) startButton.disabled = true;
      setText(message, 'Meminta izin kamera…');
    console.log('[camera] Meminta akses kamera');
    try {
      stream = await getCamera();
      video.srcObject = stream;
      await video.play();
      setCameraState(true, 'Kamera aktif');
      faceValue.textContent = 'Menganalisis';
      setText(earValue, 'Menghitung…');
      setText(marValue, 'Menyiapkan…');
      setText(closedDuration, '0,0 dtk');
      setText(yawnDuration, '0,0 dtk');
      setDetectionState('idle', 'Kamera aktif', 'Memulai analisis wajah lokal.');
      message.textContent = 'Kamera aktif. Video diproses di perangkat dan tidak direkam.';
      animationFrame = requestAnimationFrame(processFrame);
      console.log('[camera] Kamera aktif', stream.getVideoTracks().map((track) => track.label));

      try {
        const timeout = new Promise((_, reject) => {
          window.setTimeout(() => reject(new Error('Waktu pemuatan model habis. Periksa koneksi internet/CDN, lalu muat ulang halaman.')), 45000);
        });
        landmarker = await Promise.race([createLandmarker(), timeout]);
        detectorError = null;
        faceValue.textContent = 'Mencari wajah';
        earValue.textContent = '—';
        marValue.textContent = '—';
        setDetectionState('idle', 'Model siap', 'Mencari wajah di video kamera…');
        message.textContent = 'Video diproses lokal. Deteksi menguap memakai MAR landmark dan dapat keliru saat bicara.';
        console.log('[camera] Face Landmarker berhasil dimuat');
      } catch (error) {
        detectorError = error;
        console.error('[camera] Face Landmarker gagal dimuat', error);
        setDetectionState('warning', 'Model landmark gagal dimuat', 'Analisis tidak berjalan. Periksa internet, CDN dan Console browser. Jika baru mengubah kode, muat ulang paksa dengan Ctrl+F5.');
        message.textContent = `Kamera aktif, tetapi model landmark gagal dimuat: ${error.message || error.name}`;
        faceValue.textContent = 'Model gagal';
        earValue.textContent = 'Tidak tersedia';
        marValue.textContent = 'Tidak tersedia';
        closedDuration.textContent = 'Tidak tersedia';
        yawnDuration.textContent = 'Tidak tersedia';
      }
    } catch (error) {
      console.error('[camera] Gagal membuka kamera', error);
      if (startButton) startButton.disabled = false;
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
      marValue.textContent = '—';
      closedDuration.textContent = '0,0 dtk';
      yawnDuration.textContent = '0,0 dtk';
      landmarker = null;
      detectorError = null;
      closedSince = null;
      yawnSince = null;
      warningActive = false;
      yawnWarningActive = false;
      lastDetectionTime = 0;
      warningCount = 0;
      eventCount.textContent = '0';
      setDetectionState('idle', 'Menunggu kamera', 'Analisis EAR dan MAR berjalan lokal di browser. Ini indikator prototipe, bukan diagnosis.');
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
