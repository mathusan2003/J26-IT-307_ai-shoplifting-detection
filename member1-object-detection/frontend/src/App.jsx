
import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity, ArrowUpRight, BarChart3, Camera, CheckCircle2,
  ChevronDown, CircleHelp, Download, FileVideo, Gauge,
  Image as ImageIcon, Layers3, LoaderCircle, ScanSearch,
  Settings2, ShieldCheck, UploadCloud, Video, X
} from 'lucide-react'

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

function MetricCard({ icon: Icon, label, value, hint }) {
  return (
    <article className="metric-card">
      <div className="metric-top">
        <span>{label}</span>
        <span className="metric-icon"><Icon size={17} /></span>
      </div>
      <div className="metric-value">{value}</div>
      <div className="metric-hint">{hint}</div>
    </article>
  )
}

export default function App() {
  const [models, setModels] = useState([])
  const [modelKey, setModelKey] = useState('sku110k')
  const [confidence, setConfidence] = useState(0.5)
  const [file, setFile] = useState(null)
  const [mode, setMode] = useState('video')
  const [dragging, setDragging] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [tab, setTab] = useState('overview')
  const [cameraOn, setCameraOn] = useState(false)
  const [cameraBusy, setCameraBusy] = useState(false)
  const [cameraResult, setCameraResult] = useState(null)

  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const overlayRef = useRef(null)
  const webcamSessionRef = useRef(null)
  const webcamRequestRef = useRef(null)
  const streamRef = useRef(null)
  const cameraConfigRef = useRef({ modelKey, confidence })
  cameraConfigRef.current = { modelKey, confidence }

  useEffect(() => {
    fetch(`${API}/api/models`)
      .then(response => {
        if (!response.ok) throw new Error(`Backend error: ${response.status}`)
        return response.json()
      })
      .then(data => {
        const available = data.models || []
        setModels(available)

        if (available.length) {
          setModelKey(
            available.find(model => model.key === 'sku110k')?.key ||
            available[0].key
          )
        }
        setError('')
      })
      .catch(err => {
        console.error('Model loading failed:', err)
        setError(`Could not connect to backend: ${err.message}`)
      })
  }, [])

  const activeModel = useMemo(
    () => models.find(model => model.key === modelKey),
    [models, modelKey]
  )

  function chooseFile(selectedFile) {
    if (!selectedFile) return

    const isImage = /\.(jpg|jpeg|png|webp|bmp)$/i.test(selectedFile.name)
    const isVideo = /\.(mp4|avi|mov|mkv|webm)$/i.test(selectedFile.name)

    if (mode === 'image' && !isImage) {
      setError('Choose a JPG, JPEG, PNG, WEBP or BMP image.')
      return
    }

    if (mode === 'video' && !isVideo) {
      setError('Choose an MP4, AVI, MOV, MKV or WebM video.')
      return
    }

    setFile(selectedFile)
    setResult(null)
    setCameraResult(null)
    setError('')
  }

  function changeMode(nextMode) {
    if (cameraOn) stopWebcam()
    setMode(nextMode)
    setFile(null)
    setResult(null)
    setCameraResult(null)
    setError('')
  }

  async function runDetection() {
    if (!file) {
      setError(`Upload a ${mode} first.`)
      return
    }

    setBusy(true)
    setError('')
    setResult(null)

    try {
      const form = new FormData()
      form.append('file', file)
      form.append('model_key', modelKey)
      form.append('confidence', String(confidence))

      const endpoint = mode === 'image'
        ? '/api/detect/image'
        : '/api/detect/video'

      const response = await fetch(`${API}${endpoint}`, {
        method: 'POST',
        body: form
      })

      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Detection failed')

      setResult({ ...data, type: mode })
      setTab('results')
    } catch (err) {
      setError(err.message || 'Could not process the file.')
    } finally {
      setBusy(false)
    }
  }

  async function startWebcam() {
    setError('')

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Camera access is unavailable. Use localhost or HTTPS.')
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
        audio: false
      })

      streamRef.current = stream

      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }

      webcamSessionRef.current = window.crypto?.randomUUID?.() ||
        `webcam-${Date.now()}-${Math.random().toString(36).slice(2)}`
      setCameraResult(null)
      drawWebcamOverlay([])
      setCameraOn(true)
    } catch (err) {
      const messages = {
        NotAllowedError: 'Camera permission denied. Allow camera access in your browser settings.',
        NotFoundError: 'No camera was found. Connect a camera and try again.',
        NotReadableError: 'The camera is busy or unavailable to this browser.',
        OverconstrainedError: 'The camera cannot meet the requested video settings.',
        SecurityError: 'Camera access requires localhost or a secure HTTPS page.'
      }
      setError(messages[err.name] || `Could not start webcam: ${err.message}`)
      streamRef.current?.getTracks().forEach(track => track.stop())
      streamRef.current = null
      if (videoRef.current) videoRef.current.srcObject = null
    }
  }

  function stopWebcam() {
    const sessionId = webcamSessionRef.current
    webcamSessionRef.current = null
    webcamRequestRef.current?.abort()
    webcamRequestRef.current = null
    setCameraOn(false)
    setCameraBusy(false)
    drawWebcamOverlay([])

    if (sessionId) {
      const form = new FormData()
      form.append('session_id', sessionId)
      fetch(`${API}/api/detect/webcam/stop`, { method: 'POST', body: form })
        .catch(err => console.warn('Could not release webcam tracker:', err))
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop())
      streamRef.current = null
    }

    if (videoRef.current) videoRef.current.srcObject = null
  }

  function drawWebcamOverlay(detections) {
    const video = videoRef.current
    const canvas = overlayRef.current
    if (!canvas || !video) return

    const width = video.videoWidth || canvas.width
    const height = video.videoHeight || canvas.height
    if (!width || !height) return
    canvas.width = width
    canvas.height = height
    const context = canvas.getContext('2d')
    if (!context) return
    context.clearRect(0, 0, width, height)

    for (const detection of detections || []) {
      const [x1, y1, x2, y2] = detection.bbox
      context.strokeStyle = '#37dca0'
      context.lineWidth = Math.max(2, width / 600)
      context.strokeRect(x1, y1, x2 - x1, y2 - y1)

      if (detection.track_id == null) continue
      const label = `ID ${detection.track_id}`
      const fontSize = Math.max(14, width / 65)
      context.font = `600 ${fontSize}px sans-serif`
      const labelWidth = context.measureText(label).width
      const labelHeight = fontSize + 8
      if (x2 - x1 < labelWidth + 12 || y2 - y1 < labelHeight) continue
      const labelX = x1 + 2
      const labelY = y1 + labelHeight
      context.fillStyle = '#14231f'
      context.fillRect(labelX, labelY - labelHeight, labelWidth + 10, labelHeight)
      context.fillStyle = '#ffffff'
      context.fillText(label, labelX + 5, labelY - 5)
    }
  }

  useEffect(() => {
    if (!cameraOn) return

    let cancelled = false
    const controller = new AbortController()
    webcamRequestRef.current = controller

    const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))

    async function detectFrames() {
      let waitingSince = Date.now()
      while (!cancelled) {
        try {
          const video = videoRef.current
          const canvas = canvasRef.current
          const stream = streamRef.current

          if (stream?.getVideoTracks().some(track => track.readyState === 'ended')) {
            setError('The camera stream ended. Check the device connection and restart webcam detection.')
            stopWebcam()
            break
          }
          if (video?.error) throw new Error('The browser could not read the camera stream')

          if (
            !video ||
            !canvas ||
            video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
            video.videoWidth === 0
          ) {
            if (Date.now() - waitingSince > 10000) {
              setError('The camera connected but did not provide readable frames. Restart webcam detection or check the device.')
              stopWebcam()
              break
            }
            await sleep(150)
            continue
          }

          waitingSince = Date.now()
          canvas.width = video.videoWidth
          canvas.height = video.videoHeight

          const context = canvas.getContext('2d')
          if (!context) throw new Error('Canvas is unavailable')
          context.drawImage(video, 0, 0, canvas.width, canvas.height)

          const blob = await new Promise(resolve =>
            canvas.toBlob(resolve, 'image/jpeg', 0.9)
          )

          if (cancelled) break
          if (!blob) throw new Error('Could not capture webcam frame')

          const form = new FormData()
          form.append('file', blob, 'webcam-frame.jpg')
          form.append('model_key', cameraConfigRef.current.modelKey)
          form.append('confidence', String(cameraConfigRef.current.confidence))
          form.append('session_id', webcamSessionRef.current || '')

          setCameraBusy(true)
          const response = await fetch(`${API}/api/detect/webcam`, {
            method: 'POST',
            body: form,
            signal: controller.signal
          })

          let data
          try {
            data = await response.json()
          } catch {
            throw new Error(`Backend returned an unreadable response (${response.status})`)
          }
          if (!response.ok) {
            throw new Error(data.detail || `Server error: ${response.status}`)
          }
          if (cancelled) break

          drawWebcamOverlay(data.detections || [])
          setCameraResult(data)
          setError('')
        } catch (err) {
          if (err.name === 'AbortError') break
          if (!cancelled) {
            console.error('Webcam detection error:', err)
            drawWebcamOverlay([])
            setError(`Webcam detection failed: ${err.message}. Retrying…`)
          }
          await sleep(1000)
        } finally {
          if (!cancelled) setCameraBusy(false)
        }

        // Sequential frame uploads preserve order for persistent ByteTrack IDs.
        await sleep(200)
      }
    }

    detectFrames()

    return () => {
      cancelled = true
      controller.abort()
      if (webcamRequestRef.current === controller) webcamRequestRef.current = null
    }
  }, [cameraOn])


  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach(track => track.stop())
      if (webcamSessionRef.current) {
        navigator.sendBeacon?.(
          `${API}/api/detect/webcam/stop`,
          new URLSearchParams({ session_id: webcamSessionRef.current })
        )
      }
    }
  }, [])

  function downloadLog() {
    if (!result?.events?.length) return

    const columns = [
      'frame', 'timestamp_seconds', 'detections',
      'average_confidence', 'processing_fps'
    ]

    const csv = [
      columns.join(','),
      ...result.events.map(row =>
        columns.map(key => JSON.stringify(row[key] ?? '')).join(',')
      )
    ].join('\n')

    const url = URL.createObjectURL(
      new Blob([csv], { type: 'text/csv' })
    )

    const link = document.createElement('a')
    link.href = url
    link.download = 'detection-event-log.csv'
    link.click()
    URL.revokeObjectURL(url)
  }

  const totalDetections = result?.total_detections
    ?? cameraResult?.total_detections

  const averageConfidence = result?.average_confidence
    ?? cameraResult?.average_confidence

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><ScanSearch size={23} /></div>
          <div>
            <strong>Retail<span>Vision</span></strong>
            <small>AI DETECTION SUITE</small>
          </div>
        </div>

        <div className="workspace-label">WORKSPACE</div>

        <button
          className={`nav-item ${tab === 'overview' ? 'active' : ''}`}
          onClick={() => setTab('overview')}
        >
          <BarChart3 size={18} /> Overview
        </button>

        <button
          className={`nav-item ${tab === 'results' ? 'active' : ''}`}
          onClick={() => setTab('results')}
        >
          <Layers3 size={18} /> Detection results
        </button>

        <div className="sidebar-bottom">
          <div className="status-line">
            <span className={`status-dot ${models.length ? 'online' : ''}`} />
            <div>
              <b>{models.length ? 'API connected' : 'Waiting for API'}</b>
              <small>Local inference server</small>
            </div>
          </div>
          <div className="sidebar-foot">
            Component 1 · Object Detection<br />
            Research prototype
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            Workspace <span>/</span>
            <b>{tab === 'overview' ? 'Overview' : 'Detection results'}</b>
          </div>
          <div className="topbar-right">
            <span className="env-pill">
              <span className="status-dot online" /> LOCAL ENVIRONMENT
            </span>
            <div className="avatar">PV</div>
          </div>
        </header>

        <section className="page-heading">
          <div>
            <div className="eyebrow">
              <span className="eyebrow-line" /> COMPUTER VISION / RETAIL
            </div>
            <h1>AI Retail Detection</h1>
            <p>Upload images, analyze video, or use your webcam to detect objects.</p>
          </div>
          <div className="heading-badge">
            <Activity size={16} /> <span>Inference workspace</span>
          </div>
        </section>

        {error && (
          <div className="alert">
            <CircleHelp size={18} />
            <span>{error}</span>
            <button onClick={() => setError('')} aria-label="Dismiss">
              <X size={16} />
            </button>
          </div>
        )}

        <section className="metrics-grid">
          <MetricCard
            icon={ScanSearch}
            label="Detected objects"
            value={totalDetections != null ? totalDetections.toLocaleString() : '—'}
            hint={result?.type === 'video' ? 'Unique tracked objects' : 'Objects in the latest result'}
          />
          <MetricCard
            icon={ShieldCheck}
            label="Average confidence"
            value={averageConfidence != null ? `${(averageConfidence * 100).toFixed(1)}%` : '—'}
            hint="Mean confidence of returned boxes"
          />
          <MetricCard
            icon={Gauge}
            label="Processing speed"
            value={result?.type === 'video' ? `${result.processing_fps.toFixed(2)} FPS` : cameraBusy ? 'Running' : '—'}
            hint="Local model inference"
          />
          <MetricCard
            icon={FileVideo}
            label="Frames processed"
            value={result?.type === 'video' ? result.frames_processed.toLocaleString() : mode === 'image' ? (result?.type === 'image' ? '1' : '—') : '—'}
            hint={result?.type === 'video' ? `${result.duration_seconds.toFixed(1)} sec video duration` : 'Image or webcam mode'}
          />
        </section>

        <div className="content-grid">
          <section className="panel detect-panel">
            <div className="panel-header">
              <div>
                <h2>Detection workspace</h2>
                <p>Select a mode and configure the model.</p>
              </div>
              <span className="panel-icon"><ScanSearch size={19} /></span>
            </div>

            <div className="mode-tabs">
              <button className={mode === 'image' ? 'mode-active' : ''} onClick={() => changeMode('image')}>
                <ImageIcon size={16} /> Image
              </button>
              <button className={mode === 'video' ? 'mode-active' : ''} onClick={() => changeMode('video')}>
                <Video size={16} /> Video
              </button>
              <button className={mode === 'webcam' ? 'mode-active' : ''} onClick={() => changeMode('webcam')}>
                <Camera size={16} /> Webcam
              </button>
            </div>

            <div className="field-label">MODEL CHECKPOINT</div>
            <div className="select-wrap">
              <select
                value={modelKey}
                onChange={e => setModelKey(e.target.value)}
                disabled={!models.length || busy || cameraOn}
              >
                {models.length
                  ? models.map(model => (
                    <option key={model.key} value={model.key}>{model.label}</option>
                  ))
                  : <option>Waiting for backend…</option>}
              </select>
              <ChevronDown size={17} />
            </div>

            {activeModel && (
              <div className="model-note">
                <span className="model-dot" />
                <div>
                  <b>{activeModel.label}</b>
                  <small>{activeModel.description}</small>
                </div>
                <span className="class-tag">{activeModel.class_name}</span>
              </div>
            )}

            <div className="field-label confidence-label">
              CONFIDENCE THRESHOLD <strong>{confidence.toFixed(2)}</strong>
            </div>
            <input
              className="confidence-slider"
              type="range"
              min="0.1"
              max="0.9"
              step="0.05"
              value={confidence}
              onChange={e => setConfidence(Number(e.target.value))}
              disabled={busy}
            />
            <div className="range-labels">
              <span>More detections · 0.10</span>
              <span>Fewer detections · 0.90</span>
            </div>

            {mode !== 'webcam' ? (
              <>
                <div
                  className={`upload-zone ${dragging ? 'dragging' : ''} ${file ? 'has-file' : ''}`}
                  onDragOver={e => { e.preventDefault(); setDragging(true) }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={e => {
                    e.preventDefault()
                    setDragging(false)
                    chooseFile(e.dataTransfer.files?.[0])
                  }}
                >
                  <input
                    id="media-file"
                    type="file"
                    accept={mode === 'image'
                      ? 'image/jpeg,image/png,image/webp,image/bmp'
                      : 'video/mp4,video/avi,video/quicktime,video/x-matroska,video/webm'}
                    onChange={e => chooseFile(e.target.files?.[0])}
                  />
                  <label htmlFor="media-file" className="upload-content">
                    <div className="upload-icon">
                      {mode === 'image' ? <ImageIcon size={24} /> : <UploadCloud size={24} />}
                    </div>
                    <b>{file ? file.name : `Drop ${mode} here or browse files`}</b>
                    <span>
                      {file
                        ? `${(file.size / (1024 * 1024)).toFixed(1)} MB · Click to change`
                        : mode === 'image'
                          ? 'JPG, JPEG, PNG, WEBP or BMP'
                          : 'MP4, AVI, MOV, MKV or WebM'}
                    </span>
                  </label>
                  {file && (
                    <button
                      className="remove-file"
                      onClick={e => {
                        e.preventDefault()
                        setFile(null)
                        setResult(null)
                      }}
                      aria-label="Remove file"
                    >
                      <X size={15} />
                    </button>
                  )}
                </div>

                <button
                  className="primary-button"
                  onClick={runDetection}
                  disabled={busy || !file || !models.length}
                >
                  {busy
                    ? <><LoaderCircle className="spin" size={18} /> Processing {mode}…</>
                    : <><ScanSearch size={18} /> Run object detection <ArrowUpRight size={17} /></>}
                </button>
              </>
            ) : (
              <div className="webcam-controls">
                <div className="webcam-preview">
                  <video ref={videoRef} autoPlay muted playsInline />
                  <canvas ref={overlayRef} className="webcam-overlay" aria-hidden="true" />
                  {!cameraOn && (
                    <div className="webcam-placeholder">
                      <Camera size={30} />
                      <span>Camera preview will appear here</span>
                    </div>
                  )}
                </div>
                <canvas ref={canvasRef} hidden />
                {!cameraOn ? (
                  <button className="primary-button" onClick={startWebcam} disabled={!models.length}>
                    <Camera size={18} /> Start webcam detection
                  </button>
                ) : (
                  <button className="primary-button" onClick={stopWebcam}>
                    <X size={18} /> Stop webcam
                  </button>
                )}
                <p className="privacy-note">
                  <ShieldCheck size={15} />
                  Camera frames are sent to your local backend for detection.
                </p>
              </div>
            )}

            <div className="privacy-note">
              <ShieldCheck size={15} /> Local Python backend · No cloud inference
            </div>
          </section>

          <section className="panel output-panel">
            <div className="panel-header">
              <div>
                <h2>Analysis output</h2>
                <p>
                  {result
                    ? `Completed · ${result.image_name || result.video_name}`
                    : cameraOn
                      ? 'Webcam detection is running'
                      : 'Annotated media and detection summary'}
                </p>
              </div>
              {(result || cameraResult) && (
                <span className="completed-pill">
                  <CheckCircle2 size={14} /> Complete
                </span>
              )}
            </div>

            {result?.type === 'image' ? (
              <>
                <div className="result-preview">
                  <div className="preview-overlay">ANNOTATED IMAGE</div>
                  <img
                    src={`${API}${result.image_url}`}
                    alt="Image with detected objects"
                    style={{ width: '100%', display: 'block', objectFit: 'contain', maxHeight: 420 }}
                  />
                </div>
                <div className="result-summary">
                  <p><b>Detections:</b> {result.total_detections}</p>
                  <p><b>Image dimensions:</b> {result.width} × {result.height}</p>
                  <p><b>Model:</b> {result.model_label}</p>
                  <a className="secondary-button" href={`${API}${result.image_url}`} download="annotated-image.jpg">
                    <Download size={16} /> Download image
                  </a>
                </div>
              </>
            ) : result?.type === 'video' ? (
              <>
                <div className="result-preview">
                  <div className="preview-overlay">
                    <span className="live-dot" /> ANNOTATED OUTPUT
                  </div>
                  <video controls src={`${API}${result.video_url}`} />
                </div>
                <div className="result-actions">
                  <a className="secondary-button" href={`${API}${result.video_url}`} download="annotated-output.mp4">
                    <Download size={16} /> Download video
                  </a>
                  <button className="secondary-button" onClick={downloadLog}>
                    <Download size={16} /> Export CSV
                  </button>
                </div>
                <div className="event-table-wrap">
                  <div className="table-heading">
                    <b>Detection event log</b><span>{result.events.length} events</span>
                  </div>
                  <table>
                    <thead>
                      <tr><th>FRAME</th><th>TIME</th><th>BOXES</th><th>AVG. CONF.</th></tr>
                    </thead>
                    <tbody>
                      {result.events.slice(0, 8).map((event, index) => (
                        <tr key={`${event.frame}-${index}`}>
                          <td>{event.frame}</td>
                          <td>{event.timestamp_seconds.toFixed(2)}s</td>
                          <td><span className="count-chip">{event.detections}</span></td>
                          <td>{(event.average_confidence * 100).toFixed(1)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            ) : mode === 'webcam' && cameraResult ? (
              <div className="result-summary webcam-summary">
                <p><b>Objects in current frame:</b> {cameraResult.total_detections}</p>
                <p><b>Tracked IDs in frame:</b> {cameraResult.unique_tracked_objects}</p>
                <p><b>Average confidence:</b> {(cameraResult.average_confidence * 100).toFixed(1)}%</p>
                <p><b>Model:</b> {cameraResult.model_label}</p>
                <p><b>Status:</b> {cameraOn ? (cameraBusy ? 'Processing frame' : 'Webcam running') : 'Webcam stopped'}</p>
                <p className="webcam-feed-note">Live boxes and assigned IDs are overlaid on the camera preview.</p>
              </div>
            ) : (
              <div className="empty-output">
                <div className="empty-visual">
                  <div className="scan-frame">
                    <span /><span /><span /><span />
                    <div className="scan-center"><ScanSearch size={34} /></div>
                  </div>
                  <div className="scan-lines" />
                </div>
                <h3>{cameraOn ? 'Waiting for detection frame' : 'Ready to analyze'}</h3>
                <p>Your annotated image, video or webcam results will appear here.</p>
                <div className="empty-features">
                  <span><CheckCircle2 size={14} /> Bounding boxes</span>
                  <span><CheckCircle2 size={14} /> Confidence scores</span>
                  <span><CheckCircle2 size={14} /> Local processing</span>
                </div>
              </div>
            )}

            <div className="output-footer">
              <span><span className="status-dot online" /> YOLO inference pipeline</span>
              <span><Settings2 size={14} /> Local processing</span>
            </div>
          </section>
        </div>

        <footer className="page-footer">
          <span>RetailVision <b>·</b> Research prototype</span>
          <span>Detected boxes are not unique product counts or proof of shoplifting.</span>
        </footer>
      </main>
    </div>
  )
}
