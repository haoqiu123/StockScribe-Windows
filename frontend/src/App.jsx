import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  AlertCircle,
  ArrowRight,
  BadgeCheck,
  BookOpen,
  Check,
  ChevronDown,
  CircleDashed,
  Clipboard,
  CloudDownload,
  Download,
  ExternalLink,
  FileAudio,
  FileText,
  Film,
  Gauge,
  Github,
  HardDriveUpload,
  Languages,
  LoaderCircle,
  Play,
  RefreshCw,
  Replace,
  Save,
  Search,
  Settings2,
  Sparkles,
  UploadCloud,
  X,
  Youtube,
} from 'lucide-react'

const API = import.meta.env.VITE_API_BASE || ''
const CLOUD_RECOGNITION = { model: 'large-v3', engine: 'faster-whisper', device: 'cpu', chunk_seconds: null, chunk_overlap_seconds: null }
const TERMINAL = new Set(['completed', 'failed'])
const STATUS_LABELS = {
  pending: '等待处理',
  checking_subtitles: '查找字幕',
  downloading_audio: '获取音频',
  preprocessing: '预处理音频',
  transcribing: '语音识别',
  postprocessing: '转录校验',
  exporting: '生成文件',
  completed: '已完成',
  failed: '处理失败',
}
const STAGES = [
  ['checking_subtitles', '分析与字幕'],
  ['downloading_audio', '获取音频'],
  ['preprocessing', '音频预处理'],
  ['transcribing', '语音识别'],
  ['postprocessing', '转录校验与格式'],
  ['exporting', '生成字幕'],
]
const STATUS_ORDER = ['pending', ...STAGES.map(([key]) => key), 'completed']

async function api(path, options = {}) {
  const response = await fetch(`${API}${path}`, options)
  if (!response.ok) {
    let message = `请求失败（${response.status}）`
    try {
      const body = await response.json()
      message = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch { /* response is not JSON */ }
    throw new Error(message)
  }
  return response.json()
}

function fmtTime(seconds = 0) {
  const totalMs = Math.max(0, Math.round(Number(seconds) * 1000))
  const ms = totalMs % 1000
  const totalSeconds = Math.floor(totalMs / 1000)
  const sec = totalSeconds % 60
  const min = Math.floor(totalSeconds / 60) % 60
  const hour = Math.floor(totalSeconds / 3600)
  return `${String(hour).padStart(2, '0')}:${String(min).padStart(2, '0')}:${String(sec).padStart(2, '0')}.${String(ms).padStart(3, '0')}`
}

function parseTime(value) {
  const parts = value.trim().replace(',', '.').split(':')
  if (parts.length !== 3) return NaN
  const [h, m, s] = parts.map(Number)
  return h * 3600 + m * 60 + s
}

function Logo() {
  return <div className="brand-mark" aria-hidden="true"><span /><span /><span /><span /></div>
}

function StatusPill({ system }) {
  if (!system) return <span className="system-pill muted"><CircleDashed size={13} />检测环境</span>
  if (!system.deployment) return <span className="system-pill warn"><AlertCircle size={13} />环境连接失败</span>
  return (
    <span className={`system-pill ${system.ffmpeg && system.yt_dlp ? 'good' : 'warn'}`}>
      <span className="status-dot" />
      {system.deployment === 'cloud'
        ? '云端 · large-v3'
        : system.metal_available
        ? `Apple GPU · MLX`
        : system.cuda_available
          ? `CUDA · ${system.configured_model}`
          : `CPU · ${system.configured_model}`}
    </span>
  )
}

function EmptyEditor() {
  return (
    <div className="editor-empty">
      <div className="empty-visual">
        <div className="doc-sheet">
          <span className="doc-time">00:12</span><i /><i /><i className="short" />
          <span className="doc-time lower">00:18</span><i /><i className="short" />
        </div>
        <div className="spark one">✦</div><div className="spark two">✦</div>
      </div>
      <h2>字幕会在这里出现</h2>
      <p>提交 YouTube 链接或媒体文件后，我们会优先提取可用字幕；字幕缺失或获取失败时，自动尝试语音识别。</p>
      <div className="empty-features">
        <span><BadgeCheck size={16} /> 原字幕优先</span>
        <span><Sparkles size={16} /> 财经术语优化</span>
        <span><FileText size={16} /> 四种格式导出</span>
      </div>
    </div>
  )
}

function ProgressPanel({ task }) {
  if (!task) return null
  const currentIndex = STATUS_ORDER.indexOf(task.status)
  return (
    <section className={`progress-card ${task.status === 'failed' ? 'failed' : ''}`}>
      <div className="progress-head">
        <div>
          <span className="eyebrow">当前任务</span>
          <h3>{task.title || '正在读取视频信息…'}</h3>
        </div>
        <span className="progress-number">{task.progress}%</span>
      </div>
      <div className="progress-track"><span style={{ width: `${task.progress}%` }} /></div>
      <div className="stage-now">
        {task.status === 'failed' ? <AlertCircle size={17} /> : task.status === 'completed' ? <Check size={17} /> : <LoaderCircle className="spin" size={17} />}
        <span>{task.stage}</span>
      </div>
      {task.status !== 'failed' && (
        <div className="stage-list">
          {STAGES.map(([key, label]) => {
            const index = STATUS_ORDER.indexOf(key)
            const done = task.status === 'completed' || currentIndex > index
            const active = task.status === key
            return <div key={key} className={done ? 'done' : active ? 'active' : ''}>
              <span>{done ? <Check size={11} /> : active ? <span className="mini-pulse" /> : null}</span>{label}
            </div>
          })}
        </div>
      )}
      {task.logs?.length > 1 && (
        <details className="task-log"><summary>处理记录 <ChevronDown size={13} /></summary>
          {task.logs.slice().reverse().map((line, i) => <p key={`${line}-${i}`}>{line}</p>)}
        </details>
      )}
    </section>
  )
}

function TaskList({ selectedId, onSelect, refreshToken, disabled }) {
  const [data, setData] = useState(null)
  const [unavailable, setUnavailable] = useState(false)
  useEffect(() => {
    let stopped = false
    let timer
    const controller = new AbortController()
    async function refresh() {
      try {
        if (!document.hidden) {
          const value = await api('/api/tasks?limit=8', { signal: controller.signal })
          if (!stopped) { setData(value); setUnavailable(false) }
        }
      } catch { if (!stopped) setUnavailable(true) }
      finally { if (!stopped) timer = setTimeout(refresh, 3000) }
    }
    refresh()
    return () => { stopped = true; clearTimeout(timer); controller.abort() }
  }, [refreshToken])
  return <section className="task-list-card" aria-label="任务列表">
    <div className="task-list-heading"><strong>任务列表</strong><span>{data ? `最多同时 ${data.max_concurrent_tasks} 个 · 可排队 ${data.max_queued_tasks} 个` : '正在读取…'}</span></div>
    {unavailable && <p className="task-list-note" role="status">暂时无法更新任务列表，正在重试。</p>}
    {data?.tasks.length === 0 && <p className="task-list-note">提交视频后，各个任务会显示在这里。</p>}
    <div className="task-list-items">{data?.tasks.map(item => <button key={item.id} type="button" disabled={disabled} aria-pressed={item.id === selectedId} className={item.id === selectedId ? 'selected' : ''} onClick={() => onSelect(item.id)}>
      <span className="task-list-title">{!TERMINAL.has(item.status) && <LoaderCircle size={13} className="spin" />}<strong>{item.title}</strong></span>
      <span>{STATUS_LABELS[item.status]} · {item.progress}%</span>
      <i style={{ width: `${item.progress}%` }} />
    </button>)}</div>
    {!!data?.tasks.length && <p className="task-list-note">点击切换进度或字幕。切换和关闭网页都不会停止服务器任务。</p>}
  </section>
}

function ServerStatus() {
  const [runtime, setRuntime] = useState(null)
  const [unavailable, setUnavailable] = useState(false)
  useEffect(() => {
    let stopped = false
    let timer
    const controller = new AbortController()
    async function refresh() {
      try {
        if (!document.hidden) {
          const value = await api('/api/runtime', { signal: controller.signal })
          if (!stopped) { setRuntime(value); setUnavailable(false) }
        }
      } catch {
        if (!stopped) { setRuntime(null); setUnavailable(true) }
      } finally {
        if (!stopped) timer = setTimeout(refresh, 3000)
      }
    }
    refresh()
    return () => { stopped = true; clearTimeout(timer); controller.abort() }
  }, [])
  const modelState = runtime?.model?.state
  return <section className="server-status" aria-label="服务器实时状态">
    <div className="server-status-head"><strong><Activity size={14} />服务器实时状态</strong><span>{unavailable ? '暂时无法读取' : runtime ? '每 3 秒更新' : '正在采样…'}</span></div>
    {runtime && <>
      <div className="server-metrics">
        <span>应用 CPU <b>{runtime.cpu_percent == null ? '采样中' : `${runtime.cpu_percent}%`}</b></span>
        <span>内存 <b>{runtime.memory_bytes == null ? '—' : `${(runtime.memory_bytes / 1024 ** 3).toFixed(1)} GB`}</b></span>
        <span>进行中 <b>{runtime.running_tasks}</b> · 排队 <b>{runtime.queued_tasks}</b></span>
      </div>
      <p>{modelState === 'loading' ? `正在载入 ${runtime.model.model}，任务会在模型就绪后继续。` : modelState === 'ready' ? `${runtime.model.model} 已就绪` : modelState === 'error' ? '模型载入失败；下次识别会重试。' : '模型将在识别时载入'}
        {runtime.cpu_cores_used != null && ` · 当前使用约 ${runtime.cpu_cores_used.toFixed(1)} / ${runtime.cpu_capacity} 核`}</p>
      {!runtime.running_tasks && !runtime.queued_tasks && <p>暂无进行中的任务。复用结果或提取已有字幕时，CPU 占用较低。</p>}
      {runtime.running_tasks > 0 && runtime.host_cpu_steal_percent >= 10 && <p>宿主机 CPU 等待 {runtime.host_cpu_steal_percent.toFixed(1)}% · VPS 正在等待分配计算时间，识别速度可能下降。</p>}
    </>}
  </section>
}

function YouTubeModal({ onClose }) {
  const [session, setSession] = useState(null)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')
  useEffect(() => {
    api('/api/youtube/session').then(setSession).catch(error => setNotice(error.message))
  }, [])

  async function update(method) {
    setBusy(true); setNotice('')
    try {
      const next = await api('/api/youtube/session', { method })
      setSession(next)
      setNotice(method === 'POST'
        ? '登录会话已启用。关闭此窗口后，重新提交之前失败的视频链接。实际能否读取仍由 YouTube 决定。'
        : '已停止使用登录会话。登录窗口中的 Google 账号仍保留登录，可打开窗口自行退出。')
    } catch (error) { setNotice(error.message) }
    finally { setBusy(false) }
  }

  return <div className="modal-backdrop" onMouseDown={event => event.target === event.currentTarget && onClose()}>
    <div className="modal" role="dialog" aria-modal="true" aria-label="YouTube 连接">
      <div className="modal-head"><div><span className="eyebrow">私人服务器</span><h2>YouTube 连接</h2></div><button className="icon-button" aria-label="关闭 YouTube 连接" onClick={onClose}><X size={20} /></button></div>
      <p className="modal-intro">在独立登录窗口中亲自登录 YouTube，再回到这里保存连接。登录会话保存在你的私人服务器，字幕工具只使用 YouTube 的会话信息。</p>
      <p className="modal-intro">请只在 Google / YouTube 页面输入密码和验证码。使用登录账号仍可能被平台限流或限制；建议使用专用账号，登录不保证所有链接可用。</p>
      <div className="modal-stats"><span>{!session ? '正在读取连接状态…' : !session.available ? '此部署未启用登录窗口' : session.connected ? '已启用登录会话' : session.enabled ? '登录已失效，请重新登录' : '尚未连接 YouTube'}</span></div>
      {session?.available && <div className="youtube-steps">
        <a className="button secondary" href="/youtube-login/" target="_blank" rel="noopener noreferrer"><ExternalLink size={16} />1. 打开登录窗口</a>
        <button className="button primary" disabled={busy} onClick={() => update('POST')}>{busy ? <LoaderCircle className="spin" size={16} /> : <Check size={16} />}2. 我已登录，保存连接</button>
      </div>}
      {notice && <p className="modal-notice" role="status">{notice}</p>}
      <div className="modal-actions">
        {session?.enabled && <button className="button secondary" disabled={busy} onClick={() => update('DELETE')}>停止使用会话</button>}
        <button className="button secondary" onClick={onClose}>返回字幕工具</button>
      </div>
    </div>
  </div>
}

function GlossaryModal({ onClose }) {
  const [data, setData] = useState(null)
  const [terms, setTerms] = useState('')
  const [replacements, setReplacements] = useState('')
  const [saving, setSaving] = useState(false)
  const [notice, setNotice] = useState('')

  useEffect(() => {
    api('/api/glossary').then(value => {
      setData(value)
      setTerms((value.custom_terms || []).join('\n'))
      setReplacements(Object.entries(value.custom_replacements || {}).map(([a, b]) => `${a} => ${b}`).join('\n'))
    }).catch(error => setNotice(error.message))
  }, [])

  async function save() {
    setSaving(true); setNotice('')
    const replacementMap = {}
    for (const line of replacements.split('\n')) {
      const [from, ...rest] = line.split('=>')
      if (from?.trim() && rest.join('=>').trim()) replacementMap[from.trim()] = rest.join('=>').trim()
    }
    try {
      await api('/api/glossary', {
        method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ terms: terms.split('\n').map(x => x.trim()).filter(Boolean), replacements: replacementMap }),
      })
      setNotice('词典已保存，将用于之后的新任务。')
    } catch (error) { setNotice(error.message) }
    finally { setSaving(false) }
  }

  return (
    <div className="modal-backdrop" onMouseDown={event => event.target === event.currentTarget && onClose()}>
      <div className="modal" role="dialog" aria-modal="true" aria-label="自定义术语词典">
        <div className="modal-head"><div><span className="eyebrow">识别增强</span><h2>自定义金融术语</h2></div><button className="icon-button" onClick={onClose}><X size={20} /></button></div>
        <p className="modal-intro">加入股票名称、代码、公司简称或主播常用词。纠错规则仅用于确定性替换，格式为「错词 =&gt; 正词」。</p>
        <div className="modal-stats"><span><strong>{data?.builtin_terms?.length || '—'}</strong> 个内置热词</span><span><strong>{Object.keys(data?.builtin_replacements || {}).length || '—'}</strong> 条内置纠错</span></div>
        <label>自定义热词 <small>每行一个</small><textarea value={terms} onChange={e => setTerms(e.target.value)} rows="7" placeholder={'例如：寒武纪\n688256\n主播常用简称'} /></label>
        <label>自定义纠错 <small>每行一条，用 =&gt; 分隔</small><textarea value={replacements} onChange={e => setReplacements(e.target.value)} rows="5" placeholder={'贵州毛台 => 贵州茅台\n英伟大 => 英伟达'} /></label>
        {notice && <p className="modal-notice">{notice}</p>}
        <div className="modal-actions"><button className="button secondary" onClick={onClose}>取消</button><button className="button primary" disabled={saving} onClick={save}>{saving ? <LoaderCircle className="spin" size={16} /> : <Save size={16} />}保存词典</button></div>
      </div>
    </div>
  )
}

function SubtitleEditor({ task, subtitles, setSubtitles, onDirtyChange, isCloud }) {
  const mediaRef = useRef(null)
  const [query, setQuery] = useState('')
  const [replacement, setReplacement] = useState('')
  const [onlyLow, setOnlyLow] = useState(false)
  const [saving, setSaving] = useState(false)
  const [dirty, setDirty] = useState(false)
  const [notice, setNotice] = useState('')
  const segments = subtitles?.segments || []
  const displayModel = isCloud ? subtitles.model?.replace(/\s+\((?:cpu|cuda|metal|mlx)\/[^)]*\)$/i, '') : subtitles.model
  const filtered = useMemo(() => segments.filter(segment => (!onlyLow || segment.low_confidence) && (!query || segment.text.toLowerCase().includes(query.toLowerCase()))), [segments, onlyLow, query])
  const lowCount = segments.filter(s => s.low_confidence).length
  useEffect(() => { onDirtyChange(dirty) }, [dirty, onDirtyChange])

  function updateSegment(id, field, value) {
    setSubtitles(previous => ({ ...previous, segments: previous.segments.map(segment => segment.id === id ? { ...segment, [field]: value } : segment) }))
    setDirty(true)
  }

  function replaceAll() {
    if (!query) return
    setSubtitles(previous => ({ ...previous, segments: previous.segments.map(segment => ({ ...segment, text: segment.text.split(query).join(replacement) })) }))
    setDirty(true)
  }

  async function save() {
    setSaving(true); setNotice('')
    try {
      const result = await api(`/api/tasks/${task.id}/subtitles`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ segments }) })
      setSubtitles(previous => ({ ...previous, segments: result.segments }))
      setDirty(false); setNotice('修改已保存，导出文件也已更新。')
      setTimeout(() => setNotice(''), 3200)
    } catch (error) { setNotice(error.message) }
    finally { setSaving(false) }
  }

  function seek(seconds) {
    if (mediaRef.current) { mediaRef.current.currentTime = seconds; mediaRef.current.play().catch(() => {}) }
  }

  async function copyAll() {
    await navigator.clipboard.writeText(segments.map(s => s.text.replace(/\s+/g, ' ').trim()).join(' '))
    setNotice('全文已复制。'); setTimeout(() => setNotice(''), 2000)
  }

  return (
    <div className="editor-shell">
      <div className="result-summary">
        <div>
          <div className="result-label"><span className={`method-dot ${subtitles.method === 'local_whisper' ? 'purple' : ''}`} />{subtitles.subtitle_kind_label}</div>
          <h2>{subtitles.title}</h2>
          <div className="result-meta"><span><Languages size={14} />{subtitles.language || '未知语言'}</span><span><FileText size={14} />{segments.length} 条字幕</span>{displayModel && <span><Gauge size={14} />{displayModel}</span>}</div>
        </div>
        <div className="summary-actions">
          <button className="button secondary compact" onClick={copyAll}><Clipboard size={15} />复制全文</button>
          <div className="download-menu">
            <button className="button dark compact"><Download size={15} />下载<ChevronDown size={14} /></button>
            <div className="download-options">
              {['srt', 'vtt', 'txt', 'txt_timestamps', 'json', ...(subtitles.raw_available ? ['raw_txt', 'raw_json', 'metrics'] : [])].map(format => <a key={format} href={`${API}/api/tasks/${task.id}/download?format=${format}`}>{{ txt: 'TXT · 段落正文', txt_timestamps: 'TXT · 带时间轴', raw_txt: '原始转录 TXT', raw_json: '原始转录 JSON', metrics: '质量诊断 JSON' }[format] || format.toUpperCase()}</a>)}
            </div>
          </div>
        </div>
      </div>

      {task.source_type === 'upload' && (
        <div className="media-player">
          {/\.(mp3|wav|m4a|aac|flac|ogg|opus)$/i.test(task.media_filename || '')
            ? <audio ref={mediaRef} controls src={`${API}/api/tasks/${task.id}/media`} />
            : <video ref={mediaRef} controls src={`${API}/api/tasks/${task.id}/media`} />}
        </div>
      )}

      <div className="editor-toolbar">
        <div className="search-box"><Search size={16} /><input value={query} onChange={e => setQuery(e.target.value)} placeholder="搜索字幕…" /><span>{filtered.length}/{segments.length}</span></div>
        <div className="replace-box"><input value={replacement} onChange={e => setReplacement(e.target.value)} placeholder="替换为…" /><button onClick={replaceAll} disabled={!query}><Replace size={15} />全部替换</button></div>
        <button className={`filter-button ${onlyLow ? 'active' : ''}`} onClick={() => setOnlyLow(value => !value)}><AlertCircle size={15} />待复核 <b>{lowCount}</b></button>
        <button className="button primary compact save-button" disabled={!dirty || saving} onClick={save}>{saving ? <LoaderCircle className="spin" size={15} /> : <Save size={15} />}保存修改</button>
      </div>
      {notice && <div className="editor-notice">{notice}</div>}
      {subtitles.quality_metrics?.cleaned && <div className="editor-notice">质量检查：{subtitles.quality_metrics.cleaned.word_count} 词 · 已合并 {subtitles.quality_metrics.chunk_boundary_duplicate_count} 处重叠 · 已移除 {subtitles.quality_metrics.duplicate_removal_count} 处有时间证据的重复。“待复核”可定位数字、方向词和不确定的词句。原始转录可单独下载。</div>}
      <div className="caption-list">
        <div className="caption-header"><span>#</span><span>时间轴</span><span>字幕文本</span><span>置信度</span></div>
        {filtered.map(segment => (
          <div className={`caption-row ${segment.low_confidence ? 'low' : ''}`} key={segment.id}>
            <button className="caption-index" onClick={() => seek(segment.start)} title="从这里播放"><Play size={12} fill="currentColor" />{segment.id}</button>
            <div className="time-fields">
              <input aria-label={`第 ${segment.id} 条开始时间`} value={fmtTime(segment.start)} onChange={e => { const value = parseTime(e.target.value); if (Number.isFinite(value)) updateSegment(segment.id, 'start', value) }} />
              <span>→</span>
              <input aria-label={`第 ${segment.id} 条结束时间`} value={fmtTime(segment.end)} onChange={e => { const value = parseTime(e.target.value); if (Number.isFinite(value)) updateSegment(segment.id, 'end', value) }} />
            </div>
            <textarea aria-label={`第 ${segment.id} 条字幕`} title={(segment.review_flags || []).join('\n')} value={segment.text} rows={Math.min(3, Math.max(1, Math.ceil(segment.text.length / 32)))} onChange={e => updateSegment(segment.id, 'text', e.target.value)} />
            <div className="confidence">{segment.confidence == null ? <span className="na">—</span> : <><span className="confidence-bar"><i style={{ width: `${segment.confidence * 100}%` }} /></span><span>{Math.round(segment.confidence * 100)}%</span></>}</div>
          </div>
        ))}
        {!filtered.length && <div className="no-results"><Search size={20} />没有匹配的字幕</div>}
      </div>
    </div>
  )
}

export default function App() {
  const [inputMode, setInputMode] = useState('url')
  const [url, setUrl] = useState('')
  const [file, setFile] = useState(null)
  const [dragging, setDragging] = useState(false)
  const [task, setTask] = useState(null)
  const [subtitles, setSubtitles] = useState(null)
  const [system, setSystem] = useState(null)
  const [error, setError] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [selectingTask, setSelectingTask] = useState(false)
  const [editorDirty, setEditorDirty] = useState(false)
  const [taskRefresh, setTaskRefresh] = useState(0)
  const [showSettings, setShowSettings] = useState(false)
  const [showGlossary, setShowGlossary] = useState(false)
  const [showYouTube, setShowYouTube] = useState(false)
  const [options, setOptions] = useState({ model: 'large-v3', language: 'zh', engine: 'auto', device: 'auto', use_vad: true, word_timestamps: true, max_chars: 42, max_line_chars: 21, profile: 'finance', chunk_seconds: 0, chunk_overlap_seconds: 2 })
  const [vocabularyText, setVocabularyText] = useState('')
  const isCloud = system?.deployment === 'cloud'

  useEffect(() => {
    api('/api/system').then(setSystem).catch(() => setSystem({ ffmpeg: false, yt_dlp: false }))
    const saved = new URLSearchParams(window.location.search).get('task') || localStorage.getItem('stockscribe.activeTask')
    if (saved && /^[0-9a-f]{32}$/.test(saved)) api(`/api/tasks/${saved}`).then(value => {
      setTask(value)
      localStorage.setItem('stockscribe.activeTask', saved)
      if (value.source_type === 'youtube') setUrl(value.source)
    }).catch(() => localStorage.removeItem('stockscribe.activeTask'))
  }, [])

  useEffect(() => {
    if (!task?.id || TERMINAL.has(task.status)) return
    let cancelled = false
    const controller = new AbortController()
    const timer = setInterval(() => {
      api(`/api/tasks/${task.id}`, { signal: controller.signal }).then(value => {
        if (!cancelled) setTask(value)
      }).catch(error => { if (!cancelled) setError(error.message) })
    }, 2000)
    return () => { cancelled = true; clearInterval(timer); controller.abort() }
  }, [task?.id, task?.status])

  useEffect(() => {
    if (submitting || task?.status !== 'completed' || subtitles?.task_id === task.id) return
    let cancelled = false
    api(`/api/tasks/${task.id}/subtitles`).then(value => {
      if (!cancelled) setSubtitles(value)
    }).catch(error => { if (!cancelled) setError(error.message) })
    return () => { cancelled = true }
  }, [task?.id, task?.status, subtitles?.task_id, submitting])

  async function submit() {
    if (editorDirty && !window.confirm('当前字幕有未保存的修改。继续提交新视频会放弃这些修改，是否继续？')) return
    setError(''); setSubmitting(true)
    try {
      // Resolve deployment before submitting so a slow system request cannot send local defaults to the VPS.
      const effectiveSystem = system?.deployment ? system : await api('/api/system')
      if (!system?.deployment) setSystem(effectiveSystem)
      const cleanOptions = { ...options, model: options.model || null, ...(effectiveSystem.deployment === 'cloud' ? CLOUD_RECOGNITION : {}), vocabulary: vocabularyText.split('\n').map(x => x.trim()).filter(Boolean) }
      let result
      if (inputMode === 'url') {
        if (!url.trim()) throw new Error('请先粘贴 YouTube 视频链接')
        result = await api('/api/tasks/url', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ url: url.trim(), options: cleanOptions }) })
      } else {
        if (!file) throw new Error('请先选择视频或音频文件')
        if (effectiveSystem.max_upload_mb && file.size > effectiveSystem.max_upload_mb * 1024 * 1024) throw new Error(`文件超过 ${effectiveSystem.max_upload_mb} MB 上限`)
        const body = new FormData(); body.append('file', file); body.append('options_json', JSON.stringify(cleanOptions))
        result = await api('/api/tasks/upload', { method: 'POST', body })
      }
      localStorage.setItem('stockscribe.activeTask', result.task_id)
      rememberTaskUrl(result.task_id)
      setSubtitles(null); setEditorDirty(false)
      setTask(await api(`/api/tasks/${result.task_id}`))
      setTaskRefresh(value => value + 1)
      setFile(null); setUrl('')
    } catch (error) { setError(error.message) }
    finally { setSubmitting(false) }
  }

  function resetTask() {
    if (editorDirty && !window.confirm('当前字幕有未保存的修改，是否放弃并开始新任务？')) return
    setTask(null); setSubtitles(null); setEditorDirty(false); setError(''); setFile(null); setUrl('')
    localStorage.removeItem('stockscribe.activeTask'); rememberTaskUrl(null)
  }

  function rememberTaskUrl(id) {
    const next = new URL(window.location.href)
    if (id) next.searchParams.set('task', id)
    else next.searchParams.delete('task')
    window.history.replaceState(null, '', next)
  }

  async function selectTask(id) {
    if (id === task?.id || submitting || selectingTask) return
    if (editorDirty && !window.confirm('当前字幕有未保存的修改，是否放弃并切换任务？')) return
    setSelectingTask(true)
    try {
      const next = await api(`/api/tasks/${id}`)
      setTask(next); setSubtitles(null); setEditorDirty(false); setError('')
      localStorage.setItem('stockscribe.activeTask', id); rememberTaskUrl(id)
    } catch (error) { setError(error.message) }
    finally { setSelectingTask(false) }
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand"><Logo /><div><strong>StockScribe</strong><span>中文财经字幕工作台</span></div></div>
        <nav>
          <a href="/batch/"><CloudDownload size={16} />合集处理</a>
          {!isCloud && <a href="/youtube-connect/"><Youtube size={16} />YouTube 连接</a>}
          {isCloud && <button onClick={() => setShowYouTube(true)}><Youtube size={16} />YouTube 连接</button>}
          <button onClick={() => setShowGlossary(true)}><BookOpen size={16} />术语词典</button>
          <a href={`${API}/docs`} target="_blank" rel="noreferrer"><ExternalLink size={15} />API 文档</a>
          <StatusPill system={system} />
        </nav>
      </header>

      <main className="workspace">
        <aside className="source-pane">
          <div className="intro">
            <span className="kicker"><Activity size={14} />FINANCE TRANSCRIPTION</span>
            <h1>把财经视频，<br /><em>变成可靠字幕。</em></h1>
            <p>优先提取平台字幕；字幕缺失或获取失败时，自动尝试 Whisper 语音识别。</p>
          </div>

          <section className="input-card">
            <div className="mode-tabs">
              <button className={inputMode === 'url' ? 'active' : ''} onClick={() => setInputMode('url')}><Youtube size={17} />YouTube 链接</button>
              <button className={inputMode === 'upload' ? 'active' : ''} onClick={() => setInputMode('upload')}><HardDriveUpload size={17} />本地文件</button>
            </div>
            {inputMode === 'url' ? (
              <label className="url-field"><span>视频地址</span><div><Youtube size={19} /><input value={url} onChange={e => setUrl(e.target.value)} placeholder="https://www.youtube.com/watch?v=…" /></div><small>仅处理你有权访问和使用的 YouTube 视频</small></label>
            ) : (
              <label className={`drop-zone ${dragging ? 'dragging' : ''}`} onDragOver={e => { e.preventDefault(); setDragging(true) }} onDragLeave={() => setDragging(false)} onDrop={e => { e.preventDefault(); setDragging(false); setFile(e.dataTransfer.files[0] || null) }}>
                <input type="file" accept="video/*,audio/*,.mkv,.m4a,.flac,.opus" onChange={e => setFile(e.target.files[0] || null)} />
                {file ? <><FileAudio size={25} /><strong>{file.name}</strong><small>{(file.size / 1024 / 1024).toFixed(1)} MB · 点击更换</small></> : <><UploadCloud size={26} /><strong>拖放媒体文件到这里</strong><small>或点击选择 · MP4、MKV、MOV、MP3、WAV、M4A…</small></>}
              </label>
            )}

            <button className="settings-toggle" disabled={!system?.deployment} onClick={() => setShowSettings(value => !value)}><span><Settings2 size={16} />识别设置</span><span>{isCloud ? 'large-v3 · 最高质量' : options.model || system?.configured_model || '检测环境'} · {system?.metal_available && options.engine === 'auto' ? 'MLX GPU' : options.language === 'auto' ? '自动语言' : options.language === 'en' ? '英文' : '中文优先'}<ChevronDown className={showSettings ? 'up' : ''} size={15} /></span></button>
            {showSettings && system?.deployment && (
              <div className="settings-grid">
                {system?.deployment === 'local' && <>
                  <label>识别引擎<select value={options.engine} onChange={e => setOptions({ ...options, engine: e.target.value, device: e.target.value === 'mlx' ? 'metal' : e.target.value === 'faster-whisper' && options.device === 'metal' ? 'auto' : options.device })}><option value="auto">自动 · 推荐</option>{system?.metal_available && <option value="mlx">MLX · Apple GPU</option>}<option value="faster-whisper">faster-whisper</option></select></label>
                  <label>模型<select value={options.model} onChange={e => setOptions({ ...options, model: e.target.value })}><option value="">环境默认</option><option value="tiny">tiny · 最快</option><option value="base">base</option><option value="small">small · 推荐</option><option value="medium">medium · 更准</option>{system?.metal_available && <option value="large-v3-turbo">large-v3-turbo · GPU 推荐</option>}<option value="large-v3">large-v3 · 最高质量</option></select></label>
                </>}
                <label>语言<select value={options.language} onChange={e => setOptions({ ...options, language: e.target.value })}><option value="zh">中文优先</option><option value="auto">自动检测</option><option value="en">英文</option></select></label>
                {system?.deployment === 'local' && <label>设备<select value={options.device} onChange={e => setOptions({ ...options, device: e.target.value })}><option value="auto">自动选择</option>{system?.metal_available && <option value="metal">Apple Metal GPU</option>}<option value="cpu">CPU</option><option value="cuda">NVIDIA CUDA</option></select></label>}
                <label>每条字数<input type="number" min="10" max="100" value={options.max_chars} onChange={e => setOptions({ ...options, max_chars: Number(e.target.value) })} /></label>
                <label>内容类型<select value={options.profile} onChange={e => setOptions({ ...options, profile: e.target.value })}><option value="auto">自动 · 中文财经 / 其他通用</option><option value="general">通用 / 课程讲座</option><option value="finance">财经</option></select></label>
                {system?.deployment === 'local' && <>
                  <label>分块秒数（0 为整段）<input type="number" min="0" max="3600" value={options.chunk_seconds} onChange={e => setOptions({ ...options, chunk_seconds: Number(e.target.value) })} /></label>
                  <label>重叠秒数<input type="number" min="0" max="30" step="0.5" value={options.chunk_overlap_seconds} onChange={e => setOptions({ ...options, chunk_overlap_seconds: Number(e.target.value) })} /></label>
                </>}
                <label className="vocabulary-field">本次人名 / 财经术语（每行一个）<textarea value={vocabularyText} onChange={e => setVocabularyText(e.target.value)} placeholder={'英伟达\n台积电\nNVIDIA\nNASDAQ\n美联储'} /><small>提供拼写提示，并获取词级置信度；不自动替换不确定的人名。</small></label>
                <label className="check-label"><input type="checkbox" checked={options.use_vad} onChange={e => setOptions({ ...options, use_vad: e.target.checked })} /><span><Check size={11} /></span>{isCloud ? '跳过静音' : 'VAD（faster-whisper）'}</label>
                <label className="check-label"><input type="checkbox" checked={options.word_timestamps} onChange={e => setOptions({ ...options, word_timestamps: e.target.checked })} /><span><Check size={11} /></span>词级时间戳</label>
                {system?.metal_available && options.engine !== 'faster-whisper' && <div className="metal-hint"><Sparkles size={14} />本机将使用 M3 Pro 的 Metal GPU。首次运行需下载对应 MLX 模型。</div>}
              </div>
            )}
            {error && <div className="input-error"><AlertCircle size={16} />{error}</div>}
            <button className="submit-button" onClick={submit} disabled={submitting || selectingTask}>{submitting ? <LoaderCircle className="spin" /> : <Sparkles />}<span>{submitting ? '正在提交…' : task && !TERMINAL.has(task.status) ? '再提交一个视频' : '开始生成字幕'}</span><ArrowRight size={18} /></button>
            {task && !TERMINAL.has(task.status) && <p className="task-list-note">当前任务继续在服务器运行，可以选择另一个文件或链接提交。</p>}
            <div className="privacy-note"><span><HardDriveUpload size={13} />{isCloud ? '云端处理' : '本地优先'}</span><span>{isCloud ? `文件上传至私人服务器 · 上限 ${system.max_upload_mb} MB` : '可选的 YouTube 连接加密保存在本机'}</span></div>
          </section>
          {isCloud && <ServerStatus />}
          <TaskList selectedId={task?.id} onSelect={selectTask} refreshToken={taskRefresh} disabled={submitting || selectingTask} />
          <ProgressPanel task={task} />
          {!isCloud && task?.status === 'failed' && task?.source_type === 'youtube' && <a className="new-task" href="/youtube-connect/" target="_blank" rel="noreferrer"><Youtube size={15} />检查 YouTube 登录连接</a>}
          {isCloud && task?.status === 'failed' && task?.source_type === 'youtube' && <button className="new-task" onClick={() => setShowYouTube(true)}><Youtube size={15} />检查 YouTube 登录连接</button>}
          {task && TERMINAL.has(task.status) && <button className="new-task" onClick={resetTask}><RefreshCw size={15} />开始新任务</button>}
        </aside>

        <section className="editor-pane">
          <div className="editor-topline"><div><span className="section-index">01</span><span>字幕编辑器</span></div><span>{subtitles ? '自动保存关闭' : '等待任务'}</span></div>
          {task?.status === 'completed' && subtitles?.task_id === task.id ? <SubtitleEditor key={task.id} task={task} subtitles={subtitles} setSubtitles={setSubtitles} onDirtyChange={setEditorDirty} isCloud={isCloud} /> : <EmptyEditor />}
        </section>
      </main>
      <footer><span>StockScribe CN · {isCloud ? '云端字幕工作台' : '本地处理工作台'}</span><span>仅处理你有权访问和使用的内容</span></footer>
      {showGlossary && <GlossaryModal onClose={() => setShowGlossary(false)} />}
      {showYouTube && <YouTubeModal onClose={() => setShowYouTube(false)} />}
    </div>
  )
}
