import { useState } from 'react'
import type { AlertRecord } from '../types'

type Props = {
  alerts: AlertRecord[]
  onDetailClick?: (alert: AlertRecord) => void
}

export function AlertHistory({ alerts, onDetailClick }: Props) {
  const [expandedIdx, setExpandedIdx] = useState<number | null>(null)

  function formatTime(ts: number): string {
    return new Date(ts * 1000).toLocaleTimeString('en-GB', { hour12: false })
  }

  function formatDate(ts: number): string {
    const d = new Date(ts * 1000)
    return d.toLocaleDateString('en-GB') + ' ' + d.toLocaleTimeString('en-GB', { hour12: false })
  }

  function formatBytes(bytes: number): string {
    const mb = bytes / (1024 * 1024)
    if (mb >= 1) return `${mb.toFixed(1)} MB`
    return `${(bytes / 1024).toFixed(0)} KB`
  }

  function exportCSV(alert: AlertRecord) {
    const lines: string[] = ['Category,File Path']

    alert.files_encrypted?.forEach(f => lines.push(`Encrypted (READ+WRITE),${f}`))
    alert.files_written_only?.forEach(f => lines.push(`Written Only,${f}`))
    alert.ransom_notes?.forEach(f => lines.push(`Ransom Note,${f}`))
    alert.files_targeted?.forEach(f => lines.push(`Targeted (READ only),${f}`))

    const csv = lines.join('\n')
    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `trace_alert_PID${alert.pid}_${Math.floor(alert.timestamp)}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  function exportAllCSV() {
    const lines: string[] = ['Timestamp,PID,Process,Prob,Events,Elapsed,Write,Action,Files Encrypted,Ransom Notes']
    alerts.forEach(a => {
      lines.push([
        formatDate(a.timestamp),
        a.pid,
        a.comm,
        a.prob.toFixed(4),
        a.events_processed,
        a.elapsed_sec.toFixed(2),
        a.write_bytes,
        a.action,
        a.summary?.encrypted ?? a.files_affected ?? '-',
        a.summary?.ransom_notes ?? '-',
      ].join(','))
    })
    const csv = lines.join('\n')
    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `trace_alerts_${Date.now()}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div style={{ padding: '16px 24px' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
        <h2 style={{ fontSize: '14px', color: '#999', margin: 0 }}>
          Alert History ({alerts.length})
        </h2>
        {alerts.length > 0 && (
          <button onClick={exportAllCSV} style={exportBtnStyle}>
            Export All CSV
          </button>
        )}
      </div>
      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '13px' }}>
          <thead>
            <tr style={{ borderBottom: '1px solid #444', color: '#999' }}>
              <th style={thStyle}>Time</th>
              <th style={thStyle}>PID</th>
              <th style={thStyle}>Process</th>
              <th style={thStyle}>Prob</th>
              <th style={thStyle}>Events</th>
              <th style={thStyle}>Elapsed</th>
              <th style={thStyle}>Write</th>
              <th style={thStyle}>Files</th>
              <th style={thStyle}>Action</th>
            </tr>
          </thead>
          <tbody>
            {alerts.length === 0 ? (
              <tr>
                <td colSpan={9} style={{ padding: '24px', textAlign: 'center', color: '#666' }}>
                  No alerts yet
                </td>
              </tr>
            ) : (
              alerts.map((a, i) => (
                <>
                  <tr key={`row-${i}`}
                      style={{
                        backgroundColor: 'rgba(239, 68, 68, 0.08)',
                        cursor: 'pointer',
                      }}
                      onClick={() => setExpandedIdx(expandedIdx === i ? null : i)}
                  >
                    <td style={tdStyle}>{formatTime(a.timestamp)}</td>
                    <td style={tdStyle}>{a.pid}</td>
                    <td style={tdStyle}>{a.comm ?? '-'}</td>
                    <td style={{ ...tdStyle, color: '#ef4444', fontWeight: 700 }}>
                      {(a.prob ?? 0).toFixed(3)}
                    </td>
                    <td style={tdStyle}>{(a.events_processed ?? 0).toLocaleString()}</td>
                    <td style={tdStyle}>{(a.elapsed_sec ?? 0).toFixed(2)}s</td>
                    <td style={tdStyle}>{formatBytes(a.write_bytes ?? 0)}</td>
                    <td style={tdStyle}>
                      <span style={{ color: '#f59e0b' }}>
                        {a.summary
                          ? `${a.summary.encrypted} enc / ${a.summary.ransom_notes} notes`
                          : a.files_affected != null
                            ? a.files_affected.toLocaleString()
                            : '-'
                        }
                        {' '}{expandedIdx === i ? '[-]' : '[+]'}
                      </span>
                    </td>
                    <td style={{ ...tdStyle, whiteSpace: 'nowrap' }}>
                      <span style={{
                        padding: '1px 6px', borderRadius: '3px', fontSize: '11px',
                        backgroundColor: a.action.includes('kill') ? '#7f1d1d'
                          : a.action === 'quarantine' ? '#713f12' : '#1e3a5f',
                        color: '#fff', marginRight: '4px',
                      }}>
                        {a.action}
                      </span>
                      {onDetailClick && (
                        <button
                          onClick={(e) => { e.stopPropagation(); onDetailClick(a) }}
                          style={{ ...exportBtnStyle, padding: '1px 6px' }}
                        >
                          Detail
                        </button>
                      )}
                    </td>
                  </tr>
                  {expandedIdx === i && (
                    <tr key={`detail-${i}`}>
                      <td colSpan={9} style={{
                        padding: '12px 16px', backgroundColor: 'rgba(239, 68, 68, 0.05)',
                        borderBottom: '1px solid #2a2a2a',
                      }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
                          <div style={{ fontSize: '11px', color: '#999' }}>
                            {formatDate(a.timestamp)} | PID {a.pid} | {a.cmdline || a.comm}
                          </div>
                          <button onClick={(e) => { e.stopPropagation(); exportCSV(a) }}
                                  style={exportBtnStyle}>
                            Export CSV
                          </button>
                        </div>

                        {a.summary && (
                          <div style={{ display: 'flex', gap: '16px', marginBottom: '10px', fontSize: '12px' }}>
                            <StatBadge label="Encrypted" count={a.summary.encrypted} color="#ef4444" />
                            <StatBadge label="Written only" count={a.summary.written_only} color="#f59e0b" />
                            <StatBadge label="Ransom notes" count={a.summary.ransom_notes} color="#8b5cf6" />
                            <StatBadge label="Targeted (not encrypted)" count={a.summary.targeted_not_encrypted} color="#22c55e" />
                          </div>
                        )}

                        <div style={{ maxHeight: '300px', overflowY: 'auto' }}>
                          <FileSection title="Encrypted files (READ + WRITE)" files={a.files_encrypted} color="#ef4444" />
                          <FileSection title="Written only" files={a.files_written_only} color="#f59e0b" />
                          <FileSection title="Ransom notes" files={a.ransom_notes} color="#8b5cf6" />
                          <FileSection title="Targeted but not encrypted (READ only)" files={a.files_targeted} color="#22c55e" />
                        </div>
                      </td>
                    </tr>
                  )}
                </>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function StatBadge({ label, count, color }: { label: string; count: number; color: string }) {
  return (
    <div style={{
      padding: '4px 10px', borderRadius: '4px',
      backgroundColor: `${color}22`, border: `1px solid ${color}44`,
    }}>
      <span style={{ color, fontWeight: 700 }}>{count.toLocaleString()}</span>
      <span style={{ color: '#999', marginLeft: '4px' }}>{label}</span>
    </div>
  )
}

function FileSection({ title, files, color }: { title: string; files?: string[]; color: string }) {
  if (!files || files.length === 0) return null
  return (
    <div style={{ marginBottom: '8px' }}>
      <div style={{ fontSize: '11px', color, marginBottom: '4px', fontWeight: 600 }}>
        {title} ({files.length})
      </div>
      <div style={{
        backgroundColor: '#0a0a0a', borderRadius: '4px', padding: '6px 8px',
        fontSize: '11px', fontFamily: 'monospace',
      }}>
        {files.map((f, j) => (
          <div key={j} style={{ color: '#ccc', padding: '1px 0' }}>{f}</div>
        ))}
      </div>
    </div>
  )
}

const thStyle: React.CSSProperties = {
  textAlign: 'left', padding: '6px 8px', fontSize: '11px',
  textTransform: 'uppercase', letterSpacing: '0.5px',
}

const tdStyle: React.CSSProperties = {
  padding: '6px 8px', borderBottom: '1px solid #2a2a2a', whiteSpace: 'nowrap',
}

const exportBtnStyle: React.CSSProperties = {
  background: 'none', border: '1px solid #444', color: '#999',
  padding: '3px 10px', borderRadius: '4px', cursor: 'pointer', fontSize: '11px',
}
