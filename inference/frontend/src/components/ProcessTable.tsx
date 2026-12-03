import { useState } from 'react'
import type { ProcessInfo } from '../types'

type Props = {
  processes: ProcessInfo[]
  threshold: number
  onProcessClick?: (proc: ProcessInfo) => void
  hookedPids?: number
}

export function ProcessTable({ processes, threshold, onProcessClick, hookedPids }: Props) {
  const [killing, setKilling] = useState<number | null>(null)
  const [confirm, setConfirm] = useState<number | null>(null)
  const [killError, setKillError] = useState<string | null>(null)
  const [showBenign, setShowBenign] = useState(false)

  async function handleKill(pid: number) {
    if (confirm !== pid) {
      setConfirm(pid)
      setTimeout(() => setConfirm(null), 5000)
      return
    }
    setKilling(pid)
    setConfirm(null)
    setKillError(null)
    try {
      const res = await fetch(`/api/kill/${pid}`, { method: 'POST' })
      const data = await res.json()
      if (data.status === 'protected') {
        setKillError(`PID ${pid}: ${data.message}`)
      } else if (data.status === 'killed') {
        setTimeout(() => window.location.reload(), 3000)
      } else {
        setKillError(`PID ${pid}: ${data.status}`)
      }
    } catch {
      setTimeout(() => window.location.reload(), 2000)
    } finally {
      setKilling(null)
    }
  }

  // Split processes into categories
  const alerted = processes.filter(p => p.alerted && !p.suppressed)
  const suspicious = processes.filter(p => !p.alerted && !p.suppressed && (p.consecutive_high ?? 0) >= 1)
  const suppressed = processes.filter(p => p.suppressed)
  const benign = processes.filter(p => !p.alerted && !p.suppressed && (p.consecutive_high ?? 0) < 1)

  return (
    <div style={{ padding: '16px 24px' }}>
      {/* Header with hook stats */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
        <h2 style={{ fontSize: '14px', color: '#999', margin: 0 }}>
          Monitored Processes
        </h2>
        <div style={{ display: 'flex', gap: '12px', fontSize: '12px' }}>
          {hookedPids != null && (
            <span style={{ color: '#666' }}>
              Hooked: <span style={{ color: '#8b5cf6' }}>{hookedPids.toLocaleString()}</span> PIDs
            </span>
          )}
          <span style={{ color: '#666' }}>
            Monitored: <span style={{ color: '#3b82f6' }}>{processes.length}</span>
          </span>
        </div>
      </div>

      {killError && (
        <div style={{
          padding: '8px 12px', marginBottom: '8px', borderRadius: '4px',
          backgroundColor: 'rgba(239, 68, 68, 0.15)', color: '#ef4444', fontSize: '12px',
        }}>
          {killError}
          <button onClick={() => setKillError(null)}
            style={{ marginLeft: '12px', background: 'none', border: 'none', color: '#ef4444', cursor: 'pointer' }}>
            dismiss
          </button>
        </div>
      )}

      {/* Alerts section */}
      {alerted.length > 0 && (
        <Section title="ALERT" count={alerted.length} color="#ef4444">
          <ProcessRows processes={alerted} threshold={threshold}
            onProcessClick={onProcessClick} handleKill={handleKill}
            killing={killing} confirm={confirm} showKill />
        </Section>
      )}

      {/* Suspicious section — processes with consecutive_high >= 1 (building toward alert) */}
      {suspicious.length > 0 && (
        <Section title="SUSPICIOUS" count={suspicious.length} color="#f59e0b">
          <ProcessRows processes={suspicious} threshold={threshold}
            onProcessClick={onProcessClick} handleKill={handleKill}
            killing={killing} confirm={confirm} showIgnore />
        </Section>
      )}

      {/* Suppressed section — heuristics rejected these */}
      {suppressed.length > 0 && (
        <Section title="SUPPRESSED" count={suppressed.length} color="#6b7280">
          <ProcessRows processes={suppressed} threshold={threshold}
            onProcessClick={onProcessClick} handleKill={handleKill}
            killing={killing} confirm={confirm} />
        </Section>
      )}

      {/* Benign section — collapsed by default, show max 20 */}
      <Section title="NORMAL" count={benign.length} color="#22c55e"
               collapsible collapsed={!showBenign} onToggle={() => setShowBenign(!showBenign)}>
        {showBenign && (
          <>
            <ProcessRows processes={benign.slice(0, 20)} threshold={threshold}
              onProcessClick={onProcessClick} handleKill={handleKill}
              killing={killing} confirm={confirm} />
            {benign.length > 20 && (
              <div style={{ padding: '8px', color: '#666', fontSize: '11px' }}>
                ... and {benign.length - 20} more
              </div>
            )}
          </>
        )}
      </Section>
    </div>
  )
}

// Section wrapper
function Section({ title, count, color, children, collapsible, collapsed, onToggle }: {
  title: string; count: number; color: string; children: React.ReactNode;
  collapsible?: boolean; collapsed?: boolean; onToggle?: () => void;
}) {
  return (
    <div style={{ marginBottom: '12px' }}>
      <div style={{
        display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '4px',
        cursor: collapsible ? 'pointer' : 'default',
      }} onClick={onToggle}>
        <span style={{
          width: '8px', height: '8px', borderRadius: '50%', backgroundColor: color,
          display: 'inline-block',
        }} />
        <span style={{ fontSize: '12px', color, fontWeight: 600 }}>{title}</span>
        <span style={{ fontSize: '12px', color: '#666' }}>({count})</span>
        {collapsible && (
          <span style={{ fontSize: '11px', color: '#666' }}>{collapsed ? '[+show]' : '[-hide]'}</span>
        )}
      </div>
      {children}
    </div>
  )
}

// Process rows
function ProcessRows({ processes, threshold, onProcessClick, handleKill, killing, confirm, showKill, showIgnore }: {
  processes: ProcessInfo[]; threshold: number;
  onProcessClick?: (p: ProcessInfo) => void;
  handleKill: (pid: number) => void;
  killing: number | null; confirm: number | null;
  showKill?: boolean; showIgnore?: boolean;
}) {
  const _showIgnore = showIgnore ?? false
  const _showKill = showKill ?? false
  const [ignoredComms, setIgnoredComms] = useState<Set<string>>(new Set())
  if (processes.length === 0) return null

  return (
    <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '12px' }}>
      <thead>
        <tr style={{ color: '#666' }}>
          <th style={thStyle}>PID</th>
          <th style={thStyle}>Process</th>
          <th style={thStyle}>Prob</th>
          <th style={thStyle}>Events</th>
          <th style={thStyle}>Write</th>
          <th style={thStyle}>R/W/RN</th>
          <th style={thStyle}>Action</th>
        </tr>
      </thead>
      <tbody>
        {processes.map(p => (
          <tr key={p.pid} style={{
            backgroundColor: p.alerted ? 'rgba(239, 68, 68, 0.1)' : 'transparent',
          }}>
            <td style={tdStyle}>{p.pid}</td>
            <td style={{ ...tdStyle, maxWidth: '150px', overflow: 'hidden', textOverflow: 'ellipsis' }}>
              {p.comm}
            </td>
            <td style={{
              ...tdStyle, fontWeight: 700,
              color: p.suppressed ? '#6b7280' : p.alerted ? '#ef4444' : (p.consecutive_high ?? 0) >= 1 ? '#f59e0b' : '#666',
            }}>
              {(p.prob ?? 0).toFixed(3)}
            </td>
            <td style={tdStyle}>{(p.events ?? 0).toLocaleString()}</td>
            <td style={tdStyle}>{(p.write_mb ?? 0).toFixed(1)}MB</td>
            <td style={{ ...tdStyle, fontSize: '11px', color: '#888' }}>
              {p.read_count ?? 0}/{p.write_count ?? 0}/{p.rename_count ?? 0}
            </td>
            <td style={{ ...tdStyle, whiteSpace: 'nowrap' }}>
              <button
                onClick={(e) => { e.stopPropagation(); onProcessClick?.(p) }}
                style={{ ...btnStyle, backgroundColor: '#1e3a5f' }}
              >
                Detail
              </button>
              {_showKill && p.alerted && (
                <button
                  onClick={(e) => { e.stopPropagation(); handleKill(p.pid) }}
                  disabled={killing === p.pid}
                  style={{
                    ...btnStyle, marginLeft: '4px',
                    backgroundColor: confirm === p.pid ? '#dc2626' : '#7f1d1d',
                  }}
                >
                  {confirm === p.pid ? 'Confirm?' : killing === p.pid ? '...' : 'Kill'}
                </button>
              )}
              {_showIgnore && !p.alerted && !ignoredComms.has(p.comm) && (
                <button
                  onClick={async (e) => {
                    e.stopPropagation()
                    const res = await fetch('/api/whitelist/add', {
                      method: 'POST',
                      headers: { 'Content-Type': 'application/json' },
                      body: JSON.stringify({ comm: p.comm }),
                    })
                    if (res.ok) {
                      setIgnoredComms(prev => new Set(prev).add(p.comm))
                    }
                  }}
                  style={{ ...btnStyle, marginLeft: '4px', backgroundColor: '#1a1a1a', border: '1px solid #333', color: '#999' }}
                >
                  Ignore
                </button>
              )}
              {ignoredComms.has(p.comm) && (
                <span style={{ marginLeft: '4px', color: '#666', fontSize: '10px' }}>Ignored</span>
              )}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

const thStyle: React.CSSProperties = {
  textAlign: 'left', padding: '4px 6px', fontSize: '10px',
  textTransform: 'uppercase', letterSpacing: '0.5px', borderBottom: '1px solid #333',
}

const tdStyle: React.CSSProperties = {
  padding: '4px 6px', borderBottom: '1px solid #1a1a1a', whiteSpace: 'nowrap',
}

const btnStyle: React.CSSProperties = {
  border: 'none', color: '#fff', padding: '2px 8px', borderRadius: '3px',
  fontSize: '11px', cursor: 'pointer',
}
