import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Cell,
} from 'recharts'
import type { ProcessInfo } from '../types'

type Props = {
  process: ProcessInfo | null
  allProcesses: ProcessInfo[]
  onClose: () => void
}

export function ProcessDetail({ process, allProcesses, onClose }: Props) {
  if (!process) return null

  const total_io = process.read_count + process.write_count + process.rename_count
  const ioData = [
    { name: 'READ', count: process.read_count, color: '#3b82f6' },
    { name: 'WRITE', count: process.write_count, color: '#ef4444' },
    { name: 'RENAME', count: process.rename_count, color: '#f59e0b' },
  ]

  // Find children (PIDs whose ppid matches this PID)
  const children = allProcesses.filter(p => p.ppid === process.pid && p.pid !== process.pid)

  // Find parent
  const parent = allProcesses.find(p => p.pid === process.ppid)

  return (
    <div style={{
      position: 'fixed', top: 0, left: 0, right: 0, bottom: 0,
      backgroundColor: 'rgba(0,0,0,0.7)', zIndex: 1000,
      display: 'flex', justifyContent: 'center', alignItems: 'center',
    }}
      onClick={(e) => { if (e.target === e.currentTarget) onClose() }}
    >
      <div style={{
        backgroundColor: '#1a1a1a', border: '1px solid #333', borderRadius: '8px',
        padding: '24px', width: '700px', maxHeight: '80vh', overflowY: 'auto',
      }}>
        {/* Header */}
        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '16px' }}>
          <div>
            <h2 style={{ margin: 0, fontSize: '18px' }}>
              Process Detail
              {process.alerted && (
                <span style={{ color: '#ef4444', marginLeft: '8px', fontSize: '12px' }}>ALERT</span>
              )}
            </h2>
          </div>
          <button onClick={onClose} style={{
            background: 'none', border: '1px solid #444', color: '#999',
            padding: '4px 12px', borderRadius: '4px', cursor: 'pointer',
          }}>Close</button>
        </div>

        {/* Process Info */}
        <div style={{
          display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px',
          marginBottom: '16px', fontSize: '13px',
        }}>
          <InfoRow label="PID" value={process.pid} />
          <InfoRow label="PPID" value={process.ppid || '-'} />
          <InfoRow label="Process Name" value={process.comm} />
          <InfoRow label="Probability" value={process.prob.toFixed(4)}
                   color={process.alerted ? '#ef4444' : process.prob > 0.5 ? '#eab308' : '#22c55e'} />
          <InfoRow label="Events" value={process.events.toLocaleString()} />
          <InfoRow label="Chunks" value={process.chunks} />
          <InfoRow label="Write Volume" value={`${process.write_mb.toFixed(1)} MB`} />
          <InfoRow label="Elapsed" value={`${process.elapsed.toFixed(1)}s`} />
        </div>

        {/* Process Tree */}
        <div style={{ marginBottom: '16px' }}>
          <h3 style={{ fontSize: '13px', color: '#999', marginBottom: '8px' }}>PROCESS TREE</h3>
          <div style={{
            backgroundColor: '#0a0a0a', borderRadius: '4px', padding: '12px',
            fontFamily: 'monospace', fontSize: '12px',
          }}>
            {parent ? (
              <div style={{ color: '#666' }}>
                {parent.comm} (PID={parent.pid})
              </div>
            ) : (
              <div style={{ color: '#666' }}>
                [parent PID={process.ppid || '?'}]
              </div>
            )}
            <div style={{ color: '#e5e5e5', paddingLeft: '16px' }}>
              {'|-- '}<span style={{ color: process.alerted ? '#ef4444' : '#22c55e', fontWeight: 700 }}>
                {process.comm}
              </span> (PID={process.pid}, prob={process.prob.toFixed(3)})
            </div>
            {children.map(c => (
              <div key={c.pid} style={{ color: '#888', paddingLeft: '40px' }}>
                {'|-- '}{c.comm} (PID={c.pid}, prob={c.prob.toFixed(3)})
              </div>
            ))}
            {children.length === 0 && (
              <div style={{ color: '#444', paddingLeft: '40px', fontStyle: 'italic' }}>
                no child processes
              </div>
            )}
          </div>
        </div>

        {/* I/O Breakdown */}
        <div style={{ marginBottom: '16px' }}>
          <h3 style={{ fontSize: '13px', color: '#999', marginBottom: '8px' }}>
            READ / WRITE / RENAME I/O ({total_io.toLocaleString()} total)
          </h3>
          <div style={{ display: 'flex', gap: '16px', alignItems: 'center' }}>
            <div style={{ flex: '1' }}>
              <ResponsiveContainer width="100%" height={120}>
                <BarChart data={ioData} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke="#333" />
                  <XAxis type="number" stroke="#666" fontSize={10} />
                  <YAxis type="category" dataKey="name" stroke="#666" fontSize={11} width={60} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#1a1a1a', border: '1px solid #333', fontSize: '12px' }}
                    formatter={(v: number) => v.toLocaleString()}
                  />
                  <Bar dataKey="count" radius={[0, 4, 4, 0]}>
                    {ioData.map((entry, idx) => (
                      <Cell key={idx} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <div style={{ fontSize: '12px', minWidth: '140px' }}>
              {ioData.map(d => {
                const pct = total_io > 0 ? (d.count / total_io * 100).toFixed(1) : '0.0'
                return (
                  <div key={d.name} style={{ display: 'flex', justifyContent: 'space-between', padding: '2px 0' }}>
                    <span style={{ color: d.color }}>{d.name}</span>
                    <span style={{ color: '#ccc' }}>{d.count.toLocaleString()} ({pct}%)</span>
                  </div>
                )
              })}
            </div>
          </div>
        </div>

        {/* Network Activity */}
        {((process.connections && process.connections.length > 0) ||
          (process.dns_queries && process.dns_queries.length > 0)) && (
          <div style={{ marginBottom: '16px' }}>
            <h3 style={{ fontSize: '13px', color: '#999', marginBottom: '8px' }}>
              NETWORK ACTIVITY
              {process.connections && process.connections.length > 0 && (
                <span style={{ color: '#ef4444', marginLeft: '8px' }}>
                  {process.connections.length} connection(s)
                </span>
              )}
            </h3>
            <div style={{
              backgroundColor: '#0a0a0a', borderRadius: '4px', padding: '8px',
              fontSize: '12px', maxHeight: '150px', overflowY: 'auto',
            }}>
              {process.connections?.map((c, i) => (
                <div key={`conn-${i}`} style={{
                  display: 'flex', gap: '8px', padding: '2px 0',
                  color: isPrivateIP(c.ip) ? '#888' : '#ef4444',
                }}>
                  <span style={{ color: '#f59e0b' }}>TCP</span>
                  <span style={{ fontFamily: 'monospace' }}>{c.ip}:{c.port}</span>
                  {!isPrivateIP(c.ip) && (
                    <span style={{ color: '#ef4444', fontSize: '11px' }}>EXTERNAL</span>
                  )}
                </div>
              ))}
              {process.dns_queries?.map((d, i) => (
                <div key={`dns-${i}`} style={{ display: 'flex', gap: '8px', padding: '2px 0', color: '#8b5cf6' }}>
                  <span>DNS</span>
                  <span style={{ fontFamily: 'monospace' }}>{d.ip}</span>
                </div>
              ))}
              {(!process.connections || process.connections.length === 0) &&
               (!process.dns_queries || process.dns_queries.length === 0) && (
                <div style={{ color: '#666' }}>No network activity detected</div>
              )}
            </div>
          </div>
        )}

        {/* No network */}
        {(!process.connections || process.connections.length === 0) &&
         (!process.dns_queries || process.dns_queries.length === 0) && (
          <div style={{ marginBottom: '16px' }}>
            <h3 style={{ fontSize: '13px', color: '#999', marginBottom: '8px' }}>NETWORK ACTIVITY</h3>
            <div style={{
              backgroundColor: '#0a0a0a', borderRadius: '4px', padding: '12px',
              fontSize: '12px', color: '#22c55e',
            }}>
              No outbound connections detected
            </div>
          </div>
        )}

        {/* Risk Assessment */}
        <div>
          <h3 style={{ fontSize: '13px', color: '#999', marginBottom: '8px' }}>RISK ASSESSMENT</h3>
          <div style={{
            backgroundColor: '#0a0a0a', borderRadius: '4px', padding: '12px',
            fontSize: '12px',
          }}>
            {getRiskIndicators(process).map((indicator, i) => (
              <div key={i} style={{ display: 'flex', gap: '8px', padding: '2px 0' }}>
                <span style={{ color: indicator.color, minWidth: '16px' }}>{indicator.icon}</span>
                <span style={{ color: '#ccc' }}>{indicator.text}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}

function InfoRow({ label, value, color }: { label: string; value: string | number; color?: string }) {
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
      <span style={{ color: '#666' }}>{label}</span>
      <span style={{ color: color || '#e5e5e5', fontWeight: 600 }}>{value}</span>
    </div>
  )
}

function isPrivateIP(ip: string): boolean {
  return ip.startsWith('10.') || ip.startsWith('192.168.') ||
    ip.startsWith('172.16.') || ip.startsWith('172.17.') ||
    ip.startsWith('172.18.') || ip.startsWith('172.19.') ||
    ip.startsWith('172.2') || ip.startsWith('172.3') ||
    ip.startsWith('127.') || ip === '0.0.0.0'
}

function getRiskIndicators(p: ProcessInfo) {
  const indicators = []
  const total_io = p.read_count + p.write_count + p.rename_count

  if (p.prob >= 0.85) {
    indicators.push({ icon: '!', color: '#ef4444', text: `High probability: ${p.prob.toFixed(3)}` })
  } else {
    indicators.push({ icon: '-', color: '#22c55e', text: `Low probability: ${p.prob.toFixed(3)}` })
  }

  if (total_io > 0) {
    const writeRatio = p.write_count / total_io
    if (writeRatio > 0.4) {
      indicators.push({ icon: '!', color: '#f59e0b', text: `Write-heavy: ${(writeRatio * 100).toFixed(0)}% writes` })
    }
    if (p.rename_count > 0) {
      const renameRatio = p.rename_count / total_io
      indicators.push({ icon: '!', color: '#f59e0b', text: `RENAME activity: ${p.rename_count} (${(renameRatio * 100).toFixed(1)}%)` })
    }
  }

  if (p.write_mb > 10) {
    indicators.push({ icon: '!', color: '#ef4444', text: `High write volume: ${p.write_mb.toFixed(1)} MB` })
  }

  if (p.events > 1000 && p.elapsed < 5) {
    indicators.push({ icon: '!', color: '#ef4444', text: `Rapid I/O: ${p.events} events in ${p.elapsed.toFixed(1)}s` })
  }

  // Network risks
  if (p.connections && p.connections.length > 0) {
    const external = p.connections.filter(c => !isPrivateIP(c.ip))
    if (external.length > 0) {
      indicators.push({ icon: '!', color: '#ef4444',
        text: `External connections: ${external.map(c => c.ip + ':' + c.port).join(', ')}` })
    }
  }

  return indicators
}
